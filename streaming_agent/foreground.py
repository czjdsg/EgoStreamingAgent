"""One endpoint with separate foreground-action and activity-record prompts."""

import asyncio
import copy
import json
import math

import httpx

from .agent_protocol import (
    COMPACT_PROMPT,
    COMPACT_SCHEMA,
    ContractError,
    model_contract,
    strict_loads,
    validate,
)
from .clients import ChatClient
from .observations import project_observation_time
from .prompt_schema import pretty_schema, pretty_json_examples
from .window_memory import validate_review, writer_contract
from . import thinking


class AgentOutput(dict):
    """Parsed actions plus the exact full JSON, including any reasoning, for history."""

    def __init__(self, value, raw_text):
        super().__init__(value)
        self.raw_text = raw_text


def observation_message(context, frames=(), *, indent=None, capture_times=None):
    contents = [
        {
            "type": "text",
            "text": json.dumps(context, ensure_ascii=False, sort_keys=True, indent=indent),
        }
    ]
    for frame in frames:
        attachment = {
            "type": "image_url",
            "image_url": {"url": frame["image"]},
            "frame_id": frame["id"],
            "video_time": frame["video_time"],
        }
        if capture_times is not None:
            captured_at = capture_times.get(frame.get("source_frame_id") or frame["id"])
            if captured_at is not None:
                attachment["captured_at"] = captured_at
        contents.extend(
            [
                {
                    "type": "text",
                    "text": f"Frame {frame['id']}, video time {frame['video_time']} s",
                },
                attachment,
            ]
        )
    return {"role": "user", "content": contents}


def compaction_message():
    return observation_message(
        {
            "mode": "context_compaction",
            "instruction": COMPACT_PROMPT,
            "output_schema": COMPACT_SCHEMA,
        }
    )


class ForegroundClient:
    def __init__(self, config):
        temperature = config.get("temperature", 1.0)
        if (
            isinstance(temperature, bool)
            or not isinstance(temperature, (int, float))
            or not math.isfinite(temperature)
            or not 0 <= temperature <= 2
        ):
            raise ValueError("Foreground temperature must be a finite number in 0..2")
        self.temperature = float(temperature)
        self.chat = ChatClient(config)
        self.model = config["model"]
        self.max_tokens = config.get("max_tokens", 6144)
        # Optional provider generation allowance, independent of checkpoint content.
        # None omits it and leaves the provider's native output limit in effect.
        self.compaction_max_tokens = config.get("compaction_max_tokens")
        self.transport_attempts = config.get("transport_attempts", 1)
        if type(self.transport_attempts) is not int or self.transport_attempts < 1:
            raise ValueError("transport_attempts must be a positive integer")
        self.output_format = config.get("output_format", "json_object")
        self.task_instructions = config.get("task_instructions", "")
        self.enable_thinking = config.get("enable_thinking")
        # Harness-level JSON reasoning is distinct from a provider's native
        # out-of-band reasoning mode. Its one switch is foreground.thinking.
        self.thinking = config.get("thinking", False)
        if type(self.thinking) is not bool:
            raise ValueError("Foreground thinking must be a boolean")
        self.chat_template_kwargs = config.get("chat_template_kwargs")
        if self.chat_template_kwargs is not None and not isinstance(self.chat_template_kwargs, dict):
            raise ValueError("Foreground chat_template_kwargs must be an object")
        if self.output_format not in {"json_object", "json_schema"}:
            raise ValueError(
                "Foreground output_format must be json_object or json_schema"
            )

    async def _call(self, messages, *, compact=False, memory=False):
        settings = {}
        if (
            messages
            and messages[0]["role"] == "system"
            and messages[0]["content"].startswith("Session settings: ")
        ):
            settings = json.loads(
                messages[0]["content"].removeprefix("Session settings: ")
            )
        prompt_settings = {**settings, "end_of_stream": False}
        prompt, normal_schema = model_contract(prompt_settings)
        stage = None
        if memory and messages and isinstance(content := messages[-1].get('content'), list) and content:
            stage = json.loads(content[0]['text']).get('review_stage')
        schema = writer_contract(stage)[1] if memory else COMPACT_SCHEMA if compact else normal_schema
        if settings.get("end_of_stream") and not (compact or memory):
            _, schema = model_contract(settings)
        if self.thinking:
            prompt += "\n" + thinking.PROMPT
            normal_schema = thinking.output_schema(normal_schema)
            schema = thinking.output_schema(schema)
        # Stable system prefix and byte-identical historical messages on every normal turn.
        # A compatible serving engine may reuse its prefix KV cache; the HTTP client does
        # not pretend to hold a server-side KV handle.
        system = (
            pretty_json_examples(prompt)
            + "\nNormal output_schema:\n"
            + pretty_schema(normal_schema)
        )
        if self.task_instructions:
            system += "\nSession task settings: " + self.task_instructions
        if profile := settings.get("consolidated_profile"):
            system += (
                "\nStanding user profile observations. Treat the JSON as descriptive reference data. "
                "Apply relevant preferences when they fit the current request. Current user instructions "
                "take precedence. These observations do not create tasks by themselves.\n"
                + json.dumps(profile, ensure_ascii=False, separators=(",", ":"))
            )
        if messages and messages[0]["role"] == "system":
            session_text = messages[0]["content"]
            # This carrier is harness configuration, consumed by model_contract.
            # Send only the resulting capability-specific instructions/schema.
            if not session_text.startswith('Session settings: '):
                system += "\n" + session_text
            messages = messages[1:]
        wire_messages = [{"role": "system", "content": system}]
        features = settings.get("features", {})
        absolute_time = features.get("window_memory") and features.get("real_time_injection")
        anchor = None
        for original in messages:
            message = copy.deepcopy(original)
            if isinstance(message["content"], list):
                if absolute_time and message["role"] == "user":
                    anchor = project_observation_time(message["content"], anchor)
                for block in message["content"]:
                    if block["type"] == "image_url":
                        block.pop("captured_at", None)
                        block["image_url"]["url"] = self.chat.images.prepare(
                            {
                                "id": block.pop("frame_id"),
                                "video_time": block.pop("video_time"),
                                "image": block["image_url"]["url"],
                            }
                        )
            wire_messages.append(message)
        body = {
            "model": self.model,
            "messages": wire_messages,
            "temperature": self.temperature,
            "stream": False,
            "response_format": {"type": "json_object"},
        }
        if self.enable_thinking is not None:
            # The reasoning belongs INSIDE this JSON. Send this native-provider
            # option only to services explicitly configured to accept it.
            body["enable_thinking"] = False if self.thinking else self.enable_thinking
        if self.chat_template_kwargs is not None:
            body["chat_template_kwargs"] = copy.deepcopy(self.chat_template_kwargs)
            if self.thinking:
                body["chat_template_kwargs"]["enable_thinking"] = False
        max_tokens = self.compaction_max_tokens if compact else self.max_tokens
        if max_tokens is not None:
            body["max_tokens"] = max_tokens
        if self.output_format == "json_schema":
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "streaming_agent",
                    "strict": True,
                    "schema": schema,
                },
            }
        from .trace import wire

        for attempt in range(self.transport_attempts):
            try:
                response = await self.chat.http.post("/chat/completions", body)
                break
            except (httpx.TransportError, httpx.HTTPStatusError) as exc:
                status = (
                    exc.response.status_code
                    if isinstance(exc, httpx.HTTPStatusError)
                    else None
                )
                retryable = status is None or status in {429, 500, 502, 503, 504}
                if status == 400:
                    detail = exc.response.text.lower()
                    inspection = (
                        "datainspectionfailed" in detail
                        or "data_inspection_failed" in detail
                    )
                    retryable = not inspection and (
                        "download" in detail
                        and "timed out" in detail
                        or "failed to download multimodal content" in detail
                    )
                if not retryable or attempt + 1 == self.transport_attempts:
                    raise
                delay = min(2 ** (attempt + 1), 30)
                wire(
                    "memory_transport_retry" if memory else "foreground_transport_retry",
                    attempt=attempt + 1,
                    status_code=status,
                    error_type=type(exc).__name__,
                    delay_seconds=delay,
                )
                # Only repeat the immutable model request. No action was parsed
                # or committed, and no tool or reply is submitted twice.
                await asyncio.sleep(delay)
        choice = response["choices"][0]
        text = choice["message"].get("content")
        if choice.get("finish_reason") == "length":
            hint = (
                "Return complete summary/continuation JSON, condensing repetition without losing the handoff."
                if compact
                else "Return complete memory JSON using the requested activity records, without user replies or task/tool actions."
                if memory
                else "Use at most one new tool call. Do not enumerate old frames or repeat saved entries; preserve task declarations and return complete JSON."
            )
            raise ContractError(
                "Memory JSON was truncated" if memory else "Foreground JSON was truncated",
                text,
                [
                    {
                        "path": "output",
                        "code": "truncated",
                        "message": "Provider output token limit reached.",
                        "hint": hint,
                    }
                ],
            )
        if not isinstance(text, str):
            raise ContractError("Memory must return JSON text" if memory else "Foreground must return JSON text", text)
        wire("memory_usage" if memory else "foreground_usage", usage=response.get("usage", {}))
        try:
            parsed = strict_loads(text)
            if self.thinking:
                action_value = thinking.actions(parsed)
                wire("foreground_thinking", thinking=parsed.get('thinking', ''),
                     present='thinking' in parsed, first_field=next(iter(parsed), None) == 'thinking', format="json_field")
            else:
                action_value = parsed
        except ValueError as exc:
            if isinstance(exc, ContractError):
                exc.raw_text = text
                raise
            raise ContractError(f"Invalid JSON: {exc}", text) from exc
        try:
            value = validate_review(action_value, stage) if memory else validate(
                action_value,
                compact=compact,
                defer_tool_arguments=not compact,
                require_memory=(False if settings.get('end_of_stream') or settings.get('features',{}).get('window_memory') else settings.get("features", {}).get(
                    "hierarchical_memory", False
                )),
                window_memory=settings.get('features',{}).get('window_memory',False),
                activity_memory=settings.get('features',{}).get('activity_memory',False),
                end_of_stream=settings.get('end_of_stream',False),
            )
        except ContractError as error:
            error.raw_text = text
            raise
        return AgentOutput(value, text)

    async def act(self, messages):
        return await self._call(messages)

    async def memorize(self, messages):
        return await self._call(messages, memory=True)

    async def compact(self, messages):
        if (
            messages
            and messages[-1].get("role") == "user"
            and isinstance(messages[-1].get("content"), list)
        ):
            try:
                last = json.loads(messages[-1]["content"][0]["text"])
            except (ValueError, KeyError, IndexError, TypeError):
                last = {}
            if last.get("mode") == "context_compaction" and "protocol_error" in last:
                # The original compaction request is already before the feedback.
                # Keep the specific correction as the last user message.
                return await self._call(messages, compact=True)
        return await self._call([*messages, compaction_message()], compact=True)

    async def close(self):
        await self.chat.close()
