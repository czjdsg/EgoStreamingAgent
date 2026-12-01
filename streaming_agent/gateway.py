"""Local HTTP API for offline steps and online latest-frame scheduling."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import hmac
import json
import os
from pathlib import Path
import uuid

from aiohttp import web

from .agent_context import AgentConfig
from .consolidated_profile import read_profile
from .daily_recordings import DailyRecording
from .foreground import ForegroundClient
from .settings import add_feature_arguments, profile_store, resolve_settings
from .runtime import OnlineInbox, Session
from .types import AudioChunk, Frame
from .workers import Workers


def input_payload(body):
    image = body.get("image")
    timestamp = body.get("video_time")
    if image and timestamp is None:
        raise ValueError(
            "video_time is required; processing round is not a video timestamp"
        )
    frame = (
        Frame(
            str(body.get("frame_id") or uuid.uuid4().hex),
            float(body.get("source_time", timestamp)),
            image,
            body.get("source_index"),
            body.get("captured_at"),
        )
        if image
        else None
    )
    return {
        "frame": frame,
        "audio": AudioChunk(**body["audio"]) if body.get("audio") else None,
        "text": body.get("prompt") or body.get("text"),
        "request_id": body.get("request_id"),
        "candidates": body.get("candidates"),
        **({"flush_memory": body["flush_memory"]} if "flush_memory" in body else {}),
        **({"video_time": float(timestamp)} if timestamp is not None else {}),
    }


def create_app(settings, run_dir, *, foreground=None, workers=None, token=None, recording_day=None):
    settings = resolve_settings(settings)
    config = AgentConfig(**settings.get("runtime", {}))
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    owned_foreground, owned_workers = foreground is None, workers is None
    if recording_day is not None and (workers is not None or not config.profile_memory_enabled):
        raise ValueError("Daily recording requires profile memory and its own evidence store")
    profiles = profile_store(settings, run_dir / "profiles")
    recording = DailyRecording(run_dir, recording_day, profiles.profile_id) if recording_day is not None else None
    capture = ExitStack()
    foreground = foreground or ForegroundClient(settings["foreground"])
    if recording is None:
        workers = workers or Workers(settings, run_dir / "memory")
    sessions, inboxes = {}, {}

    @web.middleware
    async def errors(request, handler):
        if token and not hmac.compare_digest(
            request.headers.get("Authorization", ""), f"Bearer {token}"
        ):
            raise web.HTTPUnauthorized()
        try:
            return await handler(request)
        except (ValueError, KeyError, TypeError) as exc:
            return web.json_response({"error": str(exc)}, status=400)

    app = web.Application(middlewares=[errors], client_max_size=64 * 1024**2)

    async def begin_recording(app):
        nonlocal workers
        recording.check_profile_path(profiles.consolidated_path)
        try:
            capture.enter_context(recording.lock())
            state = read_profile(profiles.consolidated_path, profiles.profile_id)
            if recording.day in state["days"]:
                raise ValueError("The recording day has already been consolidated")
            recording.initialize()
            workers = Workers(settings, recording.path / "memory")
        except BaseException:
            capture.close()
            raise

    def get_session(sid, create=False):
        if sid not in sessions:
            if not create:
                raise web.HTTPNotFound(text="Unknown session")
            if len(sessions) >= settings.get("max_sessions", 8):
                raise web.HTTPTooManyRequests(
                    text="Session capacity reached; close an old session"
                )
            session_dir = (recording.path / "sessions" if recording else run_dir) / sid
            session = Session(sid, foreground, workers, session_dir, config, profiles=profiles)
            sessions[sid] = session
            inboxes[sid] = OnlineInbox(session)
        return sessions[sid]

    async def create(request):
        body = await request.json()
        sid = body.get("session_id") or uuid.uuid4().hex
        return web.json_response(get_session(sid, create=True).state(), status=201)

    async def step(request):
        body = await request.json()
        sid = body["session_id"]
        session = get_session(sid, create=True)
        before = session.trace.sequence
        # Use the same inbox for both entrypoints; no competing mutation paths.
        result = await inboxes[sid].enqueue(input_payload(body))
        if body.get("wait_for_workers"):
            await session.wait_idle(min(float(body.get("wait_timeout", 30)), 300))
        events = session.trace.read_events(before)
        replies = [
            event
            for event in events
            if event["event"] == "answer_ready"
            and session.jobs.get(event["receipt_id"], {}).get("status") == "ready"
        ]
        return web.json_response(
            {
                **result,
                "events": events,
                "state": session.state(),
                "spoke": replies[-1]["text"] if replies else "",
                "delivery_pending": bool(replies),
                "decision": session.last_decision,
                "turn_t": session.video_time,
            }
        )

    async def enqueue(request):
        body = await request.json()
        sid = request.match_info["sid"]
        get_session(sid)
        future = inboxes[sid].enqueue(input_payload(body))
        if body.get("wait_for_decision"):
            return web.json_response(await future)
        return web.json_response({"status": "queued", "session_id": sid}, status=202)

    async def events(request):
        session = get_session(request.match_info["sid"])
        after = max(0, int(request.query.get("after", "0")))
        return web.json_response(
            {"events": session.trace.read_events(after), "state": session.state()}
        )

    async def ack(request):
        body = await request.json()
        state = await get_session(request.match_info["sid"]).acknowledge(
            body["receipt_id"], body.get("delivered", True)
        )
        return web.json_response(state)

    async def cancel(request):
        body = await request.json()
        session = get_session(request.match_info["sid"])
        await session.cancel(body["task_id"])
        return web.json_response(session.state())

    async def close(request):
        sid = request.match_info.get("sid") or (await request.json())["session_id"]
        session = get_session(sid)
        await inboxes.pop(sid).close()
        await session.close()
        sessions.pop(sid)
        return web.json_response({"closed": sid})

    async def health(request):
        return web.json_response(
            {
                "ok": True,
                "sessions": len(sessions),
                "controller": "single_foreground_react",
                "model_endpoints_verified": False,
                "features": {
                    "visual_memory": config.visual_memory_enabled,
                    "profile_memory": config.profile_memory_enabled,
                },
            }
        )

    async def cleanup(app):
        try:
            for inbox in inboxes.values():
                await inbox.close()
            for session in sessions.values():
                await session.close()
            if owned_foreground:
                await foreground.close()
            if owned_workers and workers is not None:
                await workers.close()
            profiles.close()
        finally:
            capture.close()

    async def memory(request):
        return web.json_response(
            {"profile_id": profiles.profile_id, "entries": profiles.entries()}
        )

    if recording:
        app.on_startup.append(begin_recording)
    app.on_cleanup.append(cleanup)
    app.add_routes(
        [
            web.get("/health", health),
            web.get("/memory", memory),
            web.post("/sessions", create),
            web.post("/fh/step", step),
            web.post("/fh/close", close),
            web.post("/sessions/{sid}/input", enqueue),
            web.get("/sessions/{sid}/events", events),
            web.post("/sessions/{sid}/ack", ack),
            web.post("/sessions/{sid}/cancel", cancel),
            web.post("/sessions/{sid}/close", close),
        ]
    )
    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--recording-day", help="Store this recording in an owned YYYY-MM-DD daily partition")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8200)
    parser.add_argument("--token-env", default="STREAMING_AGENT_TOKEN")
    add_feature_arguments(parser)
    args = parser.parse_args()
    token = os.environ.get(args.token_env)
    if args.host not in {"127.0.0.1", "localhost", "::1"} and not token:
        parser.error(f"Set {args.token_env} before binding beyond loopback")
    settings = resolve_settings(
        json.loads(Path(args.config).read_text()),
        benchmark=args.benchmark,
        visual_memory=args.visual_memory,
        profile_memory=args.profile_memory,
        input_buffer_frames=args.input_buffer_frames,
    )
    web.run_app(
        create_app(settings, args.run_dir, token=token, recording_day=args.recording_day),
        host=args.host, port=args.port,
    )


if __name__ == "__main__":
    main()
