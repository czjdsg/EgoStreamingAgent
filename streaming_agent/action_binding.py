"""Bind public intentions to harness-owned execution identity, without rewriting history."""

from __future__ import annotations

import copy

from .agent_protocol import tool_argument_issues, validate
from .memory_schema import MEMORY_READ_TOOLS
from .memory_recording import bind_recordings


def bind_actions(session, output, data, snapshot=None):
    """Pure, transaction-local binding: rejected attempts allocate no durable IDs.

    Source batches and revisions are resolved here, never from model bookkeeping.
    If several user messages arrive during an interrupted inference, retain all
    of them as provenance; the newest input supplies this request batch's cutoff.
    The returned object is execution metadata, NOT the sampled assistant message.
    """
    value = copy.deepcopy(
        validate(output, defer_tool_arguments=True,
                 require_memory=bool(data.get('memory_update')) if getattr(session,'window_memory',False) else session.hierarchy,
                 window_memory=getattr(session,'window_memory',False),
                 activity_memory=getattr(session,'activity_memory',False))
    )
    memory_calls = bind_recordings(session, value, snapshot or {}, data)
    sources = [u for u in data["user_inputs"] if not u["processed"]]
    source = sources[-1] if sources else None
    known = copy.deepcopy(session.instructions)
    new_ids, controlled, focused, terminations, waits = [], [], [], [], []
    bound_ops = []

    def select(explicit=None, *, include_inactive=False):
        if explicit:
            if explicit not in known:
                raise ValueError(
                    f"Unknown task {explicit}; use an existing task ID or put add with this ID before the operation in this response"
                )
            return explicit
        if len(focused) == 1:
            return focused[0]
        if len(new_ids) == 1:
            return new_ids[0]
        if len(new_ids) > 1:
            raise ValueError(
                "Task target is ambiguous after multiple additions; specify the task_id declared by the intended add or an existing task ID"
            )
        if len(controlled) == 1:
            return controlled[0]
        if data.get("focus_task_id") in known:
            return data["focus_task_id"]
        candidates = [
            tid
            for tid, task in known.items()
            if task["status"] not in {"cancelled", "completed"}
            and (include_inactive or task["status"] == "active")
        ]
        if len(candidates) == 1:
            return candidates[0]
        if not candidates:
            raise ValueError(
                "No task target exists. Add a task before editing it, or use standalone speech/tools when no persistent task is needed."
            )
        raise ValueError(
            "Task target is ambiguous; specify a returned task_id in the task operation or delegate.arguments"
        )

    def attach_source(op, *, user_fact=False):
        if source is None:
            if user_fact:
                raise ValueError("User preferences require explicit trusted user input")
            previous = known.get(op.get("task_id"), {})
            op.update(
                control_origin="assistant",
                source_input_id=previous.get("source_input_id"),
                source_input_ids=list(previous.get("source_input_ids", [])),
                source_quote=previous.get("source_text", ""),
                source_text=previous.get("source_text", ""),
            )
            return
        # Full source is kept for provenance; it is not a model-generated quote.
        op.update(
            control_origin="user_input",
            source_input_id=source["id"],
            source_input_ids=[u["id"] for u in sources],
            source_quote=source["text"],
            source_text="\n".join(u["text"] for u in sources),
        )

    for original in value["tasks"]:
        op = copy.deepcopy(original)
        name = op["op"]
        if name == "add":
            attach_source(op)
            tid = op["task_id"]
            if tid in known:
                raise ValueError(f"Task ID {tid} already exists. Choose an unused ID for add; target existing tasks with their other operations.")
            known[tid] = {"id": tid, "revision": 1, "status": "active"}
            new_ids.append(tid)
        else:
            tid = op["task_id"] = select(op.get("task_id"), include_inactive=True)
            op["revision"] = known[tid]["revision"]
            if name == "focus":
                if tid not in focused:
                    focused.append(tid)
            elif name in {"terminate", "wait_for_user"}:
                if tid in terminations or tid in waits:
                    raise ValueError(
                        "Only one terminate/wait_for_user operation per task per turn"
                    )
                (terminations if name == "terminate" else waits).append(tid)
            elif name in {"update", "cancel", "pause", "resume"}:
                attach_source(op)
                controlled.append(tid)
                known[tid]["revision"] += 1
                known[tid]["status"] = {"cancel": "cancelled", "pause": "paused"}.get(
                    name, "active"
                )
        bound_ops.append(op)

    # Explicit task focus is the only model-selected reply scope. In the common
    # single-task case the harness supplies it, including a just-created task.
    active = {tid for tid, task in known.items() if task["status"] == "active"}
    if focused:
        speech_tasks = focused
    elif (terminations or waits) and value["speech"].strip():
        speech_tasks = terminations + waits
    elif new_ids:
        speech_tasks = new_ids
    elif len(set(controlled) & active) == 1:
        speech_tasks = list(set(controlled) & active)
    elif data.get("focus_task_id") in active:
        speech_tasks = [data["focus_task_id"]]
    elif len(active) == 1:
        speech_tasks = list(active)
    else:
        speech_tasks = []
    if not value["speech"].strip():
        speech_tasks = []
    # Without an explicit/unambiguous task scope, speech is a standalone reply.
    # Choosing to speak does not require inventing or editing a user task.

    for preference in value["preferences"]:
        attach_source(preference, user_fact=True)
    for index, call in enumerate(value["tools"]):
        call["_tool_index"] = index
        args = call["arguments"]
        # Invalid arguments still become failed receipts, rather than causing
        # a binder exception that discards otherwise valid independent actions.
        if call["name"] == "delegate":
            call["task_id"] = None
            if not tool_argument_issues(call, index):
                if args.get("task_id"):
                    call["task_id"] = select(args["task_id"])
                else:
                    try:
                        call["task_id"] = select()
                    except ValueError:
                        pass
        elif call["name"] in MEMORY_READ_TOOLS | {"image_crop", "read_result"}:
            try:
                call["task_id"] = select()
            except ValueError:
                call["task_id"] = None
        else:
            call["task_id"] = None
        # Dependencies are represented by successive ReAct iterations. No DAG
        # with model-maintained job identity is exposed in the public protocol.
        call["depends_on"] = []
    value["tasks"] = bound_ops
    value["_speech_tasks"] = speech_tasks
    value["_terminate"] = terminations
    value["_wait_for_user"] = waits
    value["_new_task_ids"] = new_ids
    value["tools"] = memory_calls + value["tools"]
    return value
