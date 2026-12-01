"""Task semantics shared by the normal prompt and transaction repair feedback."""

import copy

MODE_HELP = {
    "question": "Answer the current question with explicit speech.focus when evidence suffices. If a tool is needed, consume its result in a later observation.",
    "choice": "Answer a question with provided options. Store the question in text and labeled alternatives in options; faithful paraphrasing is allowed. Select the task explicitly in speech.focus when answering.",
    "guidance": "Keep helping as the stream changes. Reply directly when a useful next step, correction or warning is warranted; otherwise stay silent.",
    "watch_once": "Wait for one future condition, alert once, and terminate with that alert when the request is fulfilled.",
    "watch_repeat": "Reply directly on distinct occurrences of the requested condition. Use earlier replies to avoid repeated alerts for one continuing occurrence.",
    "watch_until_cancel": "Keep monitoring until the user stops it; reply directly when appropriate, avoiding repeated alerts for one continuing occurrence.",
}

MODE_DESCRIPTION = (
    "question: one current free-form answer; choice: one current option-based answer, with question text and labeled options required (paraphrasing allowed); guidance: ongoing stream assistance; "
    "watch_once: one future alert; watch_repeat: distinct recurring alerts; "
    "watch_until_cancel: monitor until user stops. Follow the session's required mode."
)

TASK_PROMPT = (
    """Task mode selection:
Speak directly when useful; a one-off reply does not require a task.
Use add(task_id,text,mode) for work that should persist. You may create/edit tasks from user
input, observations or your own progress. Honor the user's goals, cancellations and constraints.
Choose a new unique task_id; never reuse an ended ID.
The request must be self-contained: preserve the question and answer requirements in text;
choice also needs ALL labeled options. Faithful paraphrasing is allowed. Follow the required
session mode, including when a guidance request says "remind me".
- question/choice: one current answer; register the task and explicitly select speech.focus when ready.
  A tool may finish while newer video arrives; use its returned evidence in a later observation.
- guidance: ongoing help; reply directly when useful.
- watch_once: alert on one future condition, then terminate when fulfilled.
- watch_repeat/watch_until_cancel: reply directly on distinct occurrences. Neither ends automatically.
Any active task may use speech or an enabled tool directly. Use earlier replies and observations
to avoid repeating unchanged information; silence leaves the task active.

Task operations run in array order. When registering and completing work immediately, add,
then terminate with the SAME task_id, and include that ID in speech.focus in the SAME response.
For existing work, explicitly include its ID in speech.focus when your reply answers it.
terminate ends fulfilled work; wait_for_user waits for missing user information. Speech alone
does neither. With speech, either transition takes effect after delivery; settle an already
queued reply before silently ending its task. Tools and transcription run independently;
judge whether the evidence you have is sufficient.
Use update(text,mode,options if choice), cancel, pause or resume as your assessment requires;
no new user message is needed. cancel abandons work. note records task progress,
uncertainty or the next step. There is no tasks.focus operation.
speech={text,focus} is the only reply attribution: focus is an explicit array of one or
several task IDs. Use focus:[] for ordinary chat or an independent reply with no registered
task. Task additions, lifecycle operations and input focus hints never infer reply targets.
Always give task_id on add and terminate; other operations may omit it only if unambiguous.
The harness owns revisions and provenance; do not output revision/source_input_id/source_quote.

Current task state:
- pending=[{video_time:t}]: work originated at t. Each in-flight tool retains its evidence
  cutoff, while new video frames continue arriving. Continue the task in a later observation
  using received results and current evidence; explicitly select speech.focus when replying.
- pending=[]: no in-flight work. Reply or use tools whenever the task warrants it.
- paused/waiting_for_user: resume/update when appropriate, respecting the user's intent.
  completed/cancelled: use a new ID for new work. Keep ongoing work active until fulfilled.
- reply ready: already queued for delivery. Avoid repeating it; other tasks and new
  information can still be handled. End that reply's task after its delivery is settled.
  New user input alone does not discard queued replies; task edits invalidate affected work.
  Rejected operations changed nothing.

Examples show shapes, not observations; use real facts and returned IDs:
Immediate choice answer:
{"speech":{"text":"B","focus":["T1"]},"tasks":[{"op":"add","task_id":"T1","text":"Where is the cup?","mode":"choice","options":{"A":"table","B":"shelf"}},{"op":"terminate","task_id":"T1"}]}
Known guidance task Guide1, with a useful intervention:
{"speech":{"text":"Turn off the power before touching the wires.","focus":["Guide1"]}}
Independent chat with no task:
{"speech":{"text":"Hello!","focus":[]}}
One reply answering multiple active tasks:
{"speech":{"text":"Both requested conditions are now visible.","focus":["Watch1","Watch2"]}}
"""
)


def task_repair_state(tasks, jobs, *, cutoff, new_user_input_ids=(), focus=None):
    """Small committed-state snapshot, without private IDs/revisions or frame history.

    available_ops is a conservative set of useful next operations, not a second
    execution validator. Normal argument, goal/provenance and timing rules remain.
    The caller supplies only current jobs, excluding stale revisions.
    """
    jobs = list(jobs)

    def targets(job):
        return list(job.get("task_revisions", {})) or (
            [job["task_id"]] if job.get("task_id") else []
        )

    ready = [j for j in jobs if j["kind"] == "answer" and j["status"] == "ready"]
    pending_jobs = [j for j in jobs if j["status"] in {"queued", "running"}]
    rows = []
    for task in tasks:
        ident, mode, status = task["id"], task["mode"], task["status"]
        event = task.get("pending")
        row = {
            "id": ident,
            "mode": mode,
            "status": status,
            "pending": [{"video_time": event["video_time"]}] if event else [],
        }
        if mode == "choice":
            row.update(text=task["text"],options=copy.deepcopy(task["options"]))
        related_ready = [j["id"] for j in ready if ident in targets(j)]
        related_work = [j["id"] for j in pending_jobs if ident in targets(j)]
        ops = []
        if status in {"completed", "cancelled"}:
            hint = "Task ended. Use a new task ID for new work, or standalone speech; do not reuse an ended ID."
        elif status in {"paused", "waiting_for_user"}:
            ops = ["note"]
            hint = "Task is inactive. Resume/update when appropriate based on observations, progress or user input, respecting the user's intent."
        elif related_ready:
            ops = ["note"]
            hint = "A reply for this task is queued for delivery. Avoid repeating it; new useful information and other tasks may still be handled. Settle its delivery before termination."
        else:
            ops = ["note"]
            ops.extend(["terminate", "wait_for_user"])
            if event:
                hint = "Work is pending from an earlier observation. Keep watching new frames; consume returned tool results in a later observation and explicitly select speech.focus when replying. Tool evidence retains its original cutoff."
            else:
                hint = "Task is active. Use speech or enabled tools directly when useful; otherwise stay silent. Avoid repeating unchanged information."
        if status not in {"completed", "cancelled"}:
            ops += ["update", "cancel", "pause"]
            if status in {"paused", "waiting_for_user"}:
                ops.append("resume")
        row.update(available_ops=ops, guidance=hint)
        if related_ready:
            row["ready_reply_ids"] = related_ready
        if related_work:
            row["pending_job_ids"] = related_work
        rows.append(row)
    result = {
        "video_time": cutoff,
        "new_user_input_ids": list(new_user_input_ids),
        "can_add_task": True,
        "committed_tasks": rows,
        "pending_jobs": [
            {
                "id": j["id"],
                "kind": j["kind"],
                "status": j["status"],
                "task_ids": targets(j),
            }
            for j in pending_jobs
        ],
        "ready_replies": [
            {
                "id": j["id"],
                "task_ids": targets(j),
                "video_time": j["video_time"],
            }
            for j in ready
        ],
    }
    if focus:
        result["focus"] = focus
    return result
