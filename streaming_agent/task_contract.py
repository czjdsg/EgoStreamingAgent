"""Task semantics shared by the normal prompt and transaction repair feedback."""

import copy

MODE_HELP = {
    "question": "Answer the current question, using tools if needed; registration creates its pending event automatically.",
    "choice": "Answer a question with provided options. Store the question in text and labeled alternatives in options; faithful paraphrasing is allowed. Registration creates its pending event automatically, like question.",
    "guidance": "Keep helping as the stream changes. After a delivered intervention with no unfinished tools, the harness rearms the task. Trigger each new useful intervention.",
    "watch_once": "Wait for one future condition, alert once, and terminate with that alert when the request is fulfilled.",
    "watch_repeat": "Alert on distinct occurrences of a condition. After a delivered alert, wait for the condition to clear, then rearm before the next occurrence.",
    "watch_until_cancel": "Keep monitoring until the user stops it. As with other watches, rearm after the condition clears before alerting on another occurrence.",
}

MODE_DESCRIPTION = (
    "question: one current free-form answer; choice: one current option-based answer, with question text and labeled options required (paraphrasing allowed); guidance: ongoing stream assistance; "
    "watch_once: one future alert; watch_repeat: distinct recurring alerts; "
    "watch_until_cancel: monitor until user stops. Follow the session's required mode."
)

TASK_PROMPT = (
    """Task mode selection:
"""
    + "\n".join(f"- {name}: {text}" for name, text in MODE_HELP.items())
    + """
Follow the session's required mode even when the user says "remind me". Do not infer watch_once
from that phrase when session settings require guidance. A new frame alone is not a new task.
Use choice for a question with answer options, not question. Put the question in text and
labeled alternatives in options={"A":"option text","B":"option text",...}. The question and
options may be faithfully paraphrased; preserve answer requirements and each label's meaning.
An update to a choice task supplies both text/options as the replacement task state.
The current choice task is self-contained as a REQUEST: text/options describe the
question and choices, not the supporting evidence. Use available observations and retrieve
earlier records when needed to solve it. Follow the user's answer format.

Task state:
status is the task lifecycle. pending=[] means no current event; [{video_time:t}] means an event
is being handled at t. armed controls whether a watch/guidance can start another event.
- active, pending at this input time: continue that event WITHOUT trigger/rearm; wait for its
  tools, then answer. An older event must be handled on its focused turn at the older time.
- active, pending=[], armed=true: stay silent while observing; when an answer or task tool is
  warranted, include trigger in that same output. A silent trigger alone is invalid.
  Task tools are enabled retrieval/inspection/crop or delegation; updating records or paging
  a result alone does not justify trigger.
- active, pending=[], armed=false: there is NO pending event, but a new trigger is disabled.
  Do not repeatedly trigger or answer. A fulfilled watch_once can terminate silently. For a
  repeated/continuous watch, observe the condition clearing, rearm, then trigger a distinct
  new occurrence; rearm is not an automatic retry after any error.
- question/choice: no trigger/rearm. Speech alone keeps the task and event pending. Use terminate
  when satisfied, or wait_for_user when you need more user information. Do not repeat delivered text.
- paused/waiting_for_user: do not answer that task; resume/update needs a NEW user request.
  completed/cancelled: the task is ended; never reuse its ID for further work.
- any answer job with status=ready: its text is already generated but not delivered. Stay
  silent and do not repeat it or terminate its task; wait for the harness delivery receipt.
  The model never sends an acknowledgment. Delivered is not the same as ready.
The three watch modes share manual rearming in this implementation. Guidance alone rearms
automatically after an intervention is delivered and its tools are done; none of these mode names automatically ends the task.

Task operations:
Ordinary speech can acknowledge registration or describe ongoing work without a trigger.
Speech itself never implies a task transition or opens a pending event.
- add(task_id,text,mode): register user work, including an immediately answerable question.
  Choose a new task_id unique in this session; never reuse an existing or ended ID.
  Required before more observation, tools or clarification; direct immediate speech may omit it
  unless the session requires task registration.
  With mode=choice also supply options. Describe the question clearly; paraphrasing is allowed.
- update(task_id,text,mode), cancel/pause/resume(task_id): need a NEW trusted user request.
  A later question updating guidance still needs mode="guidance"; if answering it now, put
  update BEFORE trigger. Rejected operations changed nothing and must be resubmitted if needed.
- note(task_id,text): current progress, decision, next step or uncertainty; no new request
  needed. Put observed activities/interactions in their records, not this working note.
- focus(task_id): select which task the reply addresses when more than one is active.
- trigger(task_id): start one event as described above. rearm(task_id): enable another watch
  occurrence after the condition clears; it does not create an event.
- terminate(task_id): ALWAYS supply the exact target ID, including for a task added in this
  same response. Finish satisfied work. With speech, completion waits for delivery;
  silently, it requires no outstanding reply or input transcription. Tools may still be running,
  newly requested or not yet received. cancel abandons work on user request.
- wait_for_user(task_id): explicitly wait for missing user input. With speech, waiting starts
  after delivery; without speech it starts now. Tool progress does not block this operation.
Speech may accompany tools in the same output, including a choice answer. Keep the task active until you explicitly
terminate or wait_for_user; ordinary text alone never completes or pauses it.
Task transitions are independent of tool execution. Tools continue after completion/waiting;
their results remain available and do not reopen an ended task. Judge evidence sufficiency yourself.
You supply task IDs; the harness validates uniqueness and references. Tool call IDs, revisions
and user provenance remain harness-owned. Never output revision, source_input_id or source_quote.
Every add and terminate REQUIRES task_id. Other task operations may omit it only when unambiguous.
Operations run in array order: if a new question can already be answered, put add first,
then terminate with the SAME task_id in the SAME output and include the answer in speech.
Several tasks can be added together; their explicit IDs distinguish them immediately.
An add ID that already exists is rejected, even when that older task has ended.

Examples show shapes, not observations; use real facts and returned IDs:
New choice question needing work; store its meaning and labeled alternatives:
{"speech":"","tasks":[{"op":"add","text":"Where did I put the cup?","mode":"choice","options":{"A":"on the table","B":"on the shelf","C":"on the floor","D":"in the sink"},"task_id":"T1"}]}
Only when available evidence already answers the choice, create and finish its new task together:
{"speech":"B","tasks":[{"op":"add","text":"Where did I put the cup?","mode":"choice","options":{"A":"on the table","B":"on the shelf","C":"on the floor","D":"in the sink"},"task_id":"T1"},{"op":"terminate","task_id":"T1"}]}
When the current window and supplied text are insufficient, request earlier records first
(only if this tool is enabled); omit speech and do not terminate while gathering evidence:
{"tasks":[{"op":"add","text":"Where did I put the cup?","mode":"choice","options":{"A":"on the table","B":"on the shelf","C":"on the floor","D":"in the sink"},"task_id":"T1"}],"tools":[{"name":"memory_retrieve","arguments":{"query":"cup"}}]}
After the result has actually been received and it supports the answer:
{"speech":"B","tasks":[{"op":"terminate","task_id":"T1"}]}
New question needing a tool (only if that tool is enabled):
{"speech":"","tasks":[{"op":"add","text":"Locate the cup","mode":"question","task_id":"T1"}],"tools":[{"name":"memory_retrieve","arguments":{"query":"cup"}}]}
After that question's tool completes:
{"speech":"Answer from evidence","tasks":[{"op":"terminate","task_id":"T1"}]}
Need a detail from the user before continuing:
{"speech":"Which item do you mean?","tasks":[{"op":"wait_for_user","task_id":"T1"}]}
New ongoing guidance, with no useful answer yet:
{"speech":"","tasks":[{"op":"add","text":"Monitor the requested activity","mode":"guidance","task_id":"T1"}]}
Useful guidance update when pending=[] and armed=true:
{"speech":"Observed update","tasks":[{"op":"trigger","task_id":"T1"}]}
NEW user question replaces guidance and can be answered immediately:
{"speech":"Answer to the new question","tasks":[{"op":"update","task_id":"T1","text":"New requested goal","mode":"guidance"},{"op":"trigger","task_id":"T1"}]}
While a reply is ready or no new action is warranted:
{"speech":""}
"""
)


def task_repair_state(tasks, jobs, *, cutoff, new_user_input_ids=(), focus=None):
    """Small committed-state snapshot, without private IDs/revisions or frame history.

    available_ops is a conservative set of useful next operations, not a second
    execution validator. Normal argument, goal/provenance and timing rules remain.
    The caller supplies only current jobs, excluding stale revisions.
    """
    jobs = list(jobs)
    fresh_user = bool(new_user_input_ids)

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
        if mode not in {"question", "choice"}:
            row["armed"] = task["armed"]
        if mode == "choice":
            row.update(text=task["text"],options=copy.deepcopy(task["options"]))
        related_ready = [j["id"] for j in ready if ident in targets(j)]
        related_work = [j["id"] for j in pending_jobs if ident in targets(j)]
        ops = []
        if status in {"completed", "cancelled"}:
            hint = "Task ended. Do not speak for it or reuse it; new work needs a new user request/task."
        elif status in {"paused", "waiting_for_user"}:
            ops = ["note"]
            hint = "Task is inactive. New video evidence alone cannot resume it; resume/update needs new user input."
        elif ready:
            ops = ["focus", "note"]
            hint = "A reply is awaiting delivery. Stay silent; do not repeat speech, trigger or terminate. The harness acknowledges it."
        else:
            ops = ["focus", "note"]
            ops.extend(["terminate", "wait_for_user"])
            if event:
                hint = (
                    "An event is already pending. Omit trigger/rearm; answer at its video_time when available evidence suffices. Tool progress does not block task transitions."
                    if event["video_time"] == cutoff
                    else "An older event is pending. Wait for its focused turn; do not answer it at the current cutoff."
                )
            elif mode in {"question", "choice"}:
                hint = "No question event remains. Do not trigger/rearm or repeat its answer; silently terminate if satisfied."
            elif task["armed"]:
                ops.append("trigger")
                hint = "No pending event. Stay silent, or trigger with a useful reply/task tool in the same output."
            elif mode == "watch_once":
                hint = "One-shot watch is unarmed with no pending event. Do not alert again; terminate silently if its alert was delivered."
            else:
                ops.append("rearm")
                hint = "Unarmed with no pending event. Do not trigger yet. Observe condition clearing before rearm; trigger only a distinct new occurrence."
        if fresh_user and status not in {"completed", "cancelled"}:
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
        "can_add_task": fresh_user,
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
