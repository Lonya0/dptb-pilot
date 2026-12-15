"""DSH's versioned stdio boundary and durable outbox; never calls a model.

The DSH host supplies session identity. Detached runners consume approved queued
tasks and write completion events even while the host is closed. Codex's CLI and
continuation transport remain independent.
"""
from __future__ import annotations

import asyncio
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import uuid
from typing import Any

from .config import resolve_profile, workspace_root
from .state import StateStore, atomic_write_json, file_lock, read_json, utc_now

PROTOCOL = 1


def session_key(host_id: str, session_id: str) -> str:
    if not host_id or not session_id:
        raise ValueError("DSH host and session identity are required")
    return "dsh-" + hashlib.sha256(json.dumps([host_id, session_id]).encode()).hexdigest()[:48]


def owner(store: StateStore, host_id: str, session_id: str) -> None:
    expected = {"host": "dsh", "host_id": host_id, "session_id": session_id,
                "workspace": str(workspace_root())}
    path = store.session / "dsh-owner.json"
    with file_lock(path):
        previous = read_json(path)
        if previous and previous != expected:
            raise ValueError("DSH session ownership mismatch")
        if not previous:
            atomic_write_json(path, expected)


def current(store: StateStore, identifier: str | None = None) -> dict[str, Any] | None:
    if identifier:
        value = store.load("continuations", identifier)
        if not value or value.get("host") != "dsh":
            raise ValueError("Unknown DSH continuation")
        return value
    return next((v for v in store.list("continuations") if v.get("host") == "dsh"
                 and v["status"] not in {"completed", "cancelled"}), None)


def begin(store: StateStore, goal: str) -> dict[str, Any]:
    from .continuation import change
    if not goal.strip():
        raise ValueError("Goal must describe the user's objective and acceptance criteria")
    with file_lock(store.session / "dsh-goal"):
        value = current(store)
        if value:
            return value
        identity = read_json(store.session / "dsh-owner.json")
        if not identity:
            raise ValueError("Missing DSH session owner")
        value = {"version": 1, "host": "dsh", "id": uuid.uuid4().hex,
                 "thread_id": identity["session_id"], "host_id": identity["host_id"],
                 "session_id": store.session_id, "workspace": str(workspace_root()),
                 "goal": goal, "targets": [], "status": "active", "cycle": 0,
                 "created_at": utc_now(), "event_id": None}
        store.save("continuations", value["id"], value)
        return value


def attach(store: StateStore, kind: str, identifier: str) -> dict[str, Any]:
    with file_lock(store.session / "dsh-goal"):
        return _attach(store, kind, identifier)


def _attach(store: StateStore, kind: str, identifier: str) -> dict[str, Any]:
    from .continuation import change
    value = current(store)
    if not value or value["status"] in {"paused", "needs_attention"}:
        raise ValueError("Begin/resume the user's continuation goal before submitting work")
    target = {"kind": kind, "id": identifier}
    targets = value["targets"] + ([] if target in value["targets"] else [target])
    event_id = value.get("event_id")
    event = store.load("wakeups", event_id) if event_id else None
    if event and not event.get("acknowledged_at"):
        if event["status"] != "pending":
            raise ValueError("Acknowledge the previous completion event before submitting another batch")
        change(store, "wakeups", event_id, status="superseded")
        event_id = None
    # DSH checks the live agent's idle state before delivery. No Stop hook needed.
    return change(store, "continuations", value["id"], targets=targets, status="waiting", event_id=event_id)


def tick(store: StateStore) -> list[str]:
    from .continuation import change, ready, summary
    created = []
    with file_lock(store.session / "dsh-goal"):
        for goal in store.list("continuations"):
            if goal.get("host") != "dsh" or goal["status"] != "waiting":
                continue
            done, targets = ready(store, goal)
            if not done:
                continue
            existing = store.load("wakeups", goal["event_id"]) if goal.get("event_id") else None
            if existing and not existing.get("acknowledged_at"):
                continue
            event_id = uuid.uuid4().hex
            path = summary(store, goal, event_id, targets)
            event = {"version": 1, "host": "dsh", "id": event_id, "goal_id": goal["id"],
                     "thread_id": goal["thread_id"], "host_id": goal["host_id"],
                     "session_id": store.session_id, "workspace": str(workspace_root()),
                     "status": "pending", "summary_path": str(path),
                     "client_message_id": str(uuid.uuid4()), "created_at": utc_now()}
            store.save("wakeups", event_id, event)
            change(store, "continuations", goal["id"], event_id=event_id, cycle=goal["cycle"] + 1)
            created.append(event_id)
    return created


async def submit_queued(store: StateStore) -> None:
    """Called only inside the runner-cycle lock. No replay of submitting tasks."""
    from .registry import ToolRegistry, resolve_paths, resolve_workspace_strings
    from .executors.remote import RemoteExecutor, RemoteSubmissionUncertain
    registry = ToolRegistry()

    async def submit(task: dict[str, Any]) -> None:
        if task.get("host") != "dsh" or task.get("status") != "queued" or task.get("workflow_id"):
            return
        task.update(status="submitting", submission_started_at=utc_now())
        store.save("tasks", task["state_id"], task)
        try:
            profile_id, profile = resolve_profile(task["profile_id"])
            if profile != task["profile_snapshot"]:
                raise ValueError("Execution profile changed since approval; submit a newly approved task")
            spec = registry.get(task["tool"])
            registry.validate_args(task["tool"], task["args"])
            values = resolve_workspace_strings(resolve_paths(spec.function, task["args"], workspace_root()), workspace_root())
            response = await RemoteExecutor(registry).submit(profile_id, profile, task["tool"], values, Path(task["task_dir"]))
            task.update(status="submitted", remote_task_id=response["remote_task_id"],
                        submission_hash=response.get("submission_hash"), remote_submission=response,
                        bohrium_job_id=response.get("bohrium_job_id"), slurm_job_id=response.get("slurm_job_id"))
        except RemoteSubmissionUncertain as exc:
            task.update(status="submission_unknown", error=str(exc))
        except Exception as exc:
            task.update(status="failed", error=f"{type(exc).__name__}: {exc}", finished_at=utc_now())
        store.save("tasks", task["state_id"], task)
        store.append_event({"type": "dsh_submission", "task_id": task["state_id"], "status": task["status"]})

    from .config import load_config
    semaphore = asyncio.Semaphore(load_config().get("max_parallelism", 4))
    async def bounded(task: dict[str, Any]) -> None:
        async with semaphore:
            await submit(task)
    await asyncio.gather(*(bounded(task) for task in store.list("tasks")))


async def cli_call(store: StateStore, argv: list[str], *, values: Any = None) -> dict[str, Any]:
    """Reuse CLI behavior without serializing arguments through a shell or temp file."""
    from . import cli
    args = cli.build_parser().parse_args(["--session-id", store.session_id, *argv])
    if values is not None:
        args.input_json = json.dumps(values, ensure_ascii=False)
    captured = io.StringIO()
    with contextlib.redirect_stdout(captured):
        await cli.dispatch(args)
    result = json.loads(captured.getvalue())
    if not result.get("ok"):
        raise RuntimeError(result.get("error") or "Runtime command failed")
    return result


def digest(plan: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(plan, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()


async def dispatch(request: dict[str, Any]) -> dict[str, Any]:
    from . import cli
    from .continuation import change, ready
    from .registry import ToolRegistry
    from .workflow import WorkflowEngine, validate_plan
    from jsonschema import Draft202012Validator

    if request.get("version") != PROTOCOL:
        raise ValueError("Unsupported DSH IPC protocol version")
    host_id, session_id = str(request.get("host_id") or ""), str(request.get("session_id") or "")
    store = StateStore(session_id=session_key(host_id, session_id))
    owner(store, host_id, session_id)
    operation = request.get("operation")
    params = request.get("params") or {}
    if not isinstance(params, dict):
        raise ValueError("params must be an object")
    approved = request.get("approved") is True  # Only the host supplies this, never tool args.
    registry = ToolRegistry()
    engine = WorkflowEngine(session_id=store.session_id, registry=registry)

    if operation == "catalog":
        return {"tools": registry.catalog(), "protocol": PROTOCOL}
    if operation == "tool.schema":
        return registry.get(params["name"]).schema()
    if operation in {"profile.upsert", "profile.import_dispatcher"}:
        if not approved:
            raise ValueError("Profile changes require user approval")
        if operation == "profile.import_dispatcher":
            from .config import import_dispatcher_profile
            return import_dispatcher_profile(params["id"], params["file"], params["step"], params["key_file"])
        from .config import upsert_profile
        profile = params["profile"]
        if any(key.lower() in {"password", "token", "secret", "api_key", "access_key", "app_key"} for key in profile):
            raise ValueError("Use the OS credential store for secrets")
        return upsert_profile(params["id"], profile)
    if operation in {"tool.call", "task.submit"}:
        name, values = params["name"], params.get("arguments", {})
        spec = registry.get(name)
        Draft202012Validator(spec.schema()).validate(values)
        if spec.requires_confirmation and not approved:
            raise ValueError("User approval is required for this calculation")
        if operation == "tool.call":
            result = await cli_call(store, ["tool", "call", name, *( ["--confirmed"] if approved else [])], values=values)
            if not result["ok"] or result.get("data", {}).get("status") == "failed":
                raise RuntimeError(result.get("error") or result["data"].get("error") or "Tool failed")
            return result
        if not approved:
            raise ValueError("Remote submission requires approval")
        profile_id, profile = resolve_profile(params.get("profile"))
        if any(key.lower() in {"password", "token", "secret", "api_key", "access_key", "app_key"} for key in profile):
            raise ValueError("Move plaintext profile credentials to the OS credential store before submission")
        if profile["type"].lower() not in {"bohrium", "slurm"} or not spec.remote_capable:
            raise ValueError("Task submit requires a remote-capable tool and Bohrium/Slurm profile")
        request_id = str(request.get("request_id") or "")
        if not request_id:
            raise ValueError("Submission request_id is required")
        task_id = hashlib.sha256((store.session_id + request_id).encode()).hexdigest()
        fingerprint = digest({"tool": name, "arguments": values, "profile": profile})
        with file_lock(store.session / "runner-cycle"):
            previous = store.load("tasks", task_id)
            if previous:
                if previous.get("request_fingerprint") != fingerprint:
                    raise ValueError("Submission request ID reused with different parameters")
                cli._ensure_runner(store.session_id)
                return previous
            goal = current(store)
            if not goal or goal["status"] in {"paused", "needs_attention"}:
                raise ValueError("Begin/resume a continuation goal before remote submission")
            state = {"host": "dsh", "state_id": task_id, "task_id": task_id, "workflow_id": None,
                     "tool": name, "args": values, "status": "queued", "profile_id": profile_id,
                     "profile_snapshot": profile, "execution_mode": profile["type"].title(),
                     "request_fingerprint": fingerprint, "idempotency_key": task_id,
                     "task_dir": str(store.files / "runs" / "standalone" / task_id), "created_at": utc_now()}
            attach(store, "tasks", task_id)
            store.save("tasks", task_id, state)
        return {**state, "runner": cli._ensure_runner(store.session_id)}

    if operation in {"workflow.validate", "workflow.commit", "workflow.review"}:
        plan = validate_plan(params["plan"], registry)
        if operation == "workflow.commit":
            # Ignore caller-supplied IDs so a commit cannot overwrite approved work.
            plan.pop("workflow_id", None)
            value = engine.commit(plan)
            if plan["execution"]["mode"].lower() != "local":
                profile_id, profile = resolve_profile(plan["execution"].get("profile_id"))
                if any(key.lower() in {"password", "token", "secret", "api_key", "access_key", "app_key"} for key in profile):
                    raise ValueError("Move plaintext profile credentials to the OS credential store")
                value.update(host="dsh", profile_snapshot=profile)
                value["execution"]["profile_id"] = profile_id
                store.save("workflows", value["workflow_id"], value)
            return {**value, "plan_digest": digest(value)}
        if operation == "workflow.review":
            from .rag import search
            return {"plan": plan, "evidence": search(plan["title"] + " " + " ".join(n["tool"] for n in plan["tasks"]), 5)}
        return plan
    if operation in {"workflow.get", "workflow.approve", "workflow.reject", "workflow.run"}:
        workflow_id = params["id"]
        with file_lock(store.session / "runner-cycle"):
            value = store.load("workflows", workflow_id)
            if not value:
                raise ValueError("Unknown workflow")
            if operation == "workflow.get":
                return {"workflow": value, "plan_digest": digest(value)}
            if operation == "workflow.approve":
                if not approved or params.get("plan_digest") != digest(value):
                    raise ValueError("Approve the exact current workflow plan before execution")
                return engine.decide(workflow_id, "approved")
            if operation == "workflow.reject":
                return engine.decide(workflow_id, "rejected")
            if value.get("approval") != "approved" or value["status"] not in {"approved", "running"}:
                raise ValueError("Only an approved workflow can be queued")
            if value.get("host") == "dsh" and value.get("profile_snapshot") is not None:
                profile_id, profile = resolve_profile(value["execution"].get("profile_id"))
                if profile != value["profile_snapshot"]:
                    raise ValueError("Execution profile changed since workflow approval; review and approve a new workflow")
            attach(store, "workflows", workflow_id)
            # The runner owns *all* workflow execution, including local nodes.
            value.update(host="dsh", status="running")
            store.save("workflows", workflow_id, value)
        return {**value, "runner": cli._ensure_runner(store.session_id)}

    if operation.startswith("continuation."):
        action = operation.split(".")[1]
        if action == "begin":
            return begin(store, params["goal"])
        if action == "status":
            return {"goals": store.list("continuations"), "events": store.list("wakeups")}
        with file_lock(store.session / "dsh-goal"):
            goal = current(store, params.get("id"))
            if not goal:
                raise ValueError("No active continuation")
            if action == "acknowledge":
                event = store.load("wakeups", params["event_id"])
                if not event or goal.get("event_id") != event["id"] or event["goal_id"] != goal["id"]:
                    raise ValueError("Event does not belong to this goal")
                if goal["status"] in {"paused", "cancelled"}:
                    raise ValueError("Goal is paused")
                if event.get("acknowledged_at"):
                    return goal
                change(store, "wakeups", event["id"], acknowledged_at=utc_now(), status="acknowledged")
                return change(store, "continuations", goal["id"], status="analyzing", targets=[])
            if action == "complete":
                event = store.load("wakeups", goal["event_id"]) if goal.get("event_id") else None
                if goal.get("targets") or (event and not event.get("acknowledged_at")) or not params.get("summary", "").strip():
                    raise ValueError("Inspect and acknowledge results before completing the goal")
                return change(store, "continuations", goal["id"], status="completed", summary=params["summary"])
            if action not in {"wait", "pause", "resume"}:
                raise ValueError("Unknown continuation operation")
            if goal["status"] in {"completed", "cancelled"}:
                raise ValueError("Goal is closed")
            if action == "wait" and not goal.get("targets"):
                raise ValueError("No attached work")
            return change(store, "continuations", goal["id"], status="paused" if action == "pause" else "waiting" if goal.get("targets") else "active", reason=params.get("reason"))

    if operation == "outbox.list":
        tick(store)
        return [e for e in store.list("wakeups") if e.get("host") == "dsh" and e["status"] != "superseded" and not e.get("acknowledged_at")
                and (current(store, e["goal_id"]) or {}).get("status") == "waiting"]
    if operation == "outbox.claim":
        with file_lock(store.session / "dsh-goal"):
            event = store.load("wakeups", params["id"])
            if not event or event.get("host") != "dsh" or event["status"] != "pending":
                return {"claimed": False}
            if (current(store, event["goal_id"]) or {}).get("status") != "waiting":
                return {"claimed": False}
            event = change(store, "wakeups", event["id"], status="delivering", claim=params["claim"], enqueue_attempted=True)
            return {"claimed": True, "event": event}
    if operation == "outbox.record":
        with file_lock(store.session / "dsh-goal"):
            event = store.load("wakeups", params["id"])
            if not event or event.get("claim") != params.get("claim"):
                raise ValueError("Outbox claim mismatch")
            if params["status"] not in {"queued", "delivery_unknown"}:
                raise ValueError("Invalid delivery state")
            if event.get("acknowledged_at"):
                return event
            return change(store, "wakeups", event["id"], status=params["status"])

    if operation == "task.list":
        return store.list("tasks")
    if operation == "workflow.list":
        return store.list("workflows")
    if operation == "task.cancel":
        if not approved:
            raise ValueError("Cancellation requires user confirmation")
        with file_lock(store.session / "runner-cycle"):
            task = store.load("tasks", params["id"])
            if task and task["status"] == "queued":
                return change(store, "tasks", params["id"], status="cancelled", finished_at=utc_now())
            return await cli_call(store, ["task", "cancel", params["id"]])
    if operation == "task.status":
        value = store.load("tasks", params["id"])
        if not value:
            raise ValueError("Unknown task")
        return value
    if operation == "task.wait":
        from .continuation import TERMINAL
        timeout = float(params.get("timeout", 30))
        if not 0 < timeout <= 60:
            raise ValueError("task.wait timeout must be between 0 and 60 seconds; use continuation.wait for long work")
        deadline = asyncio.get_running_loop().time() + timeout
        while True:
            value = store.load("tasks", params["id"])
            if not value:
                raise ValueError("Unknown task")
            if value["status"] in TERMINAL or asyncio.get_running_loop().time() >= deadline:
                return value
            await asyncio.sleep(min(1, max(0, deadline - asyncio.get_running_loop().time())))
    if operation == "task.reconcile":
        if not approved:
            raise ValueError("Reconciliation requires user confirmation")
        if bool(params.get("mark_not_submitted")) == bool(params.get("submission_hash")):
            raise ValueError("Choose exactly one reconciliation outcome")
        flags = ["--mark-not-submitted"] if params.get("mark_not_submitted") else ["--submission-hash", params["submission_hash"]]
        if params.get("slurm_job_id"):
            flags += ["--slurm-job-id", params["slurm_job_id"]]
        with file_lock(store.session / "runner-cycle"):
            result = await cli_call(store, ["task", "reconcile", params["id"], *flags])
        cli._ensure_runner(store.session_id)
        return result
    commands = {
        "status": ["status"], "config.show": ["config", "show"],
        "profile.list": ["config", "profile", "list"],
        "runner.status": ["runner", "status"], "runner.start": ["runner", "start"], "runner.stop": ["runner", "stop"],
        "rag.search": ["rag", "search", "--query", str(params.get("query", "")), "--n-results", str(params.get("n_results", 5))],
        "rag.sources": ["rag", "sources"], "rag.doctor": ["rag", "doctor"], "rag.rebuild": ["rag", "rebuild"],
        "artifact.list": ["artifact", "list"],
    }
    if operation in {"artifact.preview", "artifact.stage", "artifact.download"}:
        args = ["artifact", operation.split(".")[1], params["id"]]
        if params.get("output_name"):
            args += ["--output-name", params["output_name"]]
        return await cli_call(store, args)
    if operation in commands:
        return await cli_call(store, commands[operation])
    raise ValueError(f"Unsupported operation: {operation}")


def main() -> int:
    # Exactly one JSON frame on stdout. Libraries and import diagnostics go to stderr.
    try:
        request = json.loads(sys.stdin.read())
        workspace = Path(request["workspace"]).expanduser()
        if not workspace.is_absolute() or not workspace.is_dir():
            raise ValueError("workspace must be an existing absolute directory")
        os.environ["DPTB_PILOT_WORKSPACE"] = str(workspace.resolve())
        for key in ("CODEX_THREAD_ID", "CODEX_SESSION_ID", "CODEX_WORKSPACE_ROOT", "DPTB_PILOT_CONFIG"):
            os.environ.pop(key, None)
        with contextlib.redirect_stdout(sys.stderr):
            from .bootstrap import initialize
            initialize()
            result = asyncio.run(dispatch(request))
        response = {"version": PROTOCOL, "ok": True, "data": result, "error": None}
    except Exception as exc:
        response = {"version": PROTOCOL, "ok": False, "data": None,
                    "error": {"code": "DPTB_RUNTIME_ERROR", "message": f"{type(exc).__name__}: {exc}"}}
    print(json.dumps(response, ensure_ascii=False, default=str, allow_nan=False))
    return 0 if response["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
