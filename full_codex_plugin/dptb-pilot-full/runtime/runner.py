from __future__ import annotations

import asyncio
import json
import os
import signal
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from .artifacts import is_artifact_producer, record_task
from .config import load_config, resolve_profile, state_root
from .executors import RemoteExecutor
from .registry import ToolRegistry
from .state import StateStore, file_lock, utc_now


async def run_once(session_id: str = "default") -> dict[str, object]:
    store = StateStore(session_id=session_id)
    with file_lock(store.session / "runner-cycle"):
        return await _run_once(session_id)


async def _run_once(session_id: str = "default") -> dict[str, object]:
    store = StateStore(session_id=session_id)
    # DSH enqueues durable submissions; the independent runner owns network I/O.
    from .dsh import submit_queued, tick as dsh_tick

    await submit_queued(store)
    remote = RemoteExecutor(ToolRegistry())
    updated = []

    async def poll(task: dict[str, object]) -> None:
        if task.get("status") not in {"submitted", "running"} or not task.get("remote_task_id"):
            return
        previous_status = str(task.get("status") or "")
        task_dir = Path(task.get("task_dir") or store.files / "runs" / str(task.get("workflow_id")) / str(task.get("task_id")))
        try:
            profile_id = str(task.get("profile_id") or "")
            profile = task.get("profile_snapshot")
            if profile is None:
                profile_id, profile = resolve_profile(profile_id or None)
            if task.get("profile_snapshot") is None and task.get("workflow_id"):
                parent = store.load("workflows", str(task["workflow_id"])) or {}
                if parent.get("host") == "dsh" and parent.get("profile_snapshot") is not None:
                    profile = parent["profile_snapshot"]
            status = (await remote.status(profile_id, profile, str(task["remote_task_id"]), task_dir)).lower()
            if status in {"succeeded", "finished", "completed"}:
                task["result"] = await remote.result(profile_id, profile, str(task["remote_task_id"]), task_dir)
                task["status"] = "succeeded"
                tool_name = str(task.get("tool") or "unknown")
                registry = remote.registry
                if tool_name in registry.names() and is_artifact_producer(tool_name, registry.get(tool_name).category):
                    record_task(store, str(task.get("task_id") or "task"), str(task["workflow_id"]) if task.get("workflow_id") else None, tool_name, task.get("result"), execution_mode=str(profile.get("type") or "Remote").title(), base_dir=task_dir, provenance={"remote_task_id": task.get("remote_task_id"), "submission_hash": task.get("submission_hash"), "profile_id": task.get("profile_id")})
            elif status in {"failed", "terminated", "cancelled", "unknown"}:
                task["status"] = "failed"
                task["error"] = f"Remote task status: {status}"
            else:
                task["status"] = "running"
            task["last_polled_at"] = utc_now()
            task.pop("last_poll_error", None)
            if task["status"] in {"succeeded", "failed"}:
                task["finished_at"] = utc_now()
            state_id = str(task.get("state_id") or f"{task.get('workflow_id')}-{task.get('task_id')}")
            store.save("tasks", state_id, task)
            updated.append({"task_id": task.get("task_id"), "status": task.get("status")})
            if task.get("status") != previous_status:
                store.append_event({"type": "task_status_changed", "workflow_id": task.get("workflow_id"), "task_id": task.get("task_id"), "from": previous_status, "to": task.get("status")})
        except Exception as exc:
            task["last_poll_error"] = f"{type(exc).__name__}: {exc}"
            state_id = str(task.get("state_id") or f"{task.get('workflow_id')}-{task.get('task_id')}")
            store.save("tasks", state_id, task)

    tasks = store.list("tasks")
    grace = max(30, int(load_config().get("submission_recovery_grace_seconds", 180)))
    for task in tasks:
        if task.get("status") != "submitting" or task.get("remote_task_id"):
            continue
        started_at = task.get("submission_started_at") or task.get("created_at")
        try:
            started = datetime.fromisoformat(str(started_at).replace("Z", "+00:00"))
            age = (datetime.now(timezone.utc) - started.astimezone(timezone.utc)).total_seconds()
        except (TypeError, ValueError):
            age = grace + 1
        if age >= grace:
            task["status"] = "submission_unknown"
            task["error"] = "The process ended during remote submission; check the scheduler before reconciling."
            task["recovery_detected_at"] = utc_now()
            store.save("tasks", str(task.get("state_id") or task.get("task_id")), task)
            store.append_event({"type": "submission_recovery_uncertain", "task_id": task.get("task_id"), "workflow_id": task.get("workflow_id")})

    await asyncio.gather(*(poll(task) for task in tasks))

    workflows = store.list("workflows")
    task_states = store.list("tasks")
    for workflow in workflows:
        workflow_id = str(workflow.get("workflow_id") or "")
        if workflow.get("status") != "running" or not workflow_id:
            continue
        related = [task for task in task_states if task.get("workflow_id") == workflow_id]
        if any(task.get("status") == "submitting" for task in related):
            continue
        if any(task.get("status") == "submission_unknown" for task in related):
            workflow["status"] = "needs_reconciliation"
            store.save("workflows", workflow_id, workflow)
            continue
        try:
            from .workflow import WorkflowEngine

            resumed = await WorkflowEngine(session_id=session_id).run(workflow_id, background=True)
            updated.append({"workflow_id": workflow_id, "status": resumed.get("status")})
        except Exception as exc:
            workflow["resume_error"] = f"{type(exc).__name__}: {exc}"
            store.save("workflows", workflow_id, workflow)
    from .continuation import tick

    return {"updated": updated, "wakeups": tick(store) + dsh_tick(store), "timestamp": utc_now()}


async def serve(session_id: str = "default", once: bool = False) -> None:
    if once:
        print(json.dumps(await run_once(session_id), ensure_ascii=False))
        return
    interval = load_config().get("poll_interval_seconds", 30)
    runner_dir = state_root() / "runner" / session_id
    stop_file = runner_dir / "stop.request"
    pid_file = runner_dir / "runner.pid"
    try:
        # Older releases shared one runner PID across all sessions. Ask it to
        # finish its current cycle before the new session runner takes over.
        legacy_pid_file = state_root() / "runner" / "runner.pid"
        if legacy_pid_file.exists():
            from .processes import process_alive
            try:
                legacy_pid = int(legacy_pid_file.read_text(encoding="utf-8").strip())
            except (OSError, ValueError):
                legacy_pid = None
            if process_alive(legacy_pid):
                (legacy_pid_file.parent / "stop.request").write_text("stop", encoding="utf-8")
                while process_alive(legacy_pid) and not stop_file.exists():
                    await asyncio.sleep(1)
        while not stop_file.exists():
            try:
                await run_once(session_id)
            except Exception as exc:
                StateStore(session_id=session_id).append_event({"type": "runner_error", "error_type": type(exc).__name__})
            for _ in range(int(interval)):
                if stop_file.exists():
                    break
                await asyncio.sleep(1)
    finally:
        pid_file.unlink(missing_ok=True)
        stop_file.unlink(missing_ok=True)


def main() -> int:
    from .bootstrap import initialize

    initialize()
    session_id = sys.argv[1] if len(sys.argv) > 1 else "default"
    once = "--once" in sys.argv
    asyncio.run(serve(session_id, once=once))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

