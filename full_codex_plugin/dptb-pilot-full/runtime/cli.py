from __future__ import annotations

import argparse
import asyncio
import getpass
import hashlib
import json
import os
import signal
import subprocess
import sys
import uuid
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve()
PLUGIN_ROOT = HERE.parents[1]
from .bootstrap import initialize

REPO_ROOT = initialize()

from .artifacts import download_artifact, find_artifact, is_artifact_producer, list_artifacts, preview_artifact, record_task, stage_artifact
from .config import (
    get_secret,
    load_config,
    python_executable,
    redacted_config,
    resolve_profile,
    save_config,
    select_profile,
    set_secret,
    state_root,
    upsert_profile,
    workspace_root,
)
from .rag import rebuild as rebuild_rag
from .rag import search as search_rag
from .rag import sources as rag_sources
from .rag import doctor as rag_doctor
from .registry import ToolRegistry, resolve_paths, resolve_workspace_strings
from .runner import run_once
from .state import StateStore
from .state import utc_now
from .state import file_lock
from . import continuation
from .processes import background_process_options, process_alive
from .workflow import WorkflowEngine, validate_plan


def _result(data: Any = None, *, error: str | None = None, events: list[Any] | None = None, artifacts: list[Any] | None = None) -> int:
    payload = {"ok": error is None, "data": data, "events": events or [], "artifacts": artifacts or [], "error": error}
    print(json.dumps(payload, ensure_ascii=False, indent=2, default=str))
    return 0 if error is None else 1


def _load_json(path: str) -> dict[str, Any]:
    value = json.loads(Path(path).expanduser().read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("JSON input must be an object")
    return value


def _store(args: argparse.Namespace) -> StateStore:
    return StateStore(session_id=args.session_id)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="dptb", description="DPTB Pilot serverless Codex runtime")
    parser.add_argument("--session-id", default=os.getenv("DPTB_PILOT_SESSION_ID", "default"))
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("status")
    tool = sub.add_parser("tool")
    tool_sub = tool.add_subparsers(dest="tool_command", required=True)
    tool_sub.add_parser("list")
    schema = tool_sub.add_parser("schema")
    schema.add_argument("name")
    call = tool_sub.add_parser("call")
    call.add_argument("name")
    call.add_argument("--input-json", default="{}")
    call.add_argument("--input-file")
    call.add_argument("--confirmed", action="store_true")
    call.add_argument("--timeout", type=float)

    workflow = sub.add_parser("workflow")
    workflow_sub = workflow.add_subparsers(dest="workflow_command", required=True)
    validate = workflow_sub.add_parser("validate")
    validate.add_argument("--file", required=True)
    commit = workflow_sub.add_parser("commit")
    commit.add_argument("--file", required=True)
    run = workflow_sub.add_parser("run")
    run.add_argument("--id", required=True)
    review = workflow_sub.add_parser("review-context")
    review.add_argument("--file", required=True)
    approve = workflow_sub.add_parser("approve")
    approve.add_argument("--id", required=True)
    reject = workflow_sub.add_parser("reject")
    reject.add_argument("--id", required=True)
    workflow_sub.add_parser("list")

    task = sub.add_parser("task")
    task_sub = task.add_subparsers(dest="task_command", required=True)
    submit = task_sub.add_parser("submit")
    submit.add_argument("name")
    submit.add_argument("--input-json", default="{}")
    submit.add_argument("--input-file")
    submit.add_argument("--profile")
    submit.add_argument("--submit-only", action="store_true")
    submit.add_argument("--confirmed", action="store_true")
    submit.add_argument("--timeout", type=float)
    for command in ("status", "wait", "cancel"):
        item = task_sub.add_parser(command)
        item.add_argument("id")
        item.add_argument("--timeout", type=float, default=0)
    reconcile = task_sub.add_parser("reconcile")
    reconcile.add_argument("id")
    reconcile.add_argument("--submission-hash")
    reconcile.add_argument("--slurm-job-id")
    reconcile.add_argument("--mark-not-submitted", action="store_true")

    artifact = sub.add_parser("artifact")
    artifact_sub = artifact.add_subparsers(dest="artifact_command", required=True)
    artifact_sub.add_parser("list")
    for command in ("preview", "stage"):
        item = artifact_sub.add_parser(command)
        item.add_argument("id")
    download = artifact_sub.add_parser("download")
    download.add_argument("id")
    download.add_argument("--output-name")
    download.add_argument("--overwrite", action="store_true")

    rag = sub.add_parser("rag")
    rag_sub = rag.add_subparsers(dest="rag_command", required=True)
    search = rag_sub.add_parser("search")
    search.add_argument("--query", required=True)
    search.add_argument("--n-results", type=int, default=5)
    rag_sub.add_parser("sources")
    rag_sub.add_parser("rebuild")
    rag_sub.add_parser("doctor")

    config = sub.add_parser("config")
    config_sub = config.add_subparsers(dest="config_command", required=True)
    config_sub.add_parser("show")
    profile = config_sub.add_parser("profile")
    profile_sub = profile.add_subparsers(dest="profile_command", required=True)
    upsert = profile_sub.add_parser("upsert")
    upsert.add_argument("id")
    upsert.add_argument("--input-json", required=True)
    select = profile_sub.add_parser("select")
    select.add_argument("id")
    profile_sub.add_parser("list")
    importer = profile_sub.add_parser("import-dispatcher")
    importer.add_argument("id")
    importer.add_argument("--file", required=True)
    importer.add_argument("--step", required=True)
    importer.add_argument("--key-file", required=True)

    runner = sub.add_parser("runner")
    runner_sub = runner.add_subparsers(dest="runner_command", required=True)
    runner_sub.add_parser("status")
    runner_sub.add_parser("poll")
    runner_sub.add_parser("start")
    runner_sub.add_parser("stop")
    continuation_parser = sub.add_parser("continuation")
    continuation_sub = continuation_parser.add_subparsers(dest="continuation_command", required=True)
    begin = continuation_sub.add_parser("begin")
    begin.add_argument("--goal", required=True)
    continuation_sub.add_parser("doctor")
    continuation_sub.add_parser("status")
    waiting = continuation_sub.add_parser("wait")
    waiting.add_argument("--id")
    attach = continuation_sub.add_parser("attach")
    attach.add_argument("--kind", choices=["tasks", "workflows"], required=True)
    attach.add_argument("--target-id", required=True)
    acknowledge = continuation_sub.add_parser("acknowledge")
    acknowledge.add_argument("--id", required=True)
    acknowledge.add_argument("--event-id", required=True)
    complete = continuation_sub.add_parser("complete")
    complete.add_argument("--id", required=True)
    complete.add_argument("--summary", required=True)
    pause = continuation_sub.add_parser("pause")
    pause.add_argument("--id", required=True)
    pause.add_argument("--reason", required=True)
    resume = continuation_sub.add_parser("resume")
    resume.add_argument("--id", required=True)
    return parser


def _input(args: argparse.Namespace) -> dict[str, Any]:
    if args.input_file:
        return _load_json(args.input_file)
    value = json.loads(args.input_json)
    if not isinstance(value, dict):
        raise ValueError("Input JSON must be an object")
    return value


def _fingerprint(tool: str, values: dict[str, Any], profile_id: str) -> tuple[str, str]:
    encoded = json.dumps({"tool": tool, "args": values, "profile": profile_id}, ensure_ascii=False, sort_keys=True, default=str)
    key = hashlib.sha256(encoded.encode("utf-8")).hexdigest()
    return key, hashlib.sha256((key + ":" + profile_id).encode("utf-8")).hexdigest()


def _runner_paths(session_id: str = "default") -> tuple[Path, Path]:
    StateStore(session_id=session_id)  # Validate before constructing a filesystem path.
    directory = state_root() / "runner" / session_id
    return directory / "runner.pid", directory / "stop.request"


def _pid_alive(pid: int) -> bool:
    return process_alive(pid)


def _ensure_runner(session_id: str) -> dict[str, Any]:
    pid_file, _ = _runner_paths(session_id)
    with file_lock(pid_file.parent / "start-guard"):
        return _start_runner(session_id)


def _start_runner(session_id: str) -> dict[str, Any]:
    pid_file, stop_file = _runner_paths(session_id)
    pid_file.parent.mkdir(parents=True, exist_ok=True)
    if pid_file.exists():
        try:
            pid = int(pid_file.read_text(encoding="utf-8").strip())
            if _pid_alive(pid):
                stop_file.unlink(missing_ok=True)
                return {"running": True, "pid": pid}
        except (OSError, ValueError):
            pass
        pid_file.unlink(missing_ok=True)
    stop_file.unlink(missing_ok=True)
    process = subprocess.Popen(
        [python_executable(), "-m", "runtime.runner", session_id],
        cwd=PLUGIN_ROOT,
        env={
            **os.environ,
            "DPTB_PILOT_REPO_ROOT": str(REPO_ROOT),
            "DPTB_PILOT_WORKSPACE": str(workspace_root()),
            "DPTB_PILOT_SESSION_ID": session_id,
            "PYTHONPATH": os.pathsep.join([str(PLUGIN_ROOT), str(REPO_ROOT), os.environ.get("PYTHONPATH", "")]),
        },
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        **background_process_options(new_group=True),
        start_new_session=(os.name != "nt"),
    )
    pid_file.write_text(str(process.pid), encoding="utf-8")
    return {"running": True, "pid": process.pid}


async def dispatch(args: argparse.Namespace) -> int:
    try:
        registry = ToolRegistry()
        if args.command == "status":
            config = redacted_config()
            return _result({"version": 1, "workspace_root": str(workspace_root()), "state_root": str(state_root()), "config": config, "tool_count": len(registry.names()), "tool_import_errors": registry.errors, "mcp_server": False, "backend_server": False})
        if args.command == "tool":
            if args.tool_command == "list":
                registry.discover()
                return _result(registry.catalog())
            if args.tool_command == "schema":
                return _result(registry.get(args.name).schema())
            raw_values = _input(args)
            spec = registry.get(args.name)
            if spec.requires_confirmation and not args.confirmed:
                raise ValueError(f"Tool {args.name} requires explicit parameter confirmation; pass --confirmed after user approval")
            values = resolve_workspace_strings(resolve_paths(spec.function, raw_values, workspace_root()), workspace_root())
            store = _store(args)
            task_id = uuid.uuid4().hex
            task_dir = store.files / "runs" / "standalone" / task_id
            state = {"state_id": task_id, "task_id": task_id, "workflow_id": None, "tool": args.name, "args": raw_values, "status": "running", "created_at": utc_now(), "task_dir": str(task_dir), "execution_mode": "Local"}
            state["idempotency_key"], state["submission_hash"] = _fingerprint(args.name, raw_values, "local")
            store.save("tasks", task_id, state)
            from .executors.local import LocalExecutor
            response = await LocalExecutor(registry).invoke(args.name, values, task_dir=task_dir, timeout=args.timeout)
            state.update({"status": response.get("status"), "result": response.get("result"), "error": response.get("error"), "stdout": response.get("stdout"), "stderr": response.get("stderr"), "duration_seconds": response.get("duration_seconds"), "finished_at": utc_now()})
            store.save("tasks", task_id, state)
            store.append_event({"type": "task_finished", "task_id": task_id, "tool": args.name, "status": state["status"], "error": state.get("error")})
            artifacts = []
            if state["status"] == "succeeded" and is_artifact_producer(args.name, spec.category):
                artifacts = record_task(store, task_id, None, args.name, state.get("result"), execution_mode="Local", base_dir=task_dir)
            return _result(state, artifacts=artifacts)
        if args.command == "workflow":
            engine = WorkflowEngine(session_id=args.session_id, registry=registry)
            if args.workflow_command == "validate":
                return _result(validate_plan(_load_json(args.file), registry))
            if args.workflow_command == "commit":
                return _result(engine.commit(_load_json(args.file)))
            if args.workflow_command == "run":
                stored = engine.store.load("workflows", args.id) or {}
                remote_mode = str(stored.get("execution", {}).get("mode", "Local")).lower() != "local"
                if stored.get("approval") != "approved":
                    raise ValueError("Workflow must be approved before it can run")
                goal = continuation.attach(engine.store, "workflows", args.id, str(stored.get("title") or "Complete the approved workflow")) if remote_mode else None
                with file_lock(engine.store.session / "runner-cycle"):
                    value = await engine.run(args.id, background=bool(goal))
                if goal:
                    value["continuation"] = goal
                    value["goal_complete"] = False
                if value.get("status") == "running":
                    value["runner"] = _ensure_runner(args.session_id)
                workflow_artifacts = [item for item in list_artifacts(engine.store) if item.get("workflow_id") == args.id]
                return _result(value, artifacts=workflow_artifacts)
            if args.workflow_command == "approve":
                return _result(engine.decide(args.id, "approved"))
            if args.workflow_command == "reject":
                return _result(engine.decide(args.id, "rejected"))
            if args.workflow_command == "review-context":
                plan = validate_plan(_load_json(args.file), registry)
                queries = [
                    f"DeePTB scientific validity {plan['title']} {plan['summary']}",
                    "DeePTB workflow inputs outputs dependencies " + " ".join(task["tool"] for task in plan["tasks"]),
                    "DeePTB common workflow mistakes and risks " + str(plan["risks"]),
                ]
                return _result({"plan": plan, "evidence": [search_rag(query, 3) for query in queries]})
            return _result(await engine.list())
        if args.command == "task":
            store = _store(args)
            if args.task_command == "submit":
                spec = registry.get(args.name)
                if spec.requires_confirmation and not args.confirmed:
                    raise ValueError(f"Tool {args.name} requires explicit parameter confirmation; pass --confirmed after user approval")
                values = _input(args)
                task_id = uuid.uuid4().hex
                profile_id, profile = resolve_profile(args.profile)
                task_dir = store.files / "runs" / "standalone" / task_id
                idempotency_key, submission_hash = _fingerprint(args.name, values, profile_id)
                state = {"state_id": task_id, "task_id": task_id, "workflow_id": None, "tool": args.name, "args": values, "status": "running" if str(profile.get("type", "local")).lower() == "local" else "submitting", "created_at": utc_now(), "task_dir": str(task_dir), "profile_id": profile_id, "profile_snapshot": profile, "execution_mode": str(profile.get("type") or "local").title(), "idempotency_key": idempotency_key, "submission_hash": submission_hash}
                store.save("tasks", task_id, state)
                remote_mode = str(profile.get("type", "local")).lower() != "local"
                goal = continuation.attach(store, "tasks", task_id, f"Complete {args.name} and inspect its results") if remote_mode else None
                if str(profile.get("type", "local")).lower() == "local":
                    from .executors.local import LocalExecutor

                    response = await LocalExecutor(registry).invoke(args.name, resolve_workspace_strings(resolve_paths(registry.get(args.name).function, values, workspace_root()), workspace_root()), task_dir=task_dir, timeout=args.timeout)
                    status = response.get("status")
                    result = response.get("result")
                    remote = None
                    state["stdout"] = response.get("stdout")
                    state["stderr"] = response.get("stderr")
                    state["error"] = response.get("error")
                else:
                    from .executors.remote import RemoteExecutor

                    try:
                        response = await RemoteExecutor(registry).submit(profile_id, profile, args.name, resolve_workspace_strings(resolve_paths(registry.get(args.name).function, values, workspace_root()), workspace_root()), task_dir)
                        status = "submitted"
                        result = response.get("remote")
                        remote = response.get("remote_task_id")
                        state.update({"remote_submission": response, "bohrium_job_id": response.get("bohrium_job_id"), "slurm_job_id": response.get("slurm_job_id"), "submission_hash": response.get("submission_hash") or submission_hash})
                    except Exception as exc:
                        from .executors.remote import RemoteSubmissionUncertain
                        status = "submission_unknown" if isinstance(exc, RemoteSubmissionUncertain) else "failed"
                        result = None
                        remote = None
                        state["error"] = f"{type(exc).__name__}: {exc}"
                state.update({"status": status, "result": result, "remote_task_id": remote, "finished_at": utc_now() if status not in {"submitted", "submitting"} else None})
                store.save("tasks", task_id, state)
                artifact_records = []
                if status == "succeeded" and is_artifact_producer(args.name, spec.category):
                    if is_artifact_producer(args.name, registry.get(args.name).category):
                        artifact_records = record_task(store, task_id, None, args.name, result, execution_mode=str(profile.get("type") or "local").title(), base_dir=task_dir, provenance={"task_id": task_id, "profile_id": profile_id, "remote_task_id": remote, "submission_hash": state.get("submission_hash")})
                elif status == "submitted":
                    state["runner"] = _ensure_runner(args.session_id)
                if goal:
                    state["continuation"] = goal
                    state["goal_complete"] = False
                return _result(state, artifacts=artifact_records)
            if args.task_command == "reconcile":
                state = store.load("tasks", args.id)
                if not state or state.get("status") != "submission_unknown":
                    raise ValueError("Only a task in submission_unknown state can be reconciled")
                if bool(args.submission_hash) == bool(args.mark_not_submitted):
                    raise ValueError("Provide exactly one of --submission-hash or --mark-not-submitted")
                if args.slurm_job_id and (not args.submission_hash or str(state.get("execution_mode", "")).lower() != "slurm"):
                    raise ValueError("--slurm-job-id requires a Slurm submission hash")
                if args.submission_hash:
                    if str(state.get("execution_mode", "")).lower() == "slurm":
                        from dptb_pilot.tools.slurm_executor import SlurmExecutor
                        state["slurm_job_id"] = SlurmExecutor.reconcile(state["task_dir"], args.submission_hash, args.slurm_job_id)
                    state["remote_task_id"] = args.submission_hash
                    state["submission_hash"] = args.submission_hash
                    state["status"] = "submitted"
                    state.pop("error", None)
                else:
                    state["status"] = "failed"
                    state["error"] = "User confirmed that no remote job was accepted; create a new task to retry."
                state["reconciled_at"] = utc_now()
                store.save("tasks", args.id, state)
                if state.get("workflow_id"):
                    workflow_id = str(state["workflow_id"])
                    workflow = store.load("workflows", workflow_id)
                    if workflow:
                        workflow["status"] = "running"
                        workflow["reconciled_at"] = utc_now()
                        store.save("workflows", workflow_id, workflow)
                store.append_event({"type": "task_reconciled", "task_id": state.get("task_id"), "workflow_id": state.get("workflow_id"), "status": state["status"]})
                return _result(state)
            state = store.load("tasks", args.id)
            if not state:
                raise KeyError(f"Task not found: {args.id}")
            if args.task_command == "status" and state.get("status") in {"submitted", "running"}:
                await run_once(args.session_id)
                state = store.load("tasks", args.id) or state
            if args.task_command == "wait" and state.get("status") in {"submitted", "running"}:
                deadline = asyncio.get_running_loop().time() + args.timeout if args.timeout else None
                while state.get("status") in {"submitted", "running"}:
                    await run_once(args.session_id)
                    state = store.load("tasks", args.id) or state
                    if state.get("status") not in {"submitted", "running"}:
                        break
                    if deadline and asyncio.get_running_loop().time() >= deadline:
                        break
                    await asyncio.sleep(load_config().get("poll_interval_seconds", 30))
            if args.task_command == "cancel" and state.get("remote_task_id") and state.get("status") in {"submitted", "running"}:
                from .executors.remote import RemoteExecutor

                if state.get("profile_snapshot") is not None:
                    profile_id, profile = state["profile_id"], state["profile_snapshot"]
                else:
                    profile_id, profile = resolve_profile(state.get("profile_id"))
                await RemoteExecutor(registry).cancel(profile_id, profile, state["remote_task_id"], Path(state["task_dir"]))
                state["status"] = "cancelled"
                store.save("tasks", args.id, state)
            elif args.task_command == "cancel" and state.get("status") in {"running", "submitting"}:
                from .executors.local import LocalExecutor
                pid_file = Path(state.get("task_dir") or "") / "worker.pid"
                try:
                    pid_file.resolve().relative_to(store.files.resolve())
                except ValueError as exc:
                    raise RuntimeError("Task directory is outside the active state area") from exc
                if not pid_file.is_file():
                    raise RuntimeError("Local task process is no longer available for cancellation")
                try:
                    LocalExecutor.terminate_pid(int(pid_file.read_text(encoding="utf-8").strip()))
                except (OSError, ValueError) as exc:
                    raise RuntimeError(f"Could not cancel local task: {exc}") from exc
                state["status"] = "cancelled"
                state["cancelled_at"] = utc_now()
                store.save("tasks", args.id, state)
            task_artifacts = [item for item in list_artifacts(store) if item.get("task_id") == state.get("task_id")]
            return _result(state, artifacts=task_artifacts)
        if args.command == "artifact":
            store = _store(args)
            if args.artifact_command == "list":
                return _result(list_artifacts(store))
            if args.artifact_command == "preview":
                return _result(preview_artifact(store, args.id))
            if args.artifact_command == "stage":
                return _result(stage_artifact(store, args.id))
            return _result(download_artifact(store, args.id, args.output_name, args.overwrite))
        if args.command == "rag":
            if args.rag_command == "search":
                result = search_rag(args.query, args.n_results)
                return _result(result, error=result.get("error"))
            if args.rag_command == "doctor":
                result = rag_doctor()
                return _result(result, error=result.get("error"))
            if args.rag_command == "sources":
                return _result(rag_sources())
            return _result(rebuild_rag())
        if args.command == "config":
            if args.config_command == "show":
                return _result(redacted_config())
            if args.profile_command == "list":
                return _result(redacted_config().get("profiles", {}))
            if args.profile_command == "select":
                return _result(select_profile(args.id))
            if args.profile_command == "import-dispatcher":
                from .config import import_dispatcher_profile
                return _result(import_dispatcher_profile(args.id, args.file, args.step, args.key_file))
            values = json.loads(args.input_json)
            if not isinstance(values, dict):
                raise ValueError("Profile input JSON must be an object")
            secret_fields = {"password", "access_key", "app_key", "token", "api_key", "secret"}
            supplied_secrets = sorted(secret_fields.intersection(values))
            if supplied_secrets:
                raise ValueError(f"Do not pass secrets in profile JSON ({', '.join(supplied_secrets)}); use the secure prompt or environment variables")
            secrets = {}
            if str(values.get("type", "")).lower() == "bohrium" and not get_secret(args.id, "password"):
                password = getpass.getpass("Bohrium password (stored in OS credential store): ")
                if password:
                    secrets["password"] = password
            return _result(upsert_profile(args.id, values, secrets))
        if args.command == "runner":
            pid_file, stop_file = _runner_paths(args.session_id)
            if args.runner_command == "poll":
                return _result(await run_once(args.session_id))
            if args.runner_command == "status":
                pid = pid_file.read_text(encoding="utf-8").strip() if pid_file.exists() else None
                alive = False
                try:
                    alive = _pid_alive(int(pid)) if pid else False
                except (TypeError, ValueError):
                    alive = False
                return _result({"running": alive, "pid": pid if alive else None, "pid_file": str(pid_file)})
            if args.runner_command == "start":
                return _result(_ensure_runner(args.session_id))
            if not pid_file.exists():
                return _result({"running": False})
            pid = pid_file.read_text(encoding="utf-8").strip()
            stop_file.write_text("stop", encoding="utf-8")
            return _result({"stop_requested": True, "pid": pid})
        if args.command == "continuation":
            store = _store(args)
            command = args.continuation_command
            if command == "doctor":
                from .codex_bridge import doctor
                result = await asyncio.to_thread(doctor, continuation.thread_id())
                return _result(result, error=result.get("error"))
            if command == "status":
                return _result({"goals": store.list("continuations"), "events": store.list("wakeups")})
            if command == "begin":
                value = continuation.begin(store, args.goal)
            elif command == "attach":
                value = continuation.attach(store, args.kind, args.target_id, "Continue the original scientific goal")
            elif command == "wait":
                value = continuation.wait(store, args.id)
            elif command == "acknowledge":
                value = continuation.acknowledge(store, args.id, args.event_id)
            elif command == "complete":
                value = continuation.finish(store, args.id, args.summary)
            else:
                goal = continuation.current(store, args.id)
                if not goal or goal.get("thread_id") != continuation.thread_id():
                    raise ValueError("Goal belongs to a different Codex thread")
                if goal.get("status") in {"completed", "cancelled"}:
                    raise ValueError("Goal is already closed")
                value = continuation.change(store, "continuations", args.id, status="paused" if command == "pause" else "active", idle_since=None,
                                            reason=args.reason if command == "pause" else None)
            if command in {"begin", "attach", "wait", "resume"}:
                value = {**(value or {}), "runner": _ensure_runner(args.session_id)}
            return _result(value)
        raise ValueError(f"Unhandled command: {args.command}")
    except Exception as exc:
        return _result(error=f"{type(exc).__name__}: {exc}")


def main() -> int:
    return asyncio.run(dispatch(build_parser().parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())

