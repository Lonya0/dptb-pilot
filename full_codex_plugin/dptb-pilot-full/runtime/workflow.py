from __future__ import annotations

import asyncio
import hashlib
import json
import uuid
from pathlib import Path
from typing import Any

from dptb_pilot.core.task_graph import normalize_task_graph

from .artifacts import is_artifact_producer, record_task
from .config import load_config, resolve_profile, workspace_root
from .executors import LocalExecutor, RemoteExecutor
from .executors.remote import RemoteSubmissionUncertain
from .registry import ToolRegistry, resolve_paths
from .state import StateStore, utc_now


def validate_plan(plan: dict[str, Any], registry: ToolRegistry | None = None) -> dict[str, Any]:
    registry = registry or ToolRegistry()
    graph = normalize_task_graph(plan)
    execution = plan.get("execution") if isinstance(plan.get("execution"), dict) else {}
    mode = str(execution.get("mode") or "Local")
    failure_policy = str(execution.get("failure_policy") or "continue_independent")
    if failure_policy not in {"continue_independent", "fail_fast"}:
        raise ValueError("failure_policy must be 'continue_independent' or 'fail_fast'")
    if mode.lower() not in {"local", "remote", "bohrium", "slurm"}:
        raise ValueError("execution.mode must be Local, Remote, Bohrium, or Slurm")
    if mode.lower() != "local":
        profile_id, profile = resolve_profile(execution.get("profile_id"))
        profile_type = str(profile.get("type") or "").lower()
        if profile_type not in {"bohrium", "slurm"}:
            raise ValueError(f"Execution profile {profile_id} is not remote")
        if mode.lower() in {"bohrium", "slurm"} and profile_type != mode.lower():
            raise ValueError(f"Execution mode {mode} does not match profile {profile_id} ({profile_type})")
    for node in graph.values():
        spec = registry.get(node.tool)
        if mode.lower() != "local" and not spec.remote_capable:
            raise ValueError(f"Tool {node.tool} cannot run on a remote profile")
        if node.submit_policy not in {"wait", "submit_only"}:
            raise ValueError(f"Task {node.id} submit_policy must be 'wait' or 'submit_only'")
        registry.validate_args(node.tool, node.args)
    return {
        "title": str(plan.get("title") or "DPTB Pilot workflow"),
        "summary": str(plan.get("summary") or ""),
        "tasks": [
            {
                "id": node.id,
                "tool": node.tool,
                "args": node.args,
                "depends_on": list(node.depends_on),
                "parallel_safe": node.parallel_safe,
                "read_resources": sorted(node.read_resources),
                "write_resources": sorted(node.write_resources),
                "submit_policy": node.submit_policy,
                "retry_policy": node.retry_policy,
            }
            for node in graph.values()
        ],
        "execution": {
            "mode": str(execution.get("mode") or "Local"),
            "profile_id": execution.get("profile_id"),
            "max_parallelism": max(1, min(32, int(execution.get("max_parallelism") or 4))),
            "failure_policy": str(execution.get("failure_policy") or "continue_independent"),
        },
        "risks": list(plan.get("risks") or []),
        "questions": list(plan.get("questions") or []),
        "review": dict(plan.get("review") or {}) if isinstance(plan.get("review"), dict) else None,
        "approval": str(plan.get("approval") or "pending"),
    }


class WorkflowEngine:
    def __init__(self, *, session_id: str = "default", registry: ToolRegistry | None = None, root: Path | None = None) -> None:
        self.registry = registry or ToolRegistry()
        self.store = StateStore(root=root, session_id=session_id)
        self.local = LocalExecutor(self.registry)
        self.remote = RemoteExecutor(self.registry)

    def commit(self, plan: dict[str, Any]) -> dict[str, Any]:
        normalized = validate_plan(plan, self.registry)
        workflow_id = str(plan.get("workflow_id") or uuid.uuid4().hex)
        workflow = {**normalized, "workflow_id": workflow_id, "status": "pending_approval", "approval": "pending", "created_at": utc_now()}
        self.store.save("workflows", workflow_id, workflow)
        return workflow

    def decide(self, workflow_id: str, decision: str, review: dict[str, Any] | None = None) -> dict[str, Any]:
        workflow = self.store.load("workflows", workflow_id)
        if not workflow:
            raise KeyError(f"Workflow not found: {workflow_id}")
        decision = decision.lower().strip()
        if decision not in {"approved", "rejected"}:
            raise ValueError("Workflow decision must be approved or rejected")
        if workflow.get("status") in {"running", "succeeded", "failed"}:
            raise RuntimeError("Workflow decision cannot change after execution has started")
        workflow["approval"] = decision
        workflow["approval_updated_at"] = utc_now()
        if review is not None:
            workflow["review"] = review
        if decision == "approved" and workflow.get("status") == "rejected":
            workflow["status"] = "approved"
        elif decision == "approved":
            workflow["status"] = "approved"
        if decision == "rejected":
            workflow["status"] = "rejected"
        self.store.save("workflows", workflow_id, workflow)
        self.store.append_event({"type": "workflow_decision", "workflow_id": workflow_id, "decision": decision})
        return workflow

    async def run(self, workflow_id: str, *, background: bool = False) -> dict[str, Any]:
        workflow = self.store.load("workflows", workflow_id)
        if not workflow:
            raise KeyError(f"Workflow not found: {workflow_id}")
        if workflow.get("approval") != "approved":
            raise RuntimeError("Workflow must be approved before it can run")
        if workflow.get("status") == "needs_reconciliation":
            raise RuntimeError("Workflow has an uncertain task submission; reconcile it before resuming")
        if workflow.get("status") not in {"approved", "running", "failed"}:
            raise RuntimeError("Workflow must be approved before it can run")
        if any(task.get("task_id") and ("id" not in task or "depends_on" not in task) for task in workflow.get("tasks", [])):
            workflow.update(status="needs_reconciliation", error="Legacy workflow lost its DAG fields; restore the approved plan before resuming. Existing remote jobs must not be resubmitted.")
            self.store.save("workflows", workflow_id, workflow)
            return workflow
        graph = normalize_task_graph(workflow)
        execution = workflow.get("execution") or {}
        mode = str(execution.get("mode") or "Local")
        profile_id, profile = resolve_profile(execution.get("profile_id"))
        if workflow.get("host") == "dsh" and workflow.get("profile_snapshot") is not None:
            # The exact non-secret resource configuration was part of approval.
            if profile != workflow["profile_snapshot"]:
                workflow.update(status="failed", error="Execution profile changed since DSH workflow approval; review and approve a new workflow.", finished_at=utc_now())
                self.store.save("workflows", workflow_id, workflow)
                return workflow
            profile = workflow["profile_snapshot"]
        max_parallelism = max(1, min(32, int(execution.get("max_parallelism") or load_config().get("max_parallelism", 4))))
        failure_policy = str(execution.get("failure_policy") or "continue_independent")
        task_states: dict[str, dict[str, Any]] = {}
        for node in graph.values():
            previous = self.store.load("tasks", f"{workflow_id}-{node.id}") or {}
            previous_status = previous.get("status", "queued")
            if previous_status == "submitting" and not previous.get("remote_task_id"):
                previous_status = "submission_unknown"
            elif previous_status == "running" and not previous.get("remote_task_id"):
                previous_status = "interrupted"
            task_states[node.id] = {**previous, "state_id": f"{workflow_id}-{node.id}", "task_id": node.id, "workflow_id": workflow_id, "tool": node.tool, "args": node.args, "submit_policy": node.submit_policy, "status": previous_status, "attempts": previous.get("attempts", 0), "result": previous.get("result"), "error": previous.get("error"), "remote_task_id": previous.get("remote_task_id"), "idempotency_key": previous.get("idempotency_key") or f"{workflow_id}:{node.id}", "created_at": previous.get("created_at", utc_now())}
            # Persist the DAG, not just execution state: normalization needs these
            # fields on restart to avoid inventing new IDs and resubmitting jobs.
            task_states[node.id].update(id=node.id, depends_on=list(node.depends_on), parallel_safe=node.parallel_safe,
                                        read_resources=sorted(node.read_resources), write_resources=sorted(node.write_resources),
                                        retry_policy=node.retry_policy)
            if previous_status in {"submission_unknown", "interrupted"}:
                self.store.save("tasks", f"{workflow_id}-{node.id}", task_states[node.id])
        workflow["status"] = "running"
        self.store.save("workflows", workflow_id, workflow)
        while True:
            if failure_policy == "fail_fast" and any(item["status"] == "failed" for item in task_states.values()):
                for item in task_states.values():
                    if item["status"] == "queued":
                        item["status"] = "cancelled"
            for node in graph.values():
                state = task_states[node.id]
                if state["status"] == "queued" and any(task_states[dep]["status"] in {"failed", "blocked", "cancelled", "interrupted", "submission_unknown"} for dep in node.depends_on):
                    state["status"] = "blocked"
            if any(item["status"] in {"interrupted", "submission_unknown"} for item in task_states.values()):
                workflow["status"] = "needs_reconciliation"
                break
            if all(item["status"] in {"succeeded", "failed", "blocked", "cancelled", "submitted"} for item in task_states.values()):
                break
            ready = [node for node in graph.values() if task_states[node.id]["status"] == "queued" and all(task_states[dep]["status"] == "succeeded" for dep in node.depends_on)]
            in_flight = [node for node in graph.values() if task_states[node.id]["status"] in {"submitted", "running", "submitting"}]
            batch: list[Any] = []
            for node in ready:
                if len(batch) + len(in_flight) >= max_parallelism:
                    break
                parallel_safe = node.parallel_safe and self.registry.get(node.tool).parallel_safe
                if any(not (other.parallel_safe and self.registry.get(other.tool).parallel_safe) for other in in_flight):
                    continue
                if not parallel_safe and (batch or in_flight):
                    continue
                if not parallel_safe:
                    batch = [node]
                    break
                if all(not (node.write_resources & (other.write_resources | other.read_resources) or other.write_resources & (node.write_resources | node.read_resources)) for other in batch + in_flight):
                    batch.append(node)
            if not batch:
                pending_remote = [item for item in task_states.values() if item["status"] in {"submitted", "running"} and item.get("remote_task_id")]
                if pending_remote:
                    if background:
                        break
                    wait_tasks = [item for item in pending_remote if item.get("submit_policy") != "submit_only"]
                    if not wait_tasks:
                        break
                    await self._wait_remote(profile_id, profile, wait_tasks)
                    if failure_policy == "fail_fast" and any(item["status"] == "failed" for item in task_states.values()):
                        for item in task_states.values():
                            if item["status"] == "queued":
                                item["status"] = "cancelled"
                        break
                    continue
                for item in task_states.values():
                    if item["status"] == "queued":
                        item["status"] = "blocked"
                break
            await asyncio.gather(*(self._run_task(workflow_id, node, task_states[node.id], mode, profile_id, profile) for node in batch))
            if failure_policy == "fail_fast" and any(item["status"] == "failed" for item in task_states.values()):
                for item in task_states.values():
                    if item["status"] == "queued":
                        item["status"] = "cancelled"
                break
        statuses = {item["status"] for item in task_states.values()}
        waiting_submissions = any(item["status"] in {"submitted", "running"} for item in task_states.values())
        if workflow.get("status") == "needs_reconciliation":
            workflow["finished_at"] = None
        elif waiting_submissions or "running" in statuses or "queued" in statuses:
            workflow["status"] = "running"
        elif all(status in {"succeeded", "submitted"} for status in statuses):
            workflow["status"] = "succeeded"
        else:
            workflow["status"] = "failed"
        workflow["finished_at"] = None if workflow["status"] == "running" else utc_now()
        workflow["tasks"] = list(task_states.values())
        for state in task_states.values():
            self.store.save("tasks", state["state_id"], state)
        self.store.save("workflows", workflow_id, workflow)
        return workflow

    @staticmethod
    def _retry_limit(policy: str) -> int:
        text = str(policy or "none").strip().lower()
        if text in {"", "none", "never", "0"}:
            return 0
        if text in {"retry", "once", "1"}:
            return 1
        for token in (text.removeprefix("retry:"), text.removeprefix("retries:"), text):
            try:
                return max(0, min(10, int(token)))
            except ValueError:
                continue
        return 1

    async def _run_task(self, workflow_id: str, node: Any, state: dict[str, Any], mode: str, profile_id: str, profile: dict[str, Any]) -> None:
        retries = self._retry_limit(node.retry_policy)
        for attempt in range(retries + 1):
            await self._run_task_once(workflow_id, node, state, mode, profile_id, profile)
            if state.get("status") not in {"failed"} or attempt >= retries:
                return
            await asyncio.sleep(min(30, 2 ** attempt))
            state["error"] = None

    async def _run_task_once(self, workflow_id: str, node: Any, state: dict[str, Any], mode: str, profile_id: str, profile: dict[str, Any]) -> None:
        state["status"] = "running" if mode.lower() == "local" else "submitting"
        state["attempts"] = int(state.get("attempts") or 0) + 1
        stable = json.dumps({"workflow": workflow_id, "task": node.id, "tool": node.tool, "args": node.args, "profile": profile_id}, sort_keys=True, ensure_ascii=False, default=str)
        state["idempotency_key"] = hashlib.sha256(stable.encode("utf-8")).hexdigest()
        state["submission_hash"] = hashlib.sha256((state["idempotency_key"] + ":" + profile_id).encode("utf-8")).hexdigest()
        state["submission_started_at"] = utc_now()
        state["profile_id"] = profile_id
        state["profile_snapshot"] = profile
        state["task_dir"] = str(self.store.files / "runs" / workflow_id / node.id)
        self.store.save("tasks", f"{workflow_id}-{node.id}", state)
        self.store.append_event({"type": "task_started", "workflow_id": workflow_id, "task_id": node.id, "tool": node.tool})
        try:
            args = resolve_paths(self.registry.get(node.tool).function, node.args, workspace_root())
            task_dir = self.store.files / "runs" / workflow_id / node.id
            if mode.lower() == "local":
                response = await self.local.invoke(node.tool, args, task_dir=task_dir)
                state["result"] = response.get("result")
                state["status"] = "succeeded" if response.get("status") == "succeeded" else "failed"
                state["error"] = response.get("error")
                state["stdout"] = response.get("stdout")
                state["stderr"] = response.get("stderr")
                state["duration_seconds"] = response.get("duration_seconds")
            else:
                response = await self.remote.submit(profile_id, profile, node.tool, args, task_dir)
                state["result"] = response.get("remote")
                state["remote_task_id"] = response.get("remote_task_id")
                state["submission_hash"] = response.get("submission_hash") or state["submission_hash"]
                state["bohrium_job_id"] = response.get("bohrium_job_id")
                state["slurm_job_id"] = response.get("slurm_job_id")
                state["profile_id"] = profile_id
                state["task_dir"] = str(task_dir)
                state["status"] = "submitted"
                state["submitted_at"] = utc_now()
                state["remote_submission"] = response
                self.store.save("tasks", f"{workflow_id}-{node.id}", state)
            if state["status"] == "succeeded" and is_artifact_producer(node.tool, self.registry.get(node.tool).category):
                record_task(self.store, node.id, workflow_id, node.tool, state.get("result"), execution_mode=mode, base_dir=task_dir, provenance={"task_id": node.id, "workflow_id": workflow_id, "profile_id": profile_id})
        except Exception as exc:
            state["status"] = "submission_unknown" if isinstance(exc, RemoteSubmissionUncertain) else "failed"
            state["error"] = f"{type(exc).__name__}: {exc}"
        state["finished_at"] = utc_now()
        self.store.save("tasks", f"{workflow_id}-{node.id}", state)
        self.store.append_event({"type": "task_finished", "workflow_id": workflow_id, "task_id": node.id, "status": state["status"], "error": state.get("error")})

    async def _wait_remote(self, profile_id: str, profile: dict[str, Any], tasks: list[dict[str, Any]]) -> None:
        interval = int(load_config().get("poll_interval_seconds", 30))
        async def poll(state: dict[str, Any]) -> None:
            task_dir = Path(state.get("task_dir") or self.store.files / "runs" / str(state.get("workflow_id")) / str(state.get("task_id")))
            try:
                status = (await self.remote.status(profile_id, profile, str(state["remote_task_id"]), task_dir)).lower()
                if status in {"succeeded", "finished", "completed"}:
                    state["result"] = await self.remote.result(profile_id, profile, str(state["remote_task_id"]), task_dir)
                    state["status"] = "succeeded"
                    if is_artifact_producer(str(state["tool"]), self.registry.get(str(state["tool"])).category):
                        record_task(self.store, str(state["task_id"]), str(state["workflow_id"]), str(state["tool"]), state["result"], execution_mode=str(profile.get("type") or "remote").title(), base_dir=task_dir, provenance={"remote_task_id": state.get("remote_task_id"), "submission_hash": state.get("submission_hash"), "profile_id": profile_id})
                elif status in {"failed", "terminated", "cancelled", "unknown"}:
                    state["status"] = "failed"
                    state["error"] = f"Remote task status: {status}"
                else:
                    state["status"] = "running"
                state["last_polled_at"] = utc_now()
            except Exception as exc:
                state["last_poll_error"] = f"{type(exc).__name__}: {exc}"
            self.store.save("tasks", str(state["state_id"]), state)
        while any(state.get("status") in {"submitted", "running"} for state in tasks):
            await asyncio.gather(*(poll(state) for state in tasks if state.get("status") in {"submitted", "running"}))
            if any(state.get("status") in {"submitted", "running"} for state in tasks):
                await asyncio.sleep(interval)

    async def list(self) -> list[dict[str, Any]]:
        return self.store.list("workflows")

