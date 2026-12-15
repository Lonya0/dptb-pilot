from __future__ import annotations

import asyncio
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

REPO = Path(__file__).parents[1]
PLUGIN = REPO / "full_codex_plugin" / "dptb-pilot-full"
sys.path.insert(0, str(PLUGIN))
from runtime import dsh, cli, continuation
from runtime.config import save_config
from runtime.executors.remote import RemoteExecutor, RemoteSubmissionUncertain
from runtime.registry import ToolRegistry, ToolSpec
from runtime.state import StateStore


@pytest.fixture
def context(tmp_path, monkeypatch):
    monkeypatch.setenv("DPTB_PILOT_WORKSPACE", str(tmp_path))
    monkeypatch.delenv("DPTB_PILOT_CONFIG", raising=False)
    monkeypatch.delenv("CODEX_THREAD_ID", raising=False)
    monkeypatch.delenv("CODEX_SESSION_ID", raising=False)
    monkeypatch.setattr(cli, "_ensure_runner", lambda _: {"running": True, "pid": 123})
    store = StateStore(session_id=dsh.session_key("profile-A", "chat-A"))
    dsh.owner(store, "profile-A", "chat-A")
    def call(operation, params=None, approved=False, request_id="request-1"):
        return asyncio.run(dsh.dispatch({"version": 1, "host_id": "profile-A", "session_id": "chat-A",
            "operation": operation, "params": params or {}, "approved": approved, "request_id": request_id}))
    return store, call


def fake_registry(monkeypatch):
    def calculate(value: int):
        return value
    spec = ToolSpec("calculate", calculate, requires_confirmation=True, remote_capable=True)
    monkeypatch.setattr(ToolRegistry, "get", lambda _, name: spec if name == "calculate" else (_ for _ in ()).throw(KeyError(name)))
    return spec


def test_slurm_profile_management_requires_approval_and_preserves_source(context, tmp_path):
    store, call = context
    params = {"id": "cpu", "profile": {"type": "slurm", "hostname": "cluster",
        "resources": {"custom_flags": ["source /env/cpu.sh", "#SBATCH --time=00:03:00"]}}}
    with pytest.raises(ValueError, match="approval"):
        call("profile.upsert", params)
    profile = call("profile.upsert", params, True)
    assert profile["resources"]["custom_flags"][0] == "source /env/cpu.sh"
    with pytest.raises(ValueError, match="credential"):
        call("profile.upsert", {"id": "bad", "profile": {"type": "slurm", "password": "secret"}}, True)
    key = tmp_path / "key"
    key.write_text("fixture")
    source = tmp_path / "flow.json"
    source.write_text(json.dumps({"step_configs": {"gpu": {"executor": {
        "machine_dict": {"batch_type": "Slurm", "context_type": "SSHContext", "remote_root": "/remote",
            "remote_profile": {"hostname": "cluster", "username": "gpu-user"}},
        "resources_dict": {"gpu_per_node": 1, "custom_flags": ["source /env/gpu.sh"]}}}}}))
    params = {"id": "gpu", "file": str(source), "step": "gpu", "key_file": str(key)}
    with pytest.raises(ValueError, match="approval"):
        call("profile.import_dispatcher", params)
    assert call("profile.import_dispatcher", params, True)["resources"]["gpu_per_node"] == 1


def test_runner_uses_saved_slurm_profile_after_machine_list_edit(context, monkeypatch):
    store, call = context
    fake_registry(monkeypatch)
    save_config({"profiles": {"remote": {"type": "slurm", "hostname": "new"}}})
    original = {"type": "slurm", "hostname": "original"}
    store.save("tasks", "saved", {"state_id": "saved", "task_id": "saved", "tool": "calculate",
        "status": "submitted", "remote_task_id": "hash", "profile_id": "remote", "profile_snapshot": original})
    async def status(_self, profile_id, profile, *_):
        assert profile == original
        return "Running"
    monkeypatch.setattr(RemoteExecutor, "status", status)
    from runtime.runner import run_once
    asyncio.run(run_once(store.session_id))
    assert store.load("tasks", "saved")["status"] == "running"


@pytest.mark.parametrize("profile", [
    {"type": "bohrium", "username": "researcher", "project_id": "1"},
    {"type": "slurm", "hostname": "cluster", "username": "researcher", "remote_root": "/scratch", "key_filename": "key"},
])
def test_remote_enqueue_submit_collect_and_durable_wakeup(context, monkeypatch, profile):
    store, call = context
    fake_registry(monkeypatch)
    save_config({"profiles": {"remote": profile}})
    goal = call("continuation.begin", {"goal": "Compute and verify the result"})
    submissions = []
    async def submit(_self, profile_id, config, tool, args, directory):
        submissions.append((profile_id, config, tool, args))
        return {"remote_task_id": "hash-1", "submission_hash": "hash-1"}
    async def status(*_): return "completed"
    async def result(*_): return {"verified_value": 42}
    monkeypatch.setattr(RemoteExecutor, "submit", submit)
    monkeypatch.setattr(RemoteExecutor, "status", status)
    monkeypatch.setattr(RemoteExecutor, "result", result)
    params = {"name": "calculate", "arguments": {"value": 3}, "profile": "remote"}
    with pytest.raises(ValueError, match="approval"):
        call("task.submit", params)
    queued = call("task.submit", params, approved=True)
    assert queued["status"] == "queued"
    assert submissions == []  # Host cannot submit over the network.
    assert call("task.submit", params, approved=True)["state_id"] == queued["state_id"]
    from runtime.runner import run_once
    asyncio.run(run_once(store.session_id))
    assert len(submissions) == 1
    assert store.load("tasks", queued["state_id"])["status"] == "succeeded"
    events = call("outbox.list")
    assert len(events) == 1
    event = events[0]
    assert event["thread_id"] == "chat-A"
    assert Path(event["summary_path"]).exists()
    assert call("outbox.claim", {"id": event["id"], "claim": "host-one"})["claimed"]
    assert not call("outbox.claim", {"id": event["id"], "claim": "host-two"})["claimed"]
    call("outbox.record", {"id": event["id"], "claim": "host-one", "status": "queued"})
    asyncio.run(run_once(store.session_id))
    assert len(submissions) == 1
    assert len(call("outbox.list")) == 1
    call("continuation.acknowledge", {"id": goal["id"], "event_id": event["id"]})
    # Idempotent ack must not erase a later batch.
    call("task.submit", params, approved=True, request_id="request-2")
    call("continuation.acknowledge", {"id": goal["id"], "event_id": event["id"]})
    assert len(dsh.current(store)["targets"]) == 1


def test_uncertain_submit_never_retried(context, monkeypatch):
    store, call = context
    fake_registry(monkeypatch)
    save_config({"profiles": {"remote": {"type": "slurm"}}})
    call("continuation.begin", {"goal": "Test uncertain receipt"})
    count = 0
    async def uncertain(*_):
        nonlocal count
        count += 1
        raise RemoteSubmissionUncertain("connection lost after send")
    monkeypatch.setattr(RemoteExecutor, "submit", uncertain)
    task = call("task.submit", {"name": "calculate", "arguments": {"value": 3}, "profile": "remote"}, True)
    asyncio.run(dsh.submit_queued(store))
    asyncio.run(dsh.submit_queued(store))
    assert count == 1
    assert call("task.status", {"id": task["state_id"]})["status"] == "submission_unknown"
    with pytest.raises(ValueError, match="confirmation"):
        call("task.reconcile", {"id": task["state_id"], "mark_not_submitted": True})


def test_cancel_before_runner_cannot_submit(context, monkeypatch):
    store, call = context
    fake_registry(monkeypatch)
    save_config({"profiles": {"remote": {"type": "bohrium"}}})
    call("continuation.begin", {"goal": "Cancelled"})
    params = {"name": "calculate", "arguments": {"value": 3}, "profile": "remote"}
    task = call("task.submit", params, True)
    call("task.cancel", {"id": task["state_id"]}, True)
    async def fail(*_): raise AssertionError("Must not submit cancelled job")
    monkeypatch.setattr(RemoteExecutor, "submit", fail)
    asyncio.run(dsh.submit_queued(store))
    assert store.load("tasks", task["state_id"])["status"] == "cancelled"


def test_profile_change_requires_new_approval(context, monkeypatch):
    store, call = context
    fake_registry(monkeypatch)
    save_config({"profiles": {"remote": {"type": "bohrium", "project_id": "1"}}})
    call("continuation.begin", {"goal": "Correct project"})
    task = call("task.submit", {"name": "calculate", "arguments": {"value": 3}, "profile": "remote"}, True)
    save_config({"profiles": {"remote": {"type": "bohrium", "project_id": "2"}}})
    asyncio.run(dsh.submit_queued(store))
    assert "profile changed" in store.load("tasks", task["state_id"])["error"]


def test_workflow_exact_approval_then_runner_queue(context, monkeypatch):
    store, call = context
    fake_registry(monkeypatch)
    plan = {"tasks": [{"id": "T1", "tool": "calculate", "args": {"value": 1}}], "execution": {"mode": "Local"}}
    workflow = call("workflow.commit", {"plan": plan})
    identifier = workflow["workflow_id"]
    with pytest.raises(ValueError, match="approved"):
        call("workflow.run", {"id": identifier})
    with pytest.raises(ValueError, match="exact"):
        call("workflow.approve", {"id": identifier, "plan_digest": "wrong"}, True)
    call("workflow.approve", {"id": identifier, "plan_digest": workflow["plan_digest"]}, True)
    call("continuation.begin", {"goal": "Workflow result"})
    assert call("workflow.run", {"id": identifier})["status"] == "running"
    assert store.list("tasks") == []  # actual work starts in the runner


def test_owner_isolation_and_protocol_rejection(context):
    store, call = context
    assert dsh.session_key("profile-A", "chat-A") != dsh.session_key("profile-B", "chat-A")
    with pytest.raises(ValueError, match="ownership"):
        dsh.owner(store, "profile-B", "chat-A")
    with pytest.raises(ValueError, match="protocol"):
        asyncio.run(dsh.dispatch({"version": 900}))
    with pytest.raises(ValueError, match="Unsupported operation"):
        call("exec.shell", {"command": "anything"})


def test_codex_transport_does_not_consume_dsh_goals(context, monkeypatch):
    store, call = context
    goal = call("continuation.begin", {"goal": "DSH-only"})
    store.save("tasks", "done", {"status": "succeeded"})
    dsh.attach(store, "tasks", "done")
    def fail(*_): raise AssertionError("Codex must not be launched")
    monkeypatch.setattr(continuation, "launch", fail)
    assert continuation.tick(store) == []
    assert len(dsh.tick(store)) == 1
    call("continuation.pause", {"id": goal["id"], "reason": "user pause"})
    assert call("outbox.list") == []


def test_stdio_is_json_and_preserves_local_tool_output(tmp_path):
    (tmp_path / "input.txt").write_text("real content")
    request = {"version": 1, "workspace": str(tmp_path), "host_id": "test", "session_id": "local",
               "operation": "tool.call", "params": {"name": "list_workspace_files", "arguments": {"work_path": str(tmp_path)}}}
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(PLUGIN), str(REPO)]), "PYTHONUTF8": "1"}
    result = subprocess.run([sys.executable, "-m", "runtime.dsh"], input=json.dumps(request), cwd=tmp_path,
                            text=True, capture_output=True, env=env, timeout=60)
    response = json.loads(result.stdout)
    assert response["ok"], response
    assert "input.txt" in json.dumps(response["data"])
    request["params"]["arguments"]["made_up"] = 1
    result = subprocess.run([sys.executable, "-m", "runtime.dsh"], input=json.dumps(request), cwd=tmp_path,
                            text=True, capture_output=True, env=env, timeout=60)
    assert not json.loads(result.stdout)["ok"]


def test_default_profile_install_uses_manager_not_profile_rewrite(monkeypatch, tmp_path):
    source = REPO / "full_dsh_plugin/dptb-pilot-full/scripts/setup.py"
    spec = importlib.util.spec_from_file_location("dsh_setup_test", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    calls = []
    def run(command, **_):
        calls.append(command)
        return "dsh-dptb-pilot-full"
    monkeypatch.setattr(module, "run", run)
    assert module.default_profile(tmp_path) == "web"
    (tmp_path / "profiles/desktop").mkdir(parents=True)
    (tmp_path / "profiles/desktop/package.json").write_text('{}')
    assert module.default_profile(tmp_path) == "desktop"
    result = module.install_bundle("dsh", source.parent.parent, "desktop")
    assert result["installed"]
    assert calls[0][1:5] == ["plugin", "--profile", "desktop", "add"]
    assert module.node_compatible("v24.22.3")
    assert not module.node_compatible("v22.16.0")
