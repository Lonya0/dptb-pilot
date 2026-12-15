from __future__ import annotations

import io
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from dpdispatcher import Resources, Submission, Task
from dpdispatcher.submission import Job
from dpdispatcher.utils.job_status import JobStatus

from dptb_pilot.tools.slurm_executor import PilotSlurm, SlurmExecutor

sys.path.insert(0, str(Path(__file__).parents[1] / "full_codex_plugin/dptb-pilot-full"))
from runtime.config import import_dispatcher_profile, load_config
from runtime.executors.remote import _execution_config


def machine(context):
    value = PilotSlurm.__new__(PilotSlurm)
    value.context = context
    return value


def test_environment_commands_follow_all_scheduler_directives():
    scheduler = machine(SimpleNamespace(remote_root="/remote/task"))
    resources = Resources.load_from_dict({"group_size": 1, "number_node": 1, "cpu_per_node": 1,
        "gpu_per_node": 1, "queue_name": "gpu", "custom_flags": ["source /env/gpu.sh", "#SBATCH --time=00:03:00"],
        "source_list": ["/env/extra env.sh"]})
    job = Job([Task.load_from_dict({"task_work_path": ".", "command": "python3 script.py"})], resources=resources, machine=scheduler)
    script = scheduler.gen_script(job)
    assert script.index("#SBATCH --time") < script.index("source /env/gpu.sh") < script.index(job.script_file_name + ".run")
    assert "python3 script.py" in scheduler.gen_script_command(job)
    assert "source /env/gpu.sh\nif [ $? -ne 0 ]; then exit 1; fi" in script
    assert "source '/env/extra env.sh'\nif [ $? -ne 0 ]; then exit 1; fi" in script


def test_submit_does_not_retry_after_transport_loss(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    calls = []
    def lost(command, **kwargs):
        calls.append(command)
        raise EOFError("receipt lost")
    context = SimpleNamespace(remote_root="/remote/task", write_file=lambda *a: None,
        ssh=SimpleNamespace(exec_command=lost), ssh_session=SimpleNamespace(timeout=5))
    scheduler = machine(context)
    monkeypatch.setattr(scheduler, "gen_script", lambda job: "script")
    monkeypatch.setattr(scheduler, "gen_script_command", lambda job: "command")
    with pytest.raises(EOFError):
        scheduler.do_submit(SimpleNamespace(script_file_name="test.sub"))
    assert len(calls) == 1


@pytest.mark.parametrize(("queue", "tag", "expected"), [
    ("PENDING", False, JobStatus.waiting), ("RUNNING", False, JobStatus.running),
    ("", True, JobStatus.finished), ("", False, JobStatus.terminated),
    ("MYSTERY", False, JobStatus.unknown),
])
def test_scheduler_status(queue, tag, expected):
    context = SimpleNamespace(block_call=lambda command: (0, None, io.BytesIO(queue.encode()), io.BytesIO()),
                              check_file_exists=lambda filename: tag)
    scheduler = machine(context)
    assert scheduler.check_status(SimpleNamespace(job_id="123", job_hash="hash")) == expected


@pytest.mark.parametrize("state", [JobStatus.finished, JobStatus.terminated, JobStatus.unknown])
@pytest.mark.parametrize("scheduler_log_exists", [True, False])
def test_poll_collects_without_resubmission(tmp_path, monkeypatch, state, scheduler_log_exists):
    monkeypatch.chdir(tmp_path)
    downloaded, closed = [], []
    def download(submission, **kwargs):
        assert submission.backward_common_files == (["slurm-123.out"] if scheduler_log_exists else [])
        downloaded.append(kwargs)
    context = SimpleNamespace(download=download, close=lambda: closed.append(True),
                              check_file_exists=lambda name: scheduler_log_exists)
    submission = SimpleNamespace(update_submission_state=lambda: None,
        belonging_jobs=[SimpleNamespace(job_state=state, job_id="123")],
        backward_common_files=[], machine=SimpleNamespace(context=context))
    executor = SlurmExecutor({}, {})
    monkeypatch.setattr(executor, "_load", lambda job_id: submission)
    monkeypatch.setattr(executor, "_save", lambda value: None)
    (tmp_path / "results.txt").write_text('{"value":42}')
    if state == JobStatus.unknown:
        with pytest.raises(RuntimeError, match="uncertain"):
            executor.query_status("hash")
        assert not downloaded
    else:
        assert executor.query_status("hash") == ("Succeeded" if state == JobStatus.finished else "Failed")
        assert downloaded == [{"check_exists": True, "mark_failure": False}]
    assert closed


def test_worker_recovers_nested_artifacts_and_exceptions(tmp_path, monkeypatch):
    from dptb_pilot.tools.slurm_worker import run
    import jsonpickle
    monkeypatch.chdir(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "data.txt").write_text("verified")
    run(lambda: {"nested": [{"file": outside / "data.txt"}]}, {})
    result = jsonpickle.loads((tmp_path / "results.txt").read_text())
    assert (tmp_path / result["nested"][0]["file"]).read_text() == "verified"
    def fail():
        raise ValueError("scientific error")
    with pytest.raises(ValueError):
        run(fail, {})
    assert "scientific error" in (tmp_path / "err").read_text()


def test_import_preserves_environment_and_active_profile(tmp_path, monkeypatch):
    monkeypatch.setenv("DPTB_PILOT_WORKSPACE", str(tmp_path))
    monkeypatch.delenv("DPTB_PILOT_CONFIG", raising=False)
    key = tmp_path / "key"
    key.write_text("test fixture only")
    source = tmp_path / "flow.json"
    source.write_text(json.dumps({"step_configs": {"cpu": {"executor": {
        "machine_dict": {"batch_type": "Slurm", "context_type": "SSHContext", "remote_root": "/remote",
            "remote_profile": {"hostname": "cluster", "username": "user", "password": "never-import", "timeout": 600}},
        "resources_dict": {"custom_flags": ["source /env.sh"], "cpu_per_node": 64}}}}}))
    profile = import_dispatcher_profile("cpu", str(source), "cpu", str(key))
    assert "password" not in profile
    assert load_config()["active_profile"] == "local"
    config = _execution_config("cpu", profile)
    assert config["resources"]["custom_flags"] == ["source /env.sh"]
    assert config["machine"]["remote_profile"]["timeout"] == 600


def test_cancel_uses_saved_scheduler_id(monkeypatch):
    killed = []
    context = SimpleNamespace(close=lambda: None)
    job = SimpleNamespace(job_id="123")
    submission = SimpleNamespace(belonging_jobs=[job], machine=SimpleNamespace(context=context, kill=killed.append))
    executor = SlurmExecutor({}, {})
    monkeypatch.setattr(executor, "_load", lambda job_id: submission)
    executor.terminate("hash")
    assert killed == [job]


def test_durable_submission_roundtrip_preserves_remote_identity(tmp_path, monkeypatch):
    from dptb_pilot.tools.slurm_executor import Machine
    monkeypatch.chdir(tmp_path)
    config = {"remote_root": "/original", "remote_profile": {"hostname": "original"}}
    context = SimpleNamespace(temp_local_root=str(tmp_path), remote_root=None)
    scheduler = machine(context)
    scheduler.serialize = lambda: config
    def bind(submission):
        context.remote_root = "/original/" + submission.submission_hash
    context.bind_submission = bind
    resources = Resources.load_from_dict({"group_size": 1})
    task = Task.load_from_dict({"task_work_path": "./", "command": "python3 script.py"})
    submission = Submission(work_base=".", machine=scheduler, resources=resources, task_list=[task])
    submission.generate_jobs()
    submission.belonging_jobs[0].register_job_id("123")
    SlurmExecutor._save(submission)
    original_hash, original_root = submission.submission_hash, context.remote_root
    loaded_configs = []
    def restore(saved):
        loaded_configs.append(saved)
        return scheduler
    monkeypatch.setattr(Machine, "load_from_dict", restore)
    context.bind_submission = lambda _: pytest.fail("Recovery must not rebind or rename directories")
    executor = SlurmExecutor({"remote_root": "/changed"}, {})
    restored = executor._load(original_hash)
    assert restored.submission_hash == original_hash
    assert restored.machine.context.remote_root == original_root
    assert restored.belonging_jobs[0].job_id == "123"
    assert restored.belonging_jobs[0].machine is scheduler
    assert len(restored.belonging_tasks) == 1
    assert loaded_configs == [config]
    SlurmExecutor._save(restored)
    assert executor._load(original_hash).submission_hash == original_hash
    with pytest.raises(ValueError, match="receipt"):
        executor._load("wrong")
    assert len(loaded_configs) == 2
    # Simulate a worker dying after sbatch returns but before saving job state.
    restored.belonging_jobs[0].job_id = ""
    SlurmExecutor._save(restored)
    Path("slurm-job-id.txt").write_text("123")
    assert executor._load(original_hash).belonging_jobs[0].job_id == "123"


def test_cancel_reports_scheduler_rejection():
    scheduler = machine(SimpleNamespace(block_call=lambda _: (1, None, None, io.BytesIO(b"permission denied"))))
    with pytest.raises(RuntimeError, match="permission denied"):
        scheduler.kill(SimpleNamespace(job_id="123"))


def test_worker_can_return_output_directory(tmp_path, monkeypatch):
    from dptb_pilot.tools.slurm_worker import run
    monkeypatch.chdir(tmp_path)
    run(lambda: Path("outputs"), {})
    assert json.loads(Path("results.txt").read_text()) == "outputs"


def test_reconcile_missing_scheduler_receipt(tmp_path):
    (tmp_path / "slurm-receipt.json").write_text(json.dumps({
        "submission_hash": "hash", "scheduler_job_ids": [""]}))
    with pytest.raises(ValueError, match="numeric"):
        SlurmExecutor.reconcile(tmp_path, "hash")
    assert SlurmExecutor.reconcile(tmp_path, "hash", "123") == "123"
    assert SlurmExecutor.reconcile(tmp_path, "hash") == "123"
    with pytest.raises(ValueError, match="conflicts"):
        SlurmExecutor.reconcile(tmp_path, "hash", "456")
    with pytest.raises(ValueError, match="receipt"):
        SlurmExecutor.reconcile(tmp_path, "other", "123")


@pytest.mark.parametrize("root", ["relative", "/path with spaces", "/scratch/../other", "/scratch/$(command)"])
def test_remote_root_rejects_unsupported_shell_paths(root):
    with pytest.raises(ValueError, match="absolute POSIX"):
        _execution_config("cpu", {"type": "slurm", "remote_root": root,
            "hostname": "cluster", "username": "user", "key_filename": "key"})
