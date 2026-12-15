"""Durable, single-submit Slurm execution using DPDispatcher staging and scripts."""
from __future__ import annotations

import json
import os
import re
import shlex
import uuid
from pathlib import Path, PurePosixPath

import jsonpickle
import paramiko
from dpdispatcher import Machine, Resources, Submission, Task
from dpdispatcher.submission import Job
from dpdispatcher.contexts.ssh_context import SSHContext, SSHSession
from dpdispatcher.machines.slurm import Slurm
from dpdispatcher.utils.job_status import JobStatus
from dp.agent.server.executor.dispatcher_executor import get_func_def_script

from .executor import _PortableDispatcherOS


class PilotSSHSession(SSHSession):
    def _setup_ssh(self):
        # Verify the same known_hosts used by the user's OpenSSH client.
        self.ssh = paramiko.SSHClient()
        self.ssh.load_system_host_keys()
        self.ssh.set_missing_host_key_policy(paramiko.RejectPolicy())
        self.ssh.connect(self.hostname, port=self.port, username=self.username,
                         key_filename=self.key_filename, timeout=self.timeout,
                         banner_timeout=self.timeout, auth_timeout=self.timeout,
                         allow_agent=False, look_for_keys=False)
        self.ssh.get_transport().set_keepalive(60)
        self._sftp = None


class PilotSSHContext(SSHContext):
    def __init__(self, local_root, remote_root, remote_profile, clean_asynchronously=False, **kwargs):
        self.init_local_root = local_root
        self.init_remote_root = remote_root
        self.temp_local_root = os.path.abspath(local_root)
        self.temp_remote_root = remote_root
        self.remote_profile = remote_profile
        self.remote_root = None
        self.clean_asynchronously = clean_asynchronously
        self.ssh_session = PilotSSHSession(**remote_profile)
        # Existing roots are never cleared; each submission gets its own hash directory.
        _, stdout, stderr = self.ssh_session.exec_command("mkdir -p -- " + shlex.quote(remote_root))
        if stdout.channel.recv_exit_status():
            raise RuntimeError(stderr.read().decode("utf-8"))


class PilotSlurm(Slurm):
    def kill(self, job):
        if not re.fullmatch(r"[0-9]+", job.job_id or ""):
            raise ValueError("Invalid Slurm scheduler ID")
        code, _, _, stderr = self.context.block_call("scancel --quiet " + job.job_id)
        if code:
            raise RuntimeError(f"scancel exited {code}: {stderr.read().decode('utf-8')}")

    def gen_script_custom_flags_lines(self, job):
        return "\n".join(line for flag in job.resources.custom_flags
                         for line in flag.splitlines() if line.lstrip().startswith("#SBATCH"))

    def gen_script_env(self, job):
        commands = [line for flag in job.resources.custom_flags for line in flag.splitlines()
                    if not line.lstrip().startswith("#SBATCH")]
        # Environment scripts may legitimately probe optional commands; check their
        # final status without enabling nounset/errexit inside activation scripts.
        prelude = "\n".join(command + "\nif [ $? -ne 0 ]; then exit 1; fi" for command in commands)
        environment = super().gen_script_env(job)
        for source in job.resources.source_list:
            environment = environment.replace(f"source {source}\n", f"source {shlex.quote(source)}\nif [ $? -ne 0 ]; then exit 1; fi\n")
        return prelude + "\n" + environment

    def do_submit(self, job):
        context = self.context
        context.write_file(job.script_file_name, self.gen_script(job))
        context.write_file(job.script_file_name + ".run", self.gen_script_command(job))
        command = "cd {} && sbatch --parsable {}".format(
            shlex.quote(context.remote_root), shlex.quote(job.script_file_name))
        # Do not use DPDispatcher's retry decorator for a non-idempotent sbatch.
        stdin, stdout, stderr = context.ssh.exec_command(command, timeout=context.ssh_session.timeout)
        raw = stdout.read().decode("utf-8").strip()
        error = stderr.read().decode("utf-8").strip()
        code = stdout.channel.recv_exit_status()
        if code:
            raise RuntimeError(f"sbatch exited {code}: {error}")
        job_id = raw.split(";")[0]
        if not re.fullmatch(r"[0-9]+", job_id):
            raise RuntimeError("sbatch returned no unambiguous numeric job ID; reconcile before retrying")
        # Save the receipt locally before any further network request.
        Path("slurm-job-id.txt").write_text(job_id, encoding="utf-8")
        return job_id

    def check_status(self, job):
        if not re.fullmatch(r"[0-9]+", job.job_id or ""):
            return JobStatus.unknown
        code, _, stdout, stderr = self.context.block_call(
            "squeue --noheader --format=%T --jobs=" + job.job_id)
        content = stdout.read().decode("utf-8").strip()
        error = stderr.read().decode("utf-8")
        if code and "Invalid job id" not in error:
            raise RuntimeError(f"squeue exited {code}: {error}")
        if content in {"PENDING", "CONFIGURING", "SUSPENDED", "REQUEUED", "RESV_DEL_HOLD"}:
            return JobStatus.waiting
        if content in {"RUNNING", "COMPLETING", "STAGE_OUT", "SIGNALING"}:
            return JobStatus.running
        if not content or content in {"COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "NODE_FAIL", "OUT_OF_MEMORY", "PREEMPTED", "BOOT_FAIL", "DEADLINE"}:
            return JobStatus.finished if self.check_finish_tag(job) else JobStatus.terminated
        return JobStatus.unknown


class SlurmExecutor:
    def __init__(self, machine, resources, python_executable="python3"):
        self.machine_config = {**machine, "local_root": ".", "batch_type": "PilotSlurm", "context_type": "PilotSSHContext"}
        self.resources = {"group_size": 1, **resources}
        self.python_executable = python_executable

    def _machine(self):
        return Machine.load_from_dict(self.machine_config)

    @staticmethod
    def reconcile(directory, submission_hash, scheduler_id=None):
        directory = Path(directory)
        receipt = json.loads((directory / "slurm-receipt.json").read_text(encoding="utf-8"))
        if receipt["submission_hash"] != submission_hash:
            raise ValueError("Submission does not match the durable Slurm receipt")
        saved_ids = [value for value in receipt["scheduler_job_ids"] if value]
        id_file = directory / "slurm-job-id.txt"
        if id_file.exists():
            saved_ids.append(id_file.read_text(encoding="utf-8").strip())
        selected = scheduler_id or (saved_ids[0] if saved_ids else None)
        if not re.fullmatch(r"[0-9]+", selected or ""):
            raise ValueError("Reconciliation requires the verified numeric --slurm-job-id")
        if any(value != selected for value in saved_ids):
            raise ValueError("Scheduler ID conflicts with the saved Slurm receipt")
        temporary = id_file.with_suffix(".tmp")
        temporary.write_text(selected, encoding="utf-8")
        os.replace(temporary, id_file)
        return selected

    @staticmethod
    def _save(submission):
        receipt_path = Path("slurm-receipt.json")
        receipt = {
            "submission_hash": submission.submission_hash,
            "remote_directory": submission.machine.context.remote_root,
            "scheduler_job_ids": [job.job_id for job in submission.belonging_jobs],
        }
        if receipt_path.exists():
            original = json.loads(receipt_path.read_text(encoding="utf-8"))
            for key in ("submission_hash", "remote_directory"):
                if original[key] != receipt[key]:
                    raise ValueError("Cannot change durable Slurm submission identity")
        path = Path("slurm-submission.json")
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(submission.serialize(), indent=2), encoding="utf-8")
        os.replace(temporary, path)
        temporary = receipt_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
        os.replace(temporary, receipt_path)

    def submit(self, function, arguments):
        definition, packages = get_func_def_script(function)
        script = "import jsonpickle\nfrom dptb_pilot.tools.slurm_worker import run\n"
        script += definition + "\nrun(" + function.__name__ + ", jsonpickle.loads(" + repr(jsonpickle.dumps(arguments)) + "))\n"
        Path("script.py").write_text(script, encoding="utf-8", newline="\n")
        import dptb_pilot
        packages.extend([*dptb_pilot.__path__, *jsonpickle.__path__])
        forward = ["script.py"]
        for package in dict.fromkeys(packages):
            name = Path(package).name
            if name not in forward:
                _PortableDispatcherOS().symlink(package, name)
                forward.append(name)

        def inputs(value):
            if isinstance(value, Path):
                relative = value.resolve(strict=True).relative_to(Path.cwd().resolve())
                forward.append(relative.parts[0])
            elif isinstance(value, dict):
                for item in value.values():
                    inputs(item)
            elif isinstance(value, (list, tuple)):
                for item in value:
                    inputs(item)
        inputs(arguments)
        resources = Resources.load_from_dict({**self.resources, "envs": {
            **self.resources.get("envs", {}), "DP_AGENT_RUNNING_MODE": "1", "DPTB_SUBMISSION_ID": uuid.uuid4().hex}})
        task = Task.load_from_dict({"task_work_path": "./", "command": shlex.quote(self.python_executable) + " script.py",
                                   "forward_files": list(dict.fromkeys(forward)),
                                   "backward_files": ["results.txt", "err", "log", "outputs"], "outlog": "log", "errlog": "log"})
        machine = self._machine()
        try:
            submission = Submission(work_base=".", machine=machine, resources=resources, task_list=[task])
            submission.generate_jobs()
            self._save(submission)
            submission.upload_jobs()
            for job in submission.belonging_jobs:
                job.submit_job()
                self._save(submission)
            submission.submission_to_json()
            return {"job_id": submission.submission_hash,
                    "extra_info": {"slurm_job_id": submission.belonging_jobs[0].job_id,
                                   "remote_directory": machine.context.remote_root}}
        finally:
            machine.context.close()

    def _load(self, job_id):
        data = json.loads(Path("slurm-submission.json").read_text(encoding="utf-8"))
        identity = json.loads(Path("slurm-receipt.json").read_text(encoding="utf-8"))
        expected_root = str(PurePosixPath(data["machine"]["remote_root"]) / str(job_id))
        if identity["submission_hash"] != job_id or identity["remote_directory"] != expected_root:
            raise ValueError("Submission does not match the durable Slurm receipt")
        # Upstream deserialize hashes before attaching the machine, producing a
        # different directory. Restore without bind_submission (which can move
        # remote directories), using the original endpoint and receipt.
        submission = Submission(work_base=data["work_base"],
            resources=Resources.deserialize(data["resources"]),
            forward_common_files=data["forward_common_files"],
            backward_common_files=data["backward_common_files"])
        submission.belonging_jobs = [Job.deserialize(item) for item in data["belonging_jobs"]]
        submission.belonging_tasks = [task for job in submission.belonging_jobs for task in job.job_task_list]
        submission.submission_hash = job_id
        # A child may die between receiving sbatch's receipt and saving the full record.
        receipt = Path("slurm-job-id.txt")
        if len(submission.belonging_jobs) == 1 and not submission.belonging_jobs[0].job_id and receipt.exists():
            submission.belonging_jobs[0].register_job_id(receipt.read_text(encoding="utf-8").strip())
        machine = Machine.load_from_dict(data["machine"])
        submission.machine = machine
        submission.local_root = machine.context.temp_local_root
        machine.context.submission = submission
        machine.context.local_root = Path.cwd().as_posix()
        machine.context.remote_root = identity["remote_directory"]
        for job in submission.belonging_jobs:
            job.machine = machine
        return submission

    def query_status(self, job_id):
        submission = self._load(job_id)
        try:
            submission.update_submission_state()
            self._save(submission)
            states = [job.job_state for job in submission.belonging_jobs]
            if any(state in {JobStatus.waiting, JobStatus.running, JobStatus.completing} for state in states):
                return "Running"
            if any(state in {JobStatus.unknown, JobStatus.unsubmitted} for state in states):
                raise RuntimeError("Slurm state is uncertain; polling will retry without resubmission")
            for job in submission.belonging_jobs:
                if job.job_id:
                    submission.backward_common_files.append(f"slurm-{job.job_id}.out")
            # A cancelled job may never start and produce no scheduler output.
            # DPDispatcher only applies check_exists to task files, not common files.
            submission.backward_common_files = [
                name for name in dict.fromkeys(submission.backward_common_files)
                if submission.machine.context.check_file_exists(name)
            ]
            submission.machine.context.download(submission, check_exists=True, mark_failure=False)
            return "Succeeded" if all(state == JobStatus.finished for state in states) and Path("results.txt").is_file() else "Failed"
        finally:
            submission.machine.context.close()

    def get_results(self, job_id):
        if Path("err").exists():
            raise RuntimeError(Path("err").read_text(encoding="utf-8"))
        if not Path("results.txt").is_file():
            raise RuntimeError("Slurm job has no recovered results.txt; inspect log and scheduler output")
        return jsonpickle.loads(Path("results.txt").read_text(encoding="utf-8"))

    def terminate(self, job_id):
        submission = self._load(job_id)
        try:
            for job in submission.belonging_jobs:
                if not re.fullmatch(r"[0-9]+", job.job_id or ""):
                    raise RuntimeError("Missing scheduler ID; reconcile before cancellation")
                submission.machine.kill(job)
        finally:
            submission.machine.context.close()
