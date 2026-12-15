# SSH / Slurm execution for Codex Full and DSH Full

Both plugins use the same Python Slurm adapter and workspace machine list in
`.dptb-pilot/config.local.json`. Existing Bohrium profiles remain available.
No dflow service or remote HTTP agent is required. The local runner communicates
with the login host through SSH, submits with `sbatch --parsable`, polls `squeue`,
and downloads results over SSH/SFTP. Closing the chat does not cancel jobs.

## Requirements

- Local Python 3.11+ with the repository's dependencies, including DPDispatcher,
  Paramiko and jsonpickle. Use the configured Python environment for both plugins.
- A local SSH private key authorized on the cluster. Keep its contents out of
  profiles and tool arguments; `key_filename` is only a local file path.
- A verified host key in the user's OpenSSH `known_hosts`. Unknown or changed
  host keys are rejected. Verify the fingerprint with the administrator before
  adding a new host through OpenSSH.
- Bash, Slurm, tar, and a Python environment with the selected scientific tool's
  dependencies on compute nodes. CPU smoke only needs Python 3.10+; the GPU smoke
  additionally requires PyTorch with CUDA. Production tools may require Python
  3.11+ and their full scientific dependencies.
- An absolute POSIX `remote_root` using letters, digits, underscores, hyphens,
  dots and slashes. Spaces, parent traversal and shell metacharacters are rejected
  because DPDispatcher's generated commands do not consistently quote this path.

## Import existing negf-flow machines

The importer reads one explicit `step_configs.<step>.executor` containing
`machine_dict` and `resources_dict`. It preserves resource and environment
settings, overrides the source's key path with the local key path, and does not
import SSH passwords or change the active profile.

```powershell
$Pilot = '.\full_codex_plugin\dptb-pilot-full\scripts\dptb.ps1'
$Flow = 'C:\Users\lonya\PycharmProjects\negf-flow\example\api\flow-remote-negf.json'
$Key = 'C:\Users\lonya\.ssh\id_ed25519'
& $Pilot config profile import-dispatcher paracloud-cpu --file $Flow --step run_negf_config --key-file $Key
& $Pilot config profile import-dispatcher paracloud-gpu --file $Flow --step run_relax_config --key-file $Key
& $Pilot config profile list
```

Use `config profile upsert ID --input-file profile.json` to edit or add machines.
A representative profile is:

```json
{
  "type": "slurm",
  "hostname": "cluster.example.org",
  "username": "researcher",
  "port": 22,
  "timeout": 60,
  "key_filename": "C:/Users/researcher/.ssh/id_ed25519",
  "remote_root": "/scratch/researcher/dptb",
  "python_path": "python3",
  "resources": {
    "number_node": 1,
    "cpu_per_node": 1,
    "gpu_per_node": 0,
    "queue_name": "cpu",
    "custom_flags": ["source /scratch/researcher/environment.sh", "#SBATCH --time=00:03:00"]
  }
}
```

`custom_flags` supports individual shell setup lines as used by negf-flow.
All `#SBATCH` directives are placed before executable lines. Environment commands
run in the batch shell before the tool; a nonzero setup command exits the job.
`source_list` also supports paths to shell setup files. Use `source /path/.env`
when the file is a Bash-compatible environment script; there is no implicit
dotenv parser. Keep secrets out of these configuration strings. `python_path`
defaults to `python3` resolved after sourcing, so activated conda environments work.

The imported production CPU/GPU resource counts are preserved. For acceptance
testing use separate smoke profiles with one CPU, zero/one GPU, a three-minute
walltime and a dedicated remote subdirectory; do not silently reduce production
resources.

## Codex tools and artifacts

Select an explicit profile per submission. The normal `tool call` path remains
local. Obtain the tool schema and user approval before a calculation; once the
user has authorized the concrete test, use `--confirmed` once.

```powershell
& $Pilot --session-id slurm-check tool schema check_remote_environment
& $Pilot --session-id slurm-check continuation doctor
& $Pilot --session-id slurm-check continuation begin --goal 'Verify the remote environment and recover the report'
& $Pilot --session-id slurm-check task submit check_remote_environment --profile cpu-smoke --confirmed --submit-only
# gpu-smoke.json: {"mode":"gpu"}
& $Pilot --session-id slurm-check task submit check_remote_environment --profile gpu-smoke --input-file gpu-smoke.json --confirmed --submit-only
& $Pilot --session-id slurm-check continuation wait
```

The runner performs tracking without model polling. After completion use
`task status TASK_ID`, `artifact list`, `artifact preview ARTIFACT_ID`, and
`artifact download ARTIFACT_ID` in the same session. The JSON report records
the compute hostname, Python version, Slurm job ID, environment and arithmetic
check. GPU mode also checks a real CUDA tensor operation. Other remote-capable
Full tools use the same submission interface and path staging.

Results, nested file/directory artifacts, tool logs and the default
`slurm-<job-id>.out` are downloaded into the local task directory. Custom scheduler
output destinations outside that directory must be inspected on the cluster.
Remote task directories are retained for diagnosis. Failed environment setup
usually appears in scheduler output before a tool log exists.

## DSH tools

Use the same workspace as Codex to share its execution profiles:

- `dptb_profile_list` lists Bohrium and Slurm machines.
- `dptb_profile_import_dispatcher` accepts `id`, `file`, `step`, and `key_file`.
- `dptb_profile_upsert` accepts `id` and the profile object shown above.
- Profile writes, remote submissions and cancellation request DSH approval.
- `dptb_continuation_begin`, then `dptb_task_submit` with `name`, `arguments`,
  and `profile`, then `dptb_continuation_wait` uses the independent runner.
- `dptb_task_status` and `dptb_artifact_list/preview/download` expose recovered
  state and artifacts. A completion event resumes the original session.

Existing workflow validation and exact-plan approval apply to Slurm workflows.
The DSH host integration is covered by automated tests; real cluster acceptance
for this change runs through Codex Full.

## Restart, cancellation and uncertain submission

`runner start` restores tracking after local restart; `runner stop` only stops
tracking. `task cancel TASK_ID` sends `scancel` using the persisted scheduler ID
and reports scheduler rejection. DSH exposes the equivalent approved controls.

Each Slurm task saves `slurm-submission.json`, `slurm-receipt.json`, and (once
received) `slurm-job-id.txt`. Recovery uses the original endpoint, submission
directory and scheduler ID, even after a machine list edit. It never generates
a new submission directory or retries `sbatch` automatically.

When submission is interrupted, `submission_unknown` means the scheduler may
already have accepted the job. Inspect `squeue`/`sacct` and match the job's
working directory or script before reconciling. The submission hash is the
40-character directory identifier, not the numeric Slurm ID.

```powershell
& $Pilot --session-id slurm-check task reconcile TASK_ID --submission-hash HASH --slurm-job-id NUMERIC_ID
```

`--slurm-job-id` can be omitted when a matching numeric receipt was saved. DSH
accepts `slurm_job_id` on `dptb_task_reconcile`. A conflicting ID is rejected.
Only use `--mark-not-submitted` / `mark_not_submitted` after verifying that no
job was accepted. Reconciliation never resubmits work. Missing receipt files
require restoring the task's local state before automatic recovery is possible.

Submission transport retries and DPDispatcher's automatic failed-job resubmission
are deliberately disabled. Read-only polling can retry safely; an unknown
scheduler response remains a polling error rather than being treated as success.
