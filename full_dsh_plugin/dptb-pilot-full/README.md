# DPTB Pilot Full for DeepSeek Harness

This bundle adds the complete DPTB Pilot Full Python catalog to a DeepSeek Harness (DSH) profile. DSH owns tool calls and per-session approvals; the local Python runtime validates and executes tools. A detached local runner submits and tracks Bohrium/Slurm jobs, advances approved workflows, and collects artifacts when DSH is closed. Settled batches are durably queued for the same session to analyze after it returns.

## Compatibility

This source bundle targets **DSH 0.3.0-rc.2** and its matching Cordis interfaces. Use Node.js **24.22.3–24.x** or **26.13.1+**, Python 3.11+, and npm. The compatibility range is pinned because session resume and tool interfaces are public but versioned APIs. Codex Full remains a separate plugin.

DSH has named profiles rather than a universal CLI default. The setup script selects the existing Desktop profile when its manifest is present, otherwise initializes/uses `web`; pass `--profile NAME` to select another ordinary profile. Desktop's `desktop` profile is reserved for its Electron carrier: the standalone npm CLI refuses to write it. Install from the running Desktop application's plugin interface when that is the current profile. The setup script never edits a profile manifest directly; DSH's package manager makes the change.

## Install

From the repository root, use the Python environment that already runs DPTB Pilot:

```powershell
python .\full_dsh_plugin\dptb-pilot-full\scripts\setup.py --workspace .
```

Or run `full_dsh_plugin\dptb-pilot-full\setup.bat`. Supply paths explicitly if the CLI/runtime are not on `PATH`:

```powershell
python .\full_dsh_plugin\dptb-pilot-full\scripts\setup.py `
  --workspace C:\work\science `
  --dsh-path C:\tools\dsh.cmd `
  --node-path C:\tools\node.exe `
  --profile web
```

For the Desktop app's reserved `desktop` profile, prepare the local runtime without asking the standalone CLI to edit that profile:

```powershell
python .\full_dsh_plugin\dptb-pilot-full\scripts\setup.py --workspace . --prepare-only
```

Then add `full_dsh_plugin/dptb-pilot-full` from the running Desktop application's local-plugin interface. The prepare step checks Python/Node dependencies, builds the plugin, and writes the local runtime installation metadata; only the Desktop app installs the plugin into its reserved profile.

The installer checks DSH and Node compatibility, Python dependencies and tool/RAG diagnostics; builds the bundle; records the repository, Python runtime and workspace in `$DSH_HOME/dptb-pilot/installation.json`; then asks DSH to link the bundle into the selected profile and verifies the effective config. It preserves other profile configuration and installation settings. Use `--check-only` to diagnose without installing, `--install-dependencies` to install missing Python requirements, and `--prepare-rag` to build the local knowledge index. Missing CLI/runtime or incomplete Python requirements are reported rather than silently skipped.

Open/restart the chosen profile after installation. At startup the plugin imports the full registry and registers every tool. `dptb_catalog` reports original Python schemas, per-tool availability and any startup/schema conversion errors. Unsupported schema shapes remain visible as unavailable tools rather than disappearing.

## Configure remote execution

See the [SSH/Slurm guide](../../docs/slurm-remote.md) for machine import from
negf-flow, `custom_flags` environment scripts, small CPU/GPU tests, artifacts and
uncertain-submission reconciliation. DSH provides approved
`dptb_profile_upsert` and `dptb_profile_import_dispatcher` tools for the same
machine list used by Codex Full. SSH private keys remain local files; only their
paths are stored in profiles.

Create Bohrium or Slurm profiles using the existing DPTB Pilot configuration/credential commands. Keep access tokens, passwords, private keys and API secrets in the operating-system credential store; the workspace config contains only profile metadata and credential references. Check `dptb_profile_list`, `dptb_config_show` and `dptb_status` before submitting. The plugin rejects obvious plaintext secret fields in a profile and never accepts credentials as tool arguments.

Ordinary scientific tools execute locally. Remote submission is deliberately a separate `dptb_task_submit` operation with an explicit tool, JSON arguments and Bohrium/Slurm profile. The DSH host requests one-time approval for calculations, cancellation, sensitive maintenance and reconciliation; denying the request does not dispatch the operation. Workflow approval displays the complete stored plan and binds approval to its exact digest. Review and receive user approval before `dptb_workflow_run`.

## Durable jobs and session continuation

Before starting background work, call `dptb_continuation_begin` with the user's goal and acceptance criteria. Submit the complete independent remote batch (or run the approved workflow) and call `dptb_continuation_wait`. DSH ends its current turn. The local runner persists the accepted task/profile/work directory, performs remote submission in an isolated worker, polls the scheduler, recovers output files and advances workflow nodes. It has no model dependency and continues while the DSH process is closed.

When the batch settles, its result summary and a uniquely identified wakeup event are written to local state. On DSH startup the plugin resumes the original session, verifies its workspace, and queues a follow-up into that session's inbox. User input takes precedence. Delivery is acknowledged by exact event ID after the model reads the summary; delivery attempts whose result is uncertain are never sent a second time automatically. The model should inspect task state and actual artifact files, continue the original objective, and call `dptb_continuation_complete` only after verifying and delivering the result. Plugin unload or DSH shutdown does not cancel accepted remote jobs.

Useful tools include:

- `dptb_task_list`, `dptb_task_status`, `dptb_task_cancel`, and `dptb_task_reconcile` for durable task management. `dptb_task_wait` is bounded to 60 seconds; do not poll long jobs from the model.
- `dptb_workflow_validate`, `dptb_workflow_review`, `dptb_workflow_commit`, `dptb_workflow_get`, `dptb_workflow_approve`, and `dptb_workflow_run` for DAG planning, explicit approval and runner-owned execution.
- `dptb_artifact_list`, `dptb_artifact_preview`, `dptb_artifact_stage`, and `dptb_artifact_download` for recovered outputs and provenance.
- `dptb_rag_search`, `dptb_rag_sources`, `dptb_rag_doctor`, and `dptb_rag_rebuild` for local knowledge retrieval.
- `dptb_runner_status`, `dptb_runner_start`, and `dptb_runner_stop` to manage local tracking. Stopping the runner does not cancel scheduler jobs.

## Recovery and troubleshooting

- **DSH CLI missing:** install/use the matching DSH release and provide its executable with `--dsh-path`. Desktop's reserved profile must be managed by the Desktop application. Do not run npm `dsh plugin` against `desktop`.
- **Credentials unavailable:** update the OS credential entry and confirm the selected profile can authenticate. The runner records a structured failure; it does not log secret values.
- **`submission_unknown`:** the network may have accepted the job before the client lost its response. Check the scheduler first. Only then approve `dptb_task_reconcile` with the scheduler submission hash or explicitly mark it not submitted. The runner never auto-resubmits uncertain work.
- **Runner stopped/restarted:** use `dptb_runner_start` or reopen the profile; the plugin starts tracking remembered sessions. Existing remote jobs are polled from durable state.
- **Original session cannot resume:** the event remains in the local outbox. Restore the original DSH session/profile and workspace; do not create a replacement session or blindly replay an ambiguous event. Inspect `dptb_continuation_status` and the summary path, then resolve through DSH session history.
- **Schema/import diagnostics:** inspect `dptb_catalog`, verify the recorded Python path/environment and required dependencies, then rerun the setup check. Individual broken tools are called out by name.

## Development checks

From the repository root:

```powershell
python -m pytest tests/test_full_dsh_plugin.py tests/test_full_codex_plugin.py tests/test_full_codex_continuation.py tests/test_full_codex_background_processes.py tests/test_full_codex_setup.py tests/test_full_codex_rag_recovery.py tests/test_remote_worker_protocol.py -q
Set-Location full_dsh_plugin/dptb-pilot-full
npm ci
npm test
```

The DSH tests cover full-catalog schema projection, IPC validation and Unicode results, approval, simulated Bohrium/Slurm execution, uncertain submission reconciliation, durable runner/outbox recovery and exact-session delivery.
