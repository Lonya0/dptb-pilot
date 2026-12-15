from __future__ import annotations

import json
from contextlib import redirect_stdout
import sys
from pathlib import Path
from typing import Any

from .executors.remote import RemoteExecutor, RemoteSubmissionUncertain


def dispatch() -> Any:
    payload = json.loads(sys.stdin.read() or "{}")
    operation = str(payload.get("operation") or "")
    profile_id = str(payload.get("profile_id") or "")
    profile = payload.get("profile") or {}
    if not isinstance(profile, dict):
        raise ValueError("Remote profile must be an object")
    task_dir = Path.cwd()
    executor = RemoteExecutor(isolated=False)
    if operation == "submit":
        data: Any = executor._submit_sync(profile_id, profile, str(payload.get("tool") or ""), payload.get("args") or {}, task_dir)
    elif operation in {"status", "result", "cancel"}:
        data = executor._invoke_sync(operation, profile_id, profile, str(payload.get("remote_job_id") or ""), task_dir)
    else:
        raise ValueError(f"Unsupported remote operation: {operation}")
    return data


def main() -> int:
    try:
        # Third-party libraries may print during submission. Keep stdout as a
        # single JSON response; diagnostics belong on stderr.
        with redirect_stdout(sys.stderr):
            data = dispatch()
    except Exception as exc:
        print(json.dumps({"ok": False, "uncertain": isinstance(exc, RemoteSubmissionUncertain), "error": f"{type(exc).__name__}: {exc}"}, ensure_ascii=False))
        return 1
    print(json.dumps({"ok": True, "data": data}, ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
