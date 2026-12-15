from __future__ import annotations

import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

CONFIG_VERSION = 1
DEFAULT_CONFIG: dict[str, Any] = {
    "version": CONFIG_VERSION,
    "workspace_root": ".",
    "python_path": None,
    "active_profile": "local",
    "profiles": {"local": {"type": "local"}},
    "workflow_mode": "auto",
    "strict_scientific_routing": True,
    "max_parallelism": 4,
    "poll_interval_seconds": 30,
    "submission_recovery_grace_seconds": 180,
    "continuation": {"enabled": True, "native_fallback": True, "codex_path": None},
}


def workspace_root() -> Path:
    value = os.getenv("DPTB_PILOT_WORKSPACE") or os.getenv("CODEX_WORKSPACE_ROOT") or os.getcwd()
    path = Path(value).expanduser().resolve()
    if not path.exists():
        raise RuntimeError(f"Workspace root does not exist: {path}")
    if not path.is_dir():
        raise RuntimeError(f"Workspace root is not a directory: {path}")
    return path


def state_root() -> Path:
    return workspace_root() / ".dptb-pilot"


def config_path() -> Path:
    explicit = os.getenv("DPTB_PILOT_CONFIG")
    return Path(explicit).expanduser().resolve() if explicit else state_root() / "config.local.json"


def _read_raw() -> dict[str, Any]:
    path = config_path()
    if not path.exists():
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError:
        damaged = path.with_name(path.name + f".corrupt-{int(time.time())}")
        try:
            os.replace(path, damaged)
        except OSError:
            pass
        return {}
    except OSError as exc:
        raise RuntimeError(f"Cannot read DPTB Pilot config at {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise RuntimeError(f"DPTB Pilot config must contain a JSON object: {path}")
    return value


def load_config() -> dict[str, Any]:
    raw = _read_raw()
    config = {**DEFAULT_CONFIG, **raw}
    config["version"] = CONFIG_VERSION
    profiles = raw.get("profiles")
    config["profiles"] = {"local": {"type": "local"}, **profiles} if isinstance(profiles, dict) else {"local": {"type": "local"}}
    config["workspace_root"] = str(workspace_root())
    config["workflow_mode"] = str(config.get("workflow_mode") or "auto").lower()
    if config["workflow_mode"] not in {"auto", "always", "disabled"}:
        config["workflow_mode"] = "auto"
    config["max_parallelism"] = max(1, min(32, int(config.get("max_parallelism") or 4)))
    config["poll_interval_seconds"] = max(2, min(3600, int(config.get("poll_interval_seconds") or 30)))
    config["submission_recovery_grace_seconds"] = max(30, min(3600, int(config.get("submission_recovery_grace_seconds") or 180)))
    return config


def python_executable() -> str:
    configured = load_config().get("python_path")
    if not configured:
        return sys.executable
    value = str(configured).strip()
    path = Path(value).expanduser()
    if path.is_absolute():
        return str(path)
    if path.parent != Path(".") or (workspace_root() / path).exists():
        return str((workspace_root() / path).resolve())
    return value


def save_config(config: dict[str, Any]) -> None:
    path = config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    value = dict(config)
    secret_fields = {"password", "access_key", "app_key", "token", "secret", "api_key"}
    profiles = value.get("profiles")
    if isinstance(profiles, dict):
        value["profiles"] = {
            profile_id: ({key: item for key, item in profile.items() if key not in secret_fields} if isinstance(profile, dict) else profile)
            for profile_id, profile in profiles.items()
        }
    value["version"] = CONFIG_VERSION
    value["workspace_root"] = str(workspace_root())
    from .state import atomic_write_json, file_lock

    with file_lock(path):
        atomic_write_json(path, value)


def _credential_user(profile_id: str, field: str) -> str:
    return f"{profile_id}:{field}"


def set_secret(profile_id: str, field: str, value: str) -> None:
    try:
        import keyring
    except ImportError as exc:
        raise RuntimeError("Install keyring to save credentials in the operating-system credential store") from exc
    keyring.set_password("DPTB-Pilot-Full", _credential_user(profile_id, field), value)


def get_secret(profile_id: str, field: str, *, required: bool = False) -> str | None:
    env_suffix = re.sub(r"[^A-Za-z0-9]", "_", profile_id).upper()
    value = os.getenv(f"DPTB_{field.upper()}_{env_suffix}") or os.getenv(f"DPTB_{field.upper()}")
    if not value:
        try:
            import keyring

            value = keyring.get_password("DPTB-Pilot-Full", _credential_user(profile_id, field))
        except Exception:
            value = None
    if required and not value:
        raise RuntimeError(f"Missing credential '{field}' for execution profile '{profile_id}'")
    return value


def upsert_profile(profile_id: str, profile: dict[str, Any], secrets: dict[str, str] | None = None) -> dict[str, Any]:
    profile_id = profile_id.strip()
    if not profile_id or profile_id == "local":
        raise ValueError("Profile ID must be non-empty and cannot replace 'local'")
    machine_type = str(profile.get("type") or "").lower()
    if machine_type not in {"bohrium", "slurm"}:
        raise ValueError("Remote profile type must be 'bohrium' or 'slurm'")
    secret_fields = {"password", "access_key", "app_key", "token"}
    clean = {key: value for key, value in profile.items() if key not in secret_fields}
    if machine_type == "slurm":
        resources = dict(clean.get("resources") or {})
        flags = resources.get("custom_flags", [])
        if isinstance(flags, str):
            flags = [flags]
        if not isinstance(flags, list) or any(not isinstance(flag, str) or not flag.strip() or "\x00" in flag for flag in flags):
            raise ValueError("Slurm resources.custom_flags must be a list of non-empty shell lines")
        resources["custom_flags"] = flags
        clean["resources"] = resources
    data = load_config()
    data["profiles"][profile_id] = clean
    if secrets:
        for field, value in secrets.items():
            if field not in secret_fields:
                raise ValueError(f"Unsupported secret field: {field}")
            set_secret(profile_id, field, value)
    save_config(data)
    return clean


def select_profile(profile_id: str) -> dict[str, Any]:
    data = load_config()
    if profile_id not in data["profiles"]:
        raise ValueError(f"Unknown execution profile: {profile_id}")
    data["active_profile"] = profile_id
    save_config(data)
    return {"active_profile": profile_id}


def import_dispatcher_profile(profile_id: str, filename: str, step: str, key_filename: str) -> dict[str, Any]:
    """Import one explicit negf-flow/DPDispatcher SSH step without credentials."""
    document = json.loads(Path(filename).expanduser().read_text(encoding="utf-8-sig"))
    executor = document["step_configs"][step]["executor"]
    machine = executor["machine_dict"]
    if machine.get("batch_type", "").lower() != "slurm" or machine.get("context_type", "").lower() != "sshcontext":
        raise ValueError("Selected step must use Slurm and SSHContext")
    remote = machine["remote_profile"]
    key = Path(key_filename).expanduser().resolve(strict=True)
    if not key.is_file():
        raise ValueError("SSH key_filename must point to a local file")
    profile = {"type": "slurm", "remote_root": machine["remote_root"], "key_filename": str(key),
               "resources": executor["resources_dict"],
               **{field: remote[field] for field in ("hostname", "username", "port", "timeout") if field in remote}}
    return upsert_profile(profile_id, profile)


def resolve_profile(profile_id: str | None = None) -> tuple[str, dict[str, Any]]:
    data = load_config()
    identifier = profile_id or data.get("active_profile") or "local"
    profile = data["profiles"].get(identifier)
    if not isinstance(profile, dict):
        raise ValueError(f"Unknown execution profile: {identifier}")
    return identifier, dict(profile)


def redacted_config() -> dict[str, Any]:
    data = load_config()
    result = json.loads(json.dumps(data))
    secret_fields = {"password", "access_key", "app_key", "token", "secret", "api_key"}
    for profile in result.get("profiles", {}).values():
        if isinstance(profile, dict):
            for field in secret_fields:
                profile.pop(field, None)
    result["config_path"] = str(config_path())
    result["state_root"] = str(state_root())
    return result

