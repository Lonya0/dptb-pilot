from __future__ import annotations

import mimetypes
import os
import re
import shutil
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
from urllib.request import url2pathname

from .config import get_secret, resolve_profile, workspace_root
from .state import StateStore, atomic_write_json, file_lock, read_json, utc_now

_PATH_RE = re.compile(r"(?:(?:[A-Za-z]:[\\/])|(?:/)|(?:\.\.?[\\/]))[^\s<>\"']+")
_URI_RE = re.compile(r"(?:bohrium|oss|https?)://[^\s<>\"']+", re.IGNORECASE)
_TEXT_SUFFIXES = {".json", ".yaml", ".yml", ".txt", ".md", ".csv", ".log", ".out", ".xml", ".py"}


def is_artifact_producer(tool: str, category: str) -> bool:
    """Exclude retrieval, inspection, and file-conversion tools from compute artifacts."""
    if tool == "check_remote_environment":
        return True
    return category not in {"knowledge", "system", "artifact"} and not tool.startswith(("convert_", "search_", "list_", "read_", "get_file_path", "download_"))


def _manifest(store: StateStore) -> dict[str, Any]:
    value = read_json(store.artifacts, {"version": 1, "tasks": []})
    return value if isinstance(value, dict) and isinstance(value.get("tasks"), list) else {"version": 1, "tasks": []}


def _save_manifest(store: StateStore, value: dict[str, Any]) -> None:
    with file_lock(store.artifacts):
        atomic_write_json(store.artifacts, value)


def _safe_file(store: StateStore, relative: str | None) -> Path | None:
    if not relative:
        return None
    try:
        normalized = str(relative).replace("\\", "/")
        path = (workspace_root() / normalized).resolve()
        path.relative_to(workspace_root().resolve())
        if not path.is_file():
            legacy = (store.files / normalized).resolve()
            legacy.relative_to(store.files.resolve())
            path = legacy
    except (OSError, RuntimeError, ValueError):
        return None
    return path if path.is_file() else None


def _preview(path: Path) -> tuple[str, str | None]:
    mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    if mime.startswith("image/"):
        return "image", None
    if path.suffix.lower() in {".npy", ".npz"}:
        try:
            import numpy as np

            data = np.load(path, allow_pickle=False)
            if isinstance(data, np.lib.npyio.NpzFile):
                try:
                    text = "npz archive\n" + "\n".join(f"{key}: shape={data[key].shape}, dtype={data[key].dtype}" for key in data.files)
                finally:
                    data.close()
                return "text", text[:5000]
            return "text", f"npy array: shape={data.shape}, dtype={data.dtype}"
        except Exception as exc:
            return "binary", f"NumPy preview unavailable: {exc}"
    if mime.startswith("text/") or path.suffix.lower() in _TEXT_SUFFIXES:
        try:
            return "text", path.read_text(encoding="utf-8", errors="replace")[:10000]
        except OSError:
            return "unavailable", None
    return "binary", None


def _relative(path: Path, store: StateStore) -> str:
    return path.resolve().relative_to(workspace_root().resolve()).as_posix()


def _candidates(value: Any) -> list[str]:
    values: list[str] = []
    if isinstance(value, Path):
        values.append(str(value))
    elif isinstance(value, str):
        values.append(value)
    elif isinstance(value, dict):
        for item in value.values():
            values.extend(_candidates(item))
    elif isinstance(value, (list, tuple, set)):
        for item in value:
            values.extend(_candidates(item))
    return values


def collect_paths(value: Any) -> list[str]:
    paths: list[str] = []
    for candidate in _candidates(value):
        paths.extend(_URI_RE.findall(candidate))
        paths.extend(_PATH_RE.findall(candidate))
        if Path(candidate).suffix.lower() in _TEXT_SUFFIXES | {".png", ".jpg", ".jpeg", ".npy", ".npz", ".zip", ".tgz", ".h5", ".vasp", ".cif"}:
            paths.append(candidate)
    seen: set[str] = set()
    return [item for item in paths if not (item in seen or seen.add(item))]


def record_task(store: StateStore, task_id: str, workflow_id: str | None, tool: str, result: Any, *, execution_mode: str = "Local", base_dir: Path | None = None, provenance: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    for value in collect_paths(result):
        source = value.strip("`'\".,;:!? )]")
        local: Path | None = None
        try:
            candidate = Path(source).expanduser()
            if not candidate.is_absolute():
                for base in (base_dir, store.files, store.root):
                    if base is None:
                        continue
                    attempt = (base / candidate).resolve()
                    if attempt.is_file():
                        candidate = attempt
                        break
            if candidate.is_file():
                local = candidate.resolve()
        except OSError:
            local = None
        if local:
            try:
                workspace_path = _relative(local, store)
            except ValueError:
                continue
        elif source.lower().startswith(("bohrium://", "oss://", "http://", "https://")):
            workspace_path = None
        else:
            candidate = _safe_file(store, source)
            if not candidate:
                continue
            workspace_path = source.replace("\\", "/")
        if local:
            mime_type = mimetypes.guess_type(local.name)[0] or "application/octet-stream"
            preview_kind, _preview_text = _preview(local)
            size = local.stat().st_size
        else:
            uri_name = Path(urlparse(source).path).name
            mime_type = mimetypes.guess_type(uri_name)[0] or "application/octet-stream"
            preview_kind = "remote"
            size = None
        found.append({
            "id": uuid.uuid4().hex,
            "task_id": task_id,
            "workflow_id": workflow_id,
            "source_path": source,
            "workspace_path": workspace_path,
            "execution_mode": execution_mode,
            "status": "available" if workspace_path else "remote",
            "mime_type": mime_type,
            "size": size,
            "preview_kind": preview_kind,
            "created_at": utc_now(),
            "provenance": {"tool": tool, **(provenance or {})},
        })
    if not found:
        return []
    with file_lock(store.artifacts):
        manifest = _manifest(store)
        manifest["tasks"].insert(0, {"id": uuid.uuid4().hex, "task_id": task_id, "workflow_id": workflow_id, "tool": tool, "completed_at": utc_now(), "artifacts": found})
        atomic_write_json(store.artifacts, manifest)
    return found


def list_artifacts(store: StateStore) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for task in _manifest(store).get("tasks", []):
        for artifact in task.get("artifacts", []):
            item = dict(artifact)
            path = _safe_file(store, item.get("workspace_path"))
            item["exists"] = bool(path)
            item["file_name"] = path.name if path else None
            item["absolute_path"] = str(path) if path else None
            item["size"] = path.stat().st_size if path else None
            item["mime_type"] = mimetypes.guess_type(path.name)[0] if path else "application/octet-stream"
            item["can_stage"] = not path and str(item.get("source_path", "")).split(":", 1)[0].lower() in {"bohrium", "oss", "http", "https"}
            item["preview_kind"], item["content_preview"] = _preview(path) if path else ("unavailable", None)
            result.append(item)
    return result


def find_artifact(store: StateStore, artifact_id: str) -> dict[str, Any]:
    for item in list_artifacts(store):
        if item.get("id") == artifact_id:
            return item
    raise KeyError(f"Artifact not found: {artifact_id}")


def _validate_artifact_id(artifact_id: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", str(artifact_id)):
        raise ValueError("Invalid artifact ID")
    return str(artifact_id)


def stage_artifact(store: StateStore, artifact_id: str) -> dict[str, Any]:
    artifact_id = _validate_artifact_id(artifact_id)
    item = find_artifact(store, artifact_id)
    if item.get("exists"):
        return item
    source = str(item.get("source_path") or "")
    parsed = urlparse(source)
    destination_dir = store.files / "artifacts" / artifact_id
    destination_dir.mkdir(parents=True, exist_ok=True)
    if parsed.scheme.lower() == "file":
        source_path = Path(url2pathname(parsed.path or parsed.netloc)).resolve()
        if not source_path.is_file():
            raise FileNotFoundError(source_path)
        destination = destination_dir / source_path.name
        shutil.copy2(source_path, destination)
    elif parsed.scheme.lower() in {"bohrium", "oss"}:
        profile_id, profile = resolve_profile()
        from dp.agent.server.storage import storage_dict

        storage_config: dict[str, Any] = {}
        if parsed.scheme.lower() == "bohrium":
            storage_config = {
                "username": profile.get("username") or profile.get("email"),
                "password": get_secret(profile_id, "password", required=True),
                "project_id": str(profile.get("project_id") or ""),
            }
        storage = storage_dict[parsed.scheme.lower()](**storage_config)
        key = source[len(parsed.scheme) + 3:]
        downloaded = Path(storage.download(key, str(destination_dir)))
        if downloaded.is_dir():
            candidates = [path for path in downloaded.rglob("*") if path.is_file()]
            if not candidates:
                raise FileNotFoundError(f"No file downloaded from {source}")
            downloaded = candidates[0]
        destination = downloaded
    elif parsed.scheme.lower() in {"http", "https"}:
        import httpx

        name = Path(parsed.path).name or f"{artifact_id}.bin"
        destination = destination_dir / name
        response = httpx.get(source, follow_redirects=True, timeout=60)
        response.raise_for_status()
        destination.write_bytes(response.content)
    else:
        raise RuntimeError(f"Unsupported artifact URI scheme: {parsed.scheme or 'none'}")
    with file_lock(store.artifacts):
        manifest = _manifest(store)
        for task in manifest["tasks"]:
            for artifact in task.get("artifacts", []):
                if artifact.get("id") == artifact_id:
                    artifact["workspace_path"] = _relative(destination, store)
                    artifact["status"] = "available"
        atomic_write_json(store.artifacts, manifest)
    return find_artifact(store, artifact_id)


def preview_artifact(store: StateStore, artifact_id: str) -> dict[str, Any]:
    return find_artifact(store, artifact_id)


def download_artifact(store: StateStore, artifact_id: str, output_name: str | None = None, overwrite: bool = False) -> dict[str, Any]:
    item = find_artifact(store, artifact_id)
    if not item.get("exists"):
        item = stage_artifact(store, artifact_id)
    source = _safe_file(store, item.get("workspace_path"))
    if not source:
        raise FileNotFoundError("Artifact is not staged")
    destination = store.root / (output_name or source.name)
    destination = destination.resolve()
    destination.relative_to(store.root.resolve())
    if destination.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)
    return {"artifact": item, "path": str(destination)}

