import os
import shutil
import uuid
from pathlib import Path
from typing import Any

from dp.agent.server.executor import executor_dict
from dp.agent.server.executor.dispatcher_executor import DispatcherExecutor


class _PortableDispatcherOS:
    """Limit Windows link compatibility to the upstream staging module."""

    def __getattr__(self, name):
        return getattr(os, name)

    def symlink(self, source, target, *args, **kwargs):
        if Path(source).name == "dptb_pilot" and (Path(source) / "tools" / "init.py").is_file():
            # The remote worker needs code and runtime assets, not the local
            # RAG corpus (hundreds of MB with Windows-incompatible long paths).
            if os.path.exists(target):
                raise FileExistsError(f"Package staging target already exists: {target}")
            def ignore(directory, names):
                skipped = {"__pycache__"}
                if Path(directory) == Path(source) / "tools":
                    skipped.add("data")
                return skipped.intersection(names)
            shutil.copytree(source, target, ignore=ignore)
            return
        # A directory junction created on a previous staging attempt is not
        # reported as a symlink by Python 3.11. Reuse it only for the same source.
        if os.path.exists(target) and os.path.samefile(source, target):
            return
        try:
            return os.symlink(source, target, *args, **kwargs)
        except OSError as exc:
            if os.name != "nt" or getattr(exc, "winerror", None) != 1314:
                raise
            if os.path.isdir(source):
                import _winapi

                _winapi.CreateJunction(os.path.abspath(source), os.path.abspath(target))
            else:
                # File staging also must work without the symlink privilege.
                shutil.copy2(source, target)


class NestedPathDispatcherExecutor(DispatcherExecutor):
    """Forward Path values nested in list/dict tool arguments."""

    def submit(self, fn, kwargs):
        cwd = Path.cwd().resolve()
        staged_root = cwd / f".dptb_nested_inputs_{uuid.uuid4().hex}"
        forwarded: dict[Path, Path] = {}
        staged_paths: dict[Path, Path] = {}

        def prepare(value: Any, *, nested: bool = False) -> Any:
            if isinstance(value, Path):
                if not nested:
                    return value
                source = value.resolve(strict=True)
                try:
                    relative = source.relative_to(cwd)
                except ValueError:
                    relative = None
                if relative is not None and relative.parts:
                    forwarded[cwd / relative.parts[0]] = cwd / relative.parts[0]
                    return type(value)(relative)

                if source in staged_paths:
                    return staged_paths[source].relative_to(cwd)
                staged_path = staged_root / str(len(staged_paths)) / source.name
                staged_path.parent.mkdir(parents=True, exist_ok=True)
                if source.is_dir():
                    shutil.copytree(source, staged_path)
                else:
                    shutil.copy2(source, staged_path)
                staged_paths[source] = staged_path
                forwarded[staged_root] = staged_root
                return staged_path.relative_to(cwd)
            if isinstance(value, list):
                return [prepare(item, nested=True) for item in value]
            if isinstance(value, tuple):
                return tuple(prepare(item, nested=True) for item in value)
            if isinstance(value, set):
                return {prepare(item, nested=True) for item in value}
            if isinstance(value, frozenset):
                return frozenset(prepare(item, nested=True) for item in value)
            if isinstance(value, dict):
                return {
                    prepare(key, nested=True): prepare(item, nested=True)
                    for key, item in value.items()
                }
            return value

        prepared_kwargs = {
            key: prepare(value)
            for key, value in kwargs.items()
        }
        added_packages = [str(path) for path in forwarded.values()]
        self.python_packages.extend(added_packages)
        try:
            return super().submit(fn, prepared_kwargs)
        finally:
            for package in added_packages:
                try:
                    self.python_packages.remove(package)
                except ValueError:
                    pass
            if staged_root.exists():
                shutil.rmtree(staged_root)

    def get_results(self, job_id):
        result = super().get_results(job_id)
        if result == {} and not Path("results.txt").is_file():
            raise RuntimeError(
                f"Remote job {job_id} finished without results.txt or an error file"
            )
        return result


def register_nested_path_dispatcher() -> None:
    # Bohrium's DPDispatcher context writes ``.sub`` shell scripts in text
    # mode. On Windows, the default newline translation turns their LF into
    # CRLF before upload, which makes Linux reject the script. Normalize and
    # write without platform newline translation at the point where the
    # context materializes the remote file.
    from dpdispatcher.contexts.dp_cloud_server_context import BohriumContext

    if not getattr(BohriumContext.write_local_file, "_dptb_lf_only", False):
        def write_local_file_lf(self, fname, write_str):
            normalized = write_str.replace("\r\n", "\n").replace("\r", "\n")
            local_path = os.path.join(self.local_root, fname)
            with open(local_path, "w", newline="\n") as stream:
                stream.write(normalized)
            return local_path

        write_local_file_lf._dptb_lf_only = True
        BohriumContext.write_local_file = write_local_file_lf

    if os.name == "nt":
        import dp.agent.server.executor.dispatcher_executor as upstream

        upstream.os = _PortableDispatcherOS()
    executor_dict['dispatcher'] = NestedPathDispatcherExecutor
