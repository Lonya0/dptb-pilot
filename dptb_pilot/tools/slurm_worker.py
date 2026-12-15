"""Minimal compute-node entry point; no local scheduler dependencies required."""
from __future__ import annotations

import asyncio
import inspect
import shutil
import traceback
from pathlib import Path

import jsonpickle


def run(function, arguments):
    root = Path.cwd().resolve()
    output = root / "outputs"
    output.mkdir(exist_ok=True)
    copied = {}

    def collect(value):
        if isinstance(value, (str, Path)):
            try:
                source = Path(value).resolve()
                exists = source.exists() and source != root
            except (OSError, ValueError):
                exists = False
            if exists:
                if source == output or output in source.parents:
                    return source.relative_to(root).as_posix()
                if source in output.parents:
                    raise ValueError("Artifact directory contains the output staging directory")
                if source not in copied:
                    destination = output / str(len(copied)) / source.name
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    if source.is_dir():
                        shutil.copytree(source, destination)
                    else:
                        shutil.copy2(source, destination)
                    copied[source] = destination.relative_to(root).as_posix()
                return copied[source]
            return str(value) if isinstance(value, Path) else value
        if isinstance(value, dict):
            return {key: collect(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [collect(item) for item in value]
        return value

    try:
        result = function(**arguments)
        if inspect.isawaitable(result):
            result = asyncio.run(result)
        result = collect(result)
        (root / "results.txt").write_text(jsonpickle.dumps(result), encoding="utf-8")
    except BaseException:
        (root / "err").write_text(traceback.format_exc(), encoding="utf-8")
        raise
