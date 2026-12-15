"""Filesystem and process helpers shared only by NMTO tools."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import uuid
from contextlib import contextmanager
from typing import Any


def path(value: Path | str) -> Path:
    return Path(value).expanduser().resolve()


def inside(root: Path, relative: str | Path) -> Path:
    candidate = (root / relative).resolve()
    if not candidate.is_relative_to(root.resolve()):
        raise ValueError(f"Path must stay inside {root}: {relative}")
    return candidate


def positive(value: float, name: str) -> None:
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")


def require(root: Path, *names: str) -> None:
    for name in names:
        if not inside(root, name).is_file():
            raise FileNotFoundError(root / name)


def digest(file: Path) -> str:
    with file.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def save(file: Path, data: Any) -> Path:
    file.parent.mkdir(parents=True, exist_ok=True)
    temp = file.with_name(file.name + '.' + uuid.uuid4().hex + '.tmp')
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str, allow_nan=False) + '\n', encoding='utf-8')
    temp.replace(file)
    return file


@contextmanager
def lock(root: Path):
    """Refuse concurrent mutation of a shared calculation/cache directory."""
    root.mkdir(parents=True, exist_ok=True)
    file = root / '.nmto-pilot.lock'
    try:
        stream = file.open('x', encoding='utf-8')
    except FileExistsError as exc:
        raise RuntimeError(f"NMTO workspace is locked: {file}; verify no job is running before removing a stale lock") from exc
    try:
        with stream:
            stream.write(str(os.getpid()))
        yield
    finally:
        file.unlink(missing_ok=True)


def environment(bundle: Path | None = None) -> dict[str, str]:
    env = dict(os.environ)
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS', 'NT2_FIELD_OMP_THREADS',
                 'NT2_CHARGE_NODE_WORKERS', 'NT2_STRUCTURE_CLUSTER_WORKERS', 'NT2_STRUCTURE_BLAS_THREADS'):
        env[name] = '1'
    env.update(PYTHONUTF8='1', PYTHONIOENCODING='utf-8', MPLBACKEND='Agg', PYTHONDONTWRITEBYTECODE='1')
    if bundle:
        project = bundle / 'NMTO'
        env.update(NMTO_SNS_ROOT=str(bundle), NMTO_PROJECT_ROOT=str(project), NMTOIES_PYTHON=sys.executable)
        roots = [project / 'NMTOIES/python', project / 'NMTOTRANS/v2/python',
                 bundle / 'SNS/al_alumina_josephson_20261014']
        env['PYTHONPATH'] = os.pathsep.join([*(str(p) for p in roots), env.get('PYTHONPATH', '')])
    return env


def _kill_process_tree(process) -> None:
    if os.name == 'nt':
        subprocess.run(['taskkill', '/PID', str(process.pid), '/T', '/F'],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
    else:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    if process.poll() is None:
        process.kill()
    process.wait()


@contextmanager
def _forward_cancellation(process):
    """Forward Full-worker cancellation into the child's isolated POSIX group."""
    previous = {}

    def cancel(signum, frame):
        try:
            os.killpg(process.pid, signum)
        except ProcessLookupError:
            pass
        raise SystemExit(128 + signum)

    try:
        if os.name != 'nt' and threading.current_thread() is threading.main_thread():
            for signum in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
                previous[signum] = signal.getsignal(signum)
                signal.signal(signum, cancel)
        try:
            yield
        except subprocess.TimeoutExpired:
            _kill_process_tree(process)
            raise
        except BaseException:
            # Let nested NMTO workers forward cancellation before forcing exit.
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
            finally:
                _kill_process_tree(process)
            raise
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)


def run(argv: list[str], cwd: Path, label: str, timeout_s: int, env: dict | None = None,
        stdin: str | None = None, accepted_codes: tuple[int, ...] = (0,)) -> dict:
    positive(timeout_s, 'timeout_s')
    log = cwd / f'nmto-{label}-{uuid.uuid4().hex[:8]}.log'
    command = [str(x) for x in argv]
    with log.open('w', encoding='utf-8') as stream:
        stream.write(json.dumps(command) + '\n')
        stream.flush()
        try:
            process = subprocess.Popen(command, cwd=cwd, env=env or environment(),
                                       stdin=subprocess.PIPE if stdin is not None else subprocess.DEVNULL,
                                       stdout=stream, stderr=subprocess.STDOUT, text=True,
                                       start_new_session=(os.name != 'nt'))
            with _forward_cancellation(process):
                process.communicate(input=stdin, timeout=timeout_s)
            result = process
        except subprocess.TimeoutExpired as exc:
            raise TimeoutError(f"{label} exceeded {timeout_s}s; see {log}") from exc
        except OSError as exc:
            raise RuntimeError(f"Cannot start {command[0]}; see {log}: {exc}") from exc
    if result.returncode not in accepted_codes:
        raise RuntimeError(f"{label} exited {result.returncode}; see {log}")
    return {'command': command, 'returncode': result.returncode, 'log_path': log}


def worker(action: str, data: dict, cwd: Path, timeout_s: int, bundle: Path | None = None) -> dict:
    config = save(cwd / ('nmto-' + action + '-' + uuid.uuid4().hex[:8] + '.json'), data)
    return run([sys.executable, str(Path(__file__).with_name('worker.py')), action, str(config)],
               cwd, action, timeout_s, environment(bundle))
