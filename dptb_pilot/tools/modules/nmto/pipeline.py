"""Explicit sequential NMTO stage configuration; no shell commands in plans."""
from __future__ import annotations
import inspect
import json
from pathlib import Path
from typing import get_type_hints
from .common import inside, lock, path, save


def resolve_arguments(function, arguments: dict, workspace: Path) -> dict:
    hints = get_type_hints(function)
    values = dict(arguments)
    inspect.signature(function).bind(**values)
    for name, value in values.items():
        hint = hints.get(name)
        if value is not None and (hint is Path or Path in getattr(hint, '__args__', ()) or name == 'work_path'):
            target = inside(workspace, value)
            values[name] = str(target) if name == 'work_path' else target
    return values


def nmto_run_pipeline(workspace: Path, config_file: str = 'nmto.json') -> dict:
    """Run ordered NMTO stages, recording results after each step and stopping on failure.

    Parameters
    ----------
    workspace : Path
        Self-contained NMTO workspace, staged as one directory for remote execution.
    config_file : str
        Relative JSON with steps=[{id, tool, arguments}]. Only nmto tools except this
        pipeline are allowed. Path arguments resolve inside workspace.
    """
    from . import TOOLS
    root = path(workspace)
    config = json.loads(inside(root, config_file).read_text(encoding='utf-8'))
    if not isinstance(config, dict) or set(config) != {'steps'} or not isinstance(config['steps'], list) or not config['steps']:
        raise ValueError('Config must contain a nonempty steps list')
    ids, prepared = set(), []
    for step in config['steps']:
        if not isinstance(step, dict) or set(step) != {'id', 'tool', 'arguments'}:
            raise ValueError('Each step requires id, tool, arguments')
        name, identifier = step['tool'], step['id']
        if not isinstance(identifier, str) or not identifier or identifier in ids:
            raise ValueError('Step ids must be unique nonempty strings')
        ids.add(identifier)
        if name not in TOOLS or name == 'nmto_run_pipeline':
            raise ValueError(f'Unknown or recursive NMTO stage: {name}')
        if not isinstance(step['arguments'], dict):
            raise ValueError('Step arguments must be an object')
        values = resolve_arguments(TOOLS[name], step['arguments'], root)
        if 'work_path' in inspect.signature(TOOLS[name]).parameters and 'work_path' not in values:
            values['work_path'] = str(root)
        prepared.append((step, values))
    report = root / 'nmto-pipeline.json'
    state = dict(status='running', config_file=config_file, steps=[])
    with lock(root / '.nmto-pipeline'):
        save(report, state)
        for step, values in prepared:
            entry = dict(id=step['id'], tool=step['tool'], status='running')
            state['steps'].append(entry)
            save(report, state)
            try:
                result = TOOLS[step['tool']](**values)
                entry.update(status=result.get('status', 'succeeded'), result=result)
                if entry['status'] != 'succeeded':
                    raise RuntimeError(f"Stage {step['id']} returned {entry['status']}; pipeline stopped")
            except Exception as exc:
                entry.update(status='failed', error=f'{type(exc).__name__}: {exc}')
                state['status'] = 'failed'
                save(report, state)
                raise RuntimeError(f"NMTO stage {step['id']} failed; see {report}: {exc}") from exc
            save(report, state)
        state['status'] = 'succeeded'
        save(report, state)
    return dict(status='succeeded', report_path=report, output_path=root, stages=state['steps'])
