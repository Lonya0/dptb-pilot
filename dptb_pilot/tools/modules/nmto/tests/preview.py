"""Use the real Full runtime plus the candidate registration in a temporary copy."""
from pathlib import Path
import shutil
import tempfile

from dptb_pilot.tools.modules.nmto.integration import registry_source


def preview_runtime():
    repo = Path(__file__).resolve().parents[5]
    source = repo / 'full_codex_plugin/dptb-pilot-full/runtime'
    directory = tempfile.TemporaryDirectory(prefix='nmto-plugin-preview-')
    dest = Path(directory.name) / 'runtime'
    shutil.copytree(source, dest, ignore=shutil.ignore_patterns('__pycache__'))
    file = dest / 'registry.py'
    file.write_text(registry_source(file.read_text(encoding='utf-8')), encoding='utf-8')
    return directory
