"""Prepare the minimal Full-plugin registration change without writing outside NMTO.

This pure transformation is used by isolated integration tests. The resulting
integration.patch is the reviewable production change; it is not auto-applied.
"""

CATALOG = '''# NMTO Full-plugin extension (implementation remains under modules/nmto).
from dptb_pilot.tools.modules.nmto import TOOLS as _NMTO_TOOLS, READ_ONLY_TOOLS as _NMTO_READ_ONLY
TOOL_IMPORTS += tuple(
    ("dptb_pilot.tools.modules.nmto", name, "nmto") for name in _NMTO_TOOLS
)
REMOTE_TOOL_NAMES.update(_NMTO_TOOLS)


'''
METADATA = '''            if category == "nmto":
                spec.read_only = function_name in _NMTO_READ_ONLY
                spec.requires_confirmation = not spec.read_only
                spec.parallel_safe = False
'''


def registry_source(source: str) -> str:
    """Return a candidate registry, rejecting unsupported or already changed inputs."""
    if '# NMTO Full-plugin extension' in source:
        return source
    if '"nmto"' in source:
        raise ValueError('Registry already contains another NMTO registration; review manually')
    anchor = 'class ToolRegistry:\n'
    if source.count(anchor) != 1:
        raise ValueError('Unsupported registry: ToolRegistry anchor changed')
    source = source.replace(anchor, CATALOG + anchor, 1)
    anchor = '        except Exception as exc:\n            message = f"{type(exc).__name__}: {exc}"'
    if source.count(anchor) != 1:
        raise ValueError('Unsupported registry: tool loader anchor changed')
    return source.replace(anchor, METADATA + anchor, 1)
