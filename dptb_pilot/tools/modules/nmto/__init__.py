"""NMTO tools shared by Codex Full and DSH Full, with lazy numerical dependencies."""
from .periodic import (nmto_build, nmto_environment_check, nmto_export_kmat,
                       nmto_prepare_case, nmto_run_scf, nmto_run_postprocess, nmto_validate_inputs)
from .kmat import nmto_validate_kmat
from .sns import nmto_prepare_sns_case, nmto_run_open_scf, nmto_run_transport
from .postprocess import nmto_run_negf, nmto_run_supercurrent, nmto_split_cpr
from .pipeline import nmto_run_pipeline

TOOLS = {function.__name__: function for function in (
    nmto_build, nmto_environment_check, nmto_export_kmat, nmto_prepare_case,
    nmto_run_scf, nmto_run_postprocess, nmto_validate_inputs, nmto_validate_kmat, nmto_prepare_sns_case,
    nmto_run_open_scf, nmto_run_transport, nmto_run_negf, nmto_run_supercurrent,
    nmto_split_cpr, nmto_run_pipeline,
)}
READ_ONLY_TOOLS = {'nmto_environment_check', 'nmto_validate_inputs', 'nmto_validate_kmat'}
__all__ = list(TOOLS)
