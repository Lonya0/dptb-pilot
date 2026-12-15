from __future__ import annotations

import asyncio
import contextlib
import io
import inspect
import os
import types
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any, Literal, Union, get_args, get_origin, get_type_hints


@dataclass
class ToolSpec:
    name: str
    function: Any
    category: str = "scientific"
    remote_capable: bool = True
    read_only: bool = False
    parallel_safe: bool = False
    requires_confirmation: bool = False
    import_error: str | None = None
    description: str = ""

    @property
    def signature(self) -> inspect.Signature:
        return inspect.signature(self.function)

    def schema(self) -> dict[str, Any]:
        if self.function is None:
            return {"type": "object", "properties": {}, "required": [], "additionalProperties": False}
        properties: dict[str, Any] = {}
        required: list[str] = []
        try:
            hints = get_type_hints(self.function, include_extras=True)
        except (NameError, TypeError):
            hints = {}
        for name, parameter in self.signature.parameters.items():
            if name in {"self", "ctx", "context"}:
                continue
            annotation = hints.get(name, parameter.annotation)
            properties[name] = _schema_for(annotation)
            if parameter.default is inspect.Parameter.empty:
                required.append(name)
            elif parameter.default is not None:
                properties[name]["default"] = _jsonable(parameter.default)
        return {
            "type": "object",
            "properties": properties,
            "required": required,
            "additionalProperties": False,
        }


def _jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if value is inspect.Parameter.empty:
        return None
    try:
        import dataclasses

        if dataclasses.is_dataclass(value):
            return dataclasses.asdict(value)
    except Exception:
        pass
    return value


def _schema_for(annotation: Any) -> dict[str, Any]:
    if annotation in (inspect.Parameter.empty, Any, object):
        return {}
    if annotation is Path:
        return {"type": "string", "format": "path"}
    origin = get_origin(annotation)
    args = get_args(annotation)
    if origin is Annotated:
        return _schema_for(args[0])
    if origin is Literal:
        values = list(args)
        base = type(values[0]) if values else str
        return {"type": _schema_for(base).get("type", "string"), "enum": values}
    if origin in (Union, types.UnionType):
        non_none = [item for item in args if item is not type(None)]
        if len(non_none) == 1:
            result = _schema_for(non_none[0])
            return {"anyOf": [result, {"type": "null"}]} if len(non_none) != len(args) else result
        variants = [_schema_for(item) for item in non_none]
        if len(non_none) != len(args):
            variants.append({"type": "null"})
        return {"anyOf": variants}
    if origin in (list, tuple, set, frozenset):
        return {"type": "array", "items": _schema_for(args[0] if args else Any)}
    if origin in (dict,):
        return {"type": "object", "additionalProperties": _schema_for(args[1] if len(args) == 2 else Any)}
    if annotation in (str,):
        return {"type": "string"}
    if annotation in (int,):
        return {"type": "integer"}
    if annotation in (float,):
        return {"type": "number"}
    if annotation in (bool,):
        return {"type": "boolean"}
    if hasattr(annotation, "__members__"):
        return {"type": "string", "enum": list(annotation.__members__)}
    return {}


TOOL_IMPORTS: tuple[tuple[str, str, str], ...] = (
    ("dptb_pilot.tools.modules.visualization.visualize_tool", "visualize_structure", "visualization"),
    ("dptb_pilot.tools.modules.visualization.visualize_bz_tool", "visualize_brillouin_zone", "visualization"),
    ("dptb_pilot.tools.modules.plot", "plot_line", "plot"),
    ("dptb_pilot.tools.modules.plot", "plot_scatter", "plot"),
    ("dptb_pilot.tools.modules.plot", "plot_bar", "plot"),
    ("dptb_pilot.tools.modules.plot", "plot_histogram", "plot"),
    ("dptb_pilot.tools.modules.plot", "plot_heatmap", "plot"),
    ("dptb_pilot.tools.modules.plot", "plot_subplots", "plot"),
    ("dptb_pilot.tools.modules.deeptb.config_tool", "generate_deeptb_e3_training_config", "deeptb"),
    ("dptb_pilot.tools.modules.deeptb.sk_baseline_model", "band_with_baseline_model", "deeptb"),
    ("dptb_pilot.tools.modules.deeptb.sk_baseline_model", "generate_sk_baseline_model", "deeptb"),
    ("dptb_pilot.tools.modules.lammps", "convert_lammps_data_structure", "lammps"),
    ("dptb_pilot.tools.modules.lammps", "convert_structure_to_lammps_data", "lammps"),
    ("dptb_pilot.tools.modules.lammps", "generate_lammps_input_file", "lammps"),
    ("dptb_pilot.tools.modules.lammps", "generate_lammps_inputs", "lammps"),
    ("dptb_pilot.tools.modules.lammps", "generate_press_tube_lammps_tasks", "lammps"),
    ("dptb_pilot.tools.modules.lammps", "generate_uniaxial_strain_ensemble_input_file", "lammps"),
    ("dptb_pilot.tools.modules.lammps", "generate_uniaxial_strain_input_file", "lammps"),
    ("dptb_pilot.tools.modules.lammps", "generate_unstrained_lammps_input_file", "lammps"),
    ("dptb_pilot.tools.modules.lammps", "prepare_lammps_tasks", "lammps"),
    ("dptb_pilot.tools.modules.lammps", "run_lammps", "lammps"),
    ("dptb_pilot.tools.modules.lammps", "submit_lammps_task", "lammps"),
    ("dptb_pilot.tools.modules.deeptb.negf", "run_negf", "deeptb"),
    ("dptb_pilot.tools.modules.deeptb.predict", "band_compare", "deeptb"),
    ("dptb_pilot.tools.modules.deeptb.predict", "band_gap", "deeptb"),
    ("dptb_pilot.tools.modules.deeptb.predict", "band_predict", "deeptb"),
    ("dptb_pilot.tools.modules.deeptb.predict", "band_predict_with_julia", "deeptb"),
    ("dptb_pilot.tools.modules.deeptb.predict", "dos_plot", "deeptb"),
    ("dptb_pilot.tools.modules.deeptb.predict", "dos_predict", "deeptb"),
    ("dptb_pilot.tools.modules.deeptb.predict", "hamiltonian_predict", "deeptb"),
    ("dptb_pilot.tools.modules.abacus.tools", "abacus_band_gap", "abacus"),
    ("dptb_pilot.tools.modules.abacus.tools", "abacus_band_plot", "abacus"),
    ("dptb_pilot.tools.modules.abacus.tools", "abacus_get_fermi_level", "abacus"),
    ("dptb_pilot.tools.modules.abacus.tools", "run_abacus", "abacus"),
    ("dptb_pilot.tools.modules.abacus.tools", "run_abacus_scf_nscf", "abacus"),
    ("dptb_pilot.tools.modules.deeptb.convert", "convert_vasp_poscar_structure", "deeptb"),
    ("dptb_pilot.tools.modules.lammps.conversion", "convert_lammps_data_to_structure", "lammps"),
    ("dptb_pilot.tools.modules.deeptb.dftio", "dftio_parse", "deeptb"),
    ("dptb_pilot.tools.modules.deeptb.model_test", "hamiltonian_test", "deeptb"),
    ("dptb_pilot.tools.modules.deeptb.training", "train_deeptb_model", "deeptb"),
    ("dptb_pilot.tools.modules.dpnegf.workflow_atoms", "dpnegf_build_supercell", "dpnegf"),
    ("dptb_pilot.tools.modules.dpnegf.workflow_atoms", "dpnegf_convert_overlap", "dpnegf"),
    ("dptb_pilot.tools.modules.dpnegf.workflow_atoms", "dpnegf_get_abacus_overlap", "dpnegf"),
    ("dptb_pilot.tools.modules.dpnegf.workflow_atoms", "dpnegf_prepare_lammps_tasks", "dpnegf"),
    ("dptb_pilot.tools.modules.dpnegf.workflow_atoms", "dpnegf_prepare_negf_tasks", "dpnegf"),
    ("dptb_pilot.tools.modules.dpnegf.workflow_atoms", "dpnegf_run_lammps_task", "dpnegf"),
    ("dptb_pilot.tools.modules.dpnegf.workflow_atoms", "dpnegf_run_negf_task", "dpnegf"),
    ("dptb_pilot.tools.modules.dpnegf.workflow_atoms", "dpnegf_transmission_plot", "dpnegf"),
    ("dptb_pilot.tools.modules.deepmd.training", "finetune_dpa3_model", "deepmd"),
    ("dptb_pilot.tools.modules.deepmd.training", "train_deepmd_model", "deepmd"),
    ("dptb_pilot.tools.modules.knowledge.mp_tool", "search_materials_project", "knowledge"),
    ("dptb_pilot.tools.modules.knowledge.mp_tool", "download_mp_structure", "knowledge"),
    ("dptb_pilot.tools.modules.knowledge.cod_tool", "search_cod_structures", "knowledge"),
    ("dptb_pilot.tools.modules.knowledge.cod_tool", "download_cod_structure", "knowledge"),
    ("dptb_pilot.tools.modules.knowledge.c2db_tool", "search_c2db", "knowledge"),
    ("dptb_pilot.tools.modules.knowledge.c2db_tool", "download_c2db_structure", "knowledge"),
    ("dptb_pilot.tools.modules.knowledge.rag_tool", "search_knowledge_base", "knowledge"),
    ("dptb_pilot.tools.modules.system.workspace_tool", "list_workspace_files", "system"),
    ("dptb_pilot.tools.modules.system.workspace_tool", "read_file_content", "system"),
    ("dptb_pilot.tools.modules.system.remote_smoke", "check_remote_environment", "system"),
    ("dptb_pilot.tools.modules.util.download_artifact", "download_artifact", "artifact"),
    ("dptb_pilot.tools.modules.util.get_file_path", "get_file_path", "system"),
)

REMOTE_TOOL_NAMES = {
    "band_with_baseline_model", "generate_sk_baseline_model", "run_lammps", "submit_lammps_task", "run_negf",
    "band_predict", "band_predict_with_julia", "dos_predict", "hamiltonian_predict",
    "hamiltonian_test", "run_abacus", "run_abacus_scf_nscf", "dpnegf_get_abacus_overlap",
    "dpnegf_run_lammps_task", "dpnegf_run_negf_task", "train_deepmd_model",
    "finetune_dpa3_model", "train_deeptb_model",
    "check_remote_environment",
}


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}
        self.errors: dict[str, str] = {}
        self.diagnostics: list[str] = []

    def discover(self) -> dict[str, ToolSpec]:
        for module_name, function_name, category in TOOL_IMPORTS:
            self._load_one(module_name, function_name, category)
        return self._tools

    def _load_one(self, module_name: str, function_name: str, category: str) -> ToolSpec:
        existing = self._tools.get(function_name)
        if existing is not None:
            return existing
        os.environ.setdefault("DPTB_PILOT_LOCAL_MODE", "1")
        os.environ.setdefault("DP_AGENT_RUNNING_MODE", "1")
        import importlib
        from contextlib import redirect_stderr, redirect_stdout

        try:
            captured_out, captured_err = io.StringIO(), io.StringIO()
            with redirect_stdout(captured_out), redirect_stderr(captured_err):
                module = importlib.import_module(module_name)
            if captured_out.getvalue().strip():
                self.diagnostics.extend(captured_out.getvalue().splitlines())
            if captured_err.getvalue().strip():
                self.diagnostics.extend(captured_err.getvalue().splitlines())
            function = getattr(module, function_name)
            spec = ToolSpec(
                name=function_name,
                function=function,
                category=category,
                remote_capable=function_name in REMOTE_TOOL_NAMES,
                read_only=function_name.startswith(("search_", "list_", "read_", "abacus_get_", "band_gap", "abacus_band_gap", "get_file_path")),
                parallel_safe=category in {"plot", "knowledge", "visualization"} or function_name in REMOTE_TOOL_NAMES,
                requires_confirmation=category in {"deeptb", "abacus", "lammps", "dpnegf", "deepmd"} or function_name == "check_remote_environment",
                description=inspect.getdoc(function) or "",
            )
        except Exception as exc:
            message = f"{type(exc).__name__}: {exc}"
            self.errors[function_name] = message
            spec = ToolSpec(name=function_name, function=None, category=category, remote_capable=function_name in REMOTE_TOOL_NAMES, import_error=message)
        self._tools[function_name] = spec
        return spec

    def names(self) -> list[str]:
        return list(dict.fromkeys(name for _, name, _ in TOOL_IMPORTS))

    def get(self, name: str) -> ToolSpec:
        tool = self._tools.get(name)
        if tool is None:
            entry = next((item for item in TOOL_IMPORTS if item[1] == name), None)
            if entry:
                tool = self._load_one(*entry)
        if tool is None:
            detail = self.errors.get(name)
            raise KeyError(f"Unknown tool: {name}" + (f" ({detail})" if detail else ""))
        if tool.function is None:
            raise RuntimeError(f"Tool {name} is currently unavailable: {tool.import_error}")
        return tool

    def validate_args(self, name: str, kwargs: dict[str, Any]) -> dict[str, Any]:
        spec = self.get(name)
        schema = spec.schema()
        properties = schema["properties"]
        unexpected = set(kwargs) - set(properties)
        missing = set(schema["required"]) - set(kwargs)
        if unexpected:
            raise ValueError(f"Unknown parameter(s) for {name}: {', '.join(sorted(unexpected))}")
        if missing:
            raise ValueError(f"Missing required parameter(s) for {name}: {', '.join(sorted(missing))}")
        for key, value in kwargs.items():
            _validate_value(name, key, value, properties[key])
        return kwargs

    def catalog(self) -> list[dict[str, Any]]:
        self.discover()
        return [
            {
                "name": spec.name,
                "available": spec.function is not None,
                "availability_error": spec.import_error,
                "category": spec.category,
                "remote_capable": spec.remote_capable,
                "read_only": spec.read_only,
                "parallel_safe": spec.parallel_safe,
                "requires_confirmation": spec.requires_confirmation,
                "description": spec.description,
                "input_schema": spec.schema(),
            }
            for spec in sorted(self.discover().values(), key=lambda item: item.name)
        ]

    async def invoke(self, name: str, kwargs: dict[str, Any]) -> Any:
        spec = self.get(name)
        self.validate_args(name, kwargs)
        converted = _convert_inputs(spec.function, kwargs)
        result = spec.function(**converted)
        if inspect.isawaitable(result):
            result = await result
        return _jsonable_result(result)


def _validate_value(tool_name: str, key: str, value: Any, schema: dict[str, Any]) -> None:
    if "enum" in schema and value not in schema["enum"]:
        raise ValueError(f"{tool_name}.{key} must be one of {schema['enum']}")
    if "anyOf" in schema:
        for candidate in schema["anyOf"]:
            try:
                _validate_value(tool_name, key, value, candidate)
                return
            except ValueError:
                pass
        raise ValueError(f"{tool_name}.{key} does not match an accepted type")
    expected = schema.get("type")
    valid = expected is None
    if expected == "string":
        valid = isinstance(value, str)
    elif expected == "null":
        valid = value is None
    elif expected == "integer":
        valid = isinstance(value, int) and not isinstance(value, bool)
    elif expected == "number":
        valid = isinstance(value, (int, float)) and not isinstance(value, bool)
    elif expected == "boolean":
        valid = isinstance(value, bool)
    elif expected == "array":
        valid = isinstance(value, list)
        if valid and schema.get("items"):
            for index, item in enumerate(value):
                _validate_value(tool_name, f"{key}[{index}]", item, schema["items"])
    elif expected == "object":
        valid = isinstance(value, dict)
        if valid and isinstance(schema.get("additionalProperties"), dict):
            for child_key, child_value in value.items():
                _validate_value(tool_name, f"{key}.{child_key}", child_value, schema["additionalProperties"])
    if not valid:
        raise ValueError(f"{tool_name}.{key} must be {expected or 'a valid value'}")


def _convert_inputs(function: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
    try:
        hints = get_type_hints(function, include_extras=True)
    except (NameError, TypeError):
        hints = {}

    def convert(value: Any, annotation: Any) -> Any:
        if annotation is Path and isinstance(value, (str, os.PathLike)):
            raw = os.fspath(value)
            if "://" in raw:
                return raw
            return Path(raw).expanduser()
        origin = get_origin(annotation)
        args = get_args(annotation)
        if origin in (Union, types.UnionType):
            for branch in args:
                if branch is type(None):
                    continue
                try:
                    return convert(value, branch)
                except (TypeError, ValueError):
                    continue
            return value
        if origin in (list, tuple, set, frozenset) and args and isinstance(value, (list, tuple, set, frozenset)):
            items = [convert(item, args[0]) for item in value]
            return tuple(items) if origin is tuple else origin(items)
        if origin is dict and len(args) == 2 and isinstance(value, dict):
            return {convert(key, args[0]): convert(item, args[1]) for key, item in value.items()}
        return value

    return {key: convert(value, hints.get(key)) for key, value in kwargs.items()}


def resolve_paths(function: Any, kwargs: dict[str, Any], base_dir: Path) -> dict[str, Any]:
    """Resolve Path-annotated inputs against the active Codex workspace."""
    try:
        hints = get_type_hints(function, include_extras=True)
    except (NameError, TypeError):
        hints = {}

    def resolve(value: Any, annotation: Any) -> Any:
        if annotation is Path and isinstance(value, (str, os.PathLike)):
            raw = os.fspath(value)
            if "://" in raw:
                return raw
            path = Path(raw).expanduser()
            resolved = path.resolve() if path.is_absolute() else (base_dir / path).resolve()
            try:
                resolved.relative_to(base_dir.resolve())
            except ValueError as exc:
                raise ValueError(f"Path input escapes the active workspace: {resolved}") from exc
            return str(resolved)
        origin = get_origin(annotation)
        args = get_args(annotation)
        if origin in (Union, types.UnionType):
            for branch in args:
                if branch is type(None):
                    continue
                converted = resolve(value, branch)
                if converted is not value:
                    return converted
            return value
        if origin in (list, tuple, set, frozenset) and args and isinstance(value, (list, tuple, set, frozenset)):
            converted = [resolve(item, args[0]) for item in value]
            return tuple(converted) if origin is tuple else origin(converted)
        if origin is dict and len(args) == 2 and isinstance(value, dict):
            return {resolve(key, args[0]): resolve(item, args[1]) for key, item in value.items()}
        return value

    return {key: resolve(value, hints.get(key)) for key, value in kwargs.items()}


def resolve_workspace_strings(kwargs: dict[str, Any], base_dir: Path) -> dict[str, Any]:
    """Normalize conventional workspace arguments used by legacy utilities."""
    result = dict(kwargs)
    for key in ("work_path", "workspace_path", "file_path"):
        value = result.get(key)
        if isinstance(value, str) and "://" not in value:
            path = Path(value).expanduser()
            resolved = (path if path.is_absolute() else base_dir / path).resolve()
            try:
                resolved.relative_to(base_dir.resolve())
            except ValueError as exc:
                raise ValueError(f"Workspace path escapes the active workspace: {resolved}") from exc
            result[key] = str(resolved)
    return result


def _jsonable_result(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _jsonable_result(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_jsonable_result(item) for item in value]
    if hasattr(value, "model_dump"):
        return _jsonable_result(value.model_dump())
    if hasattr(value, "dict") and callable(value.dict):
        return _jsonable_result(value.dict())
    if hasattr(value, "__dict__") and not isinstance(value, (str, bytes, int, float, bool)):
        return _jsonable_result(vars(value))
    return value

