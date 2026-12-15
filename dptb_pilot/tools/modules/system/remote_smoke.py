"""Small, safe remote runtime check for a configured CPU or GPU Slurm profile."""
from __future__ import annotations

import os
import platform
import sys
import json
from pathlib import Path


def check_remote_environment(mode: str = "cpu") -> dict[str, object]:
    """Check that a Slurm profile's sourced environment runs Python and (optionally) CUDA."""
    if mode not in {"cpu", "gpu"}:
        raise ValueError("mode must be cpu or gpu")
    result: dict[str, object] = {
        "mode": mode,
        "hostname": platform.node(),
        "python": sys.version.split()[0],
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "environment_loaded": bool(os.environ.get("CONDA_PREFIX") or os.environ.get("VIRTUAL_ENV")),
        "environment_name": os.path.basename(os.environ.get("CONDA_PREFIX") or os.environ.get("VIRTUAL_ENV") or ""),
        "check_value": sum(i * i for i in range(1000)),
    }
    if mode == "gpu":
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError("The sourced GPU environment does not provide PyTorch") from exc
        if not torch.cuda.is_available():
            raise RuntimeError("The sourced GPU environment cannot access a CUDA device")
        value = torch.arange(1000, dtype=torch.float64, device="cuda").square().sum()
        result.update(cuda_available=True, cuda_device_count=torch.cuda.device_count(), gpu_check_value=float(value.item()))
    report = Path("remote-environment.json")
    report.write_text(json.dumps(result, indent=2), encoding="utf-8")
    result["report"] = report
    return result
