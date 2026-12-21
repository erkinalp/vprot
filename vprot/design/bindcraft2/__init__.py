"""Native CUDA AlphaFold 2 forward & differentiable design engine for BindCraft2."""
from __future__ import annotations

from typing import Any

__version__ = "0.3.0"

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "BC2BatchedDesignModel": ("vprot.design.bindcraft2.batched_design", "BC2BatchedDesignModel"),
    "make_batched_differentiable_af2_trunk": ("vprot.design.bindcraft2.batched_design", "make_batched_differentiable_af2_trunk"),
    "run_batched_campaign": ("vprot.design.bindcraft2.batched_design", "run_batched_campaign"),
    "BC2DesignModel": ("vprot.design.bindcraft2.design_step", "BC2DesignModel"),
    "make_differentiable_af2_trunk": ("vprot.design.bindcraft2.design_step", "make_differentiable_af2_trunk"),
    "BC2ValPredictor": ("vprot.design.bindcraft2.predictor", "BC2ValPredictor"),
    "configure_cuda_runtime": ("vprot.design.bindcraft2.runtime", "configure_cuda_runtime"),
    "design_workspace_bytes": ("vprot.design.bindcraft2.runtime", "design_workspace_bytes"),
    "ensure_cueq_env": ("vprot.design.bindcraft2.runtime", "ensure_cueq_env"),
    "release_design_workspace": ("vprot.design.bindcraft2.runtime", "release_design_workspace"),
    "LoadedCheckpoint": ("vprot.design.bindcraft2.weights", "LoadedCheckpoint"),
    "load_af2_checkpoint_params": ("vprot.design.bindcraft2.weights", "load_af2_checkpoint_params"),
    "residue_geometry_tables": ("vprot.design.bindcraft2.weights", "residue_geometry_tables"),
}

__all__ = ["__version__", *_LAZY_EXPORTS.keys()]


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    import importlib

    mod = importlib.import_module(mod_name)
    val = getattr(mod, attr_name)
    globals()[name] = val
    return val
