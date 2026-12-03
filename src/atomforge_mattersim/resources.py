"""Translate atomforge's resource names into the ones MatterSimCalculator takes.

Plain strings, so this can be tested on the host without torch.
"""

from atomforge_core.resources.resource_models import ResolvedResources

_DEVICES = {"cpu": "cpu", "cuda": "cuda"}
# MatterSimCalculator's dtype argument.
_DTYPES = {"f32": "float32", "f64": "float64"}


def torch_device(resolved: ResolvedResources) -> str:
    """The device for MatterSimCalculator and the checkpoint load."""
    if resolved.accelerator is None:
        return "cpu"
    try:
        return _DEVICES[resolved.accelerator]
    except KeyError:
        raise ValueError(
            f"Unsupported accelerator for mattersim-v1: {resolved.accelerator!r}"
        ) from None


def calculator_dtype(resolved: ResolvedResources) -> str:
    """MatterSimCalculator's dtype; float32, mattersim's default, when no
    precision is requested."""
    if resolved.precision is None:
        return "float32"
    try:
        return _DTYPES[resolved.precision]
    except KeyError:
        raise ValueError(
            f"Unsupported precision for mattersim-v1: {resolved.precision!r}"
        ) from None
