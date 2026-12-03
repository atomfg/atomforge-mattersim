"""Host-side tests of the spec, the definitions and the resource translation."""

import pytest
from atomforge_core.model.weights import LocalWeights
from atomforge_core.resources.resource_models import ResolvedResources
from pydantic import ValidationError

from atomforge_mattersim import MatterSim
from atomforge_mattersim.checkpoint import check_state_dict_keys
from atomforge_mattersim.definitions import (
    CHECKPOINTS,
    ELEMENTS,
    REPOSITORY_COMMIT,
    MatterSimResourceCapabilities,
    mattersim_variant_info,
)
from atomforge_mattersim.resources import calculator_dtype, torch_device


def test_one_variant_per_published_checkpoint():
    names = [variant.variant_id for variant in MatterSim.variants()]
    assert names == [f"mattersim-v1/{name}" for name in CHECKPOINTS]


def test_default_is_mattersims_default_checkpoint():
    assert MatterSim().model == "MatterSim-v1.0.0-1M"


def test_every_variant_has_its_own_checkpoint():
    infos = [mattersim_variant_info(variant) for variant in MatterSim.variants()]
    assert len({info.checkpoint for info in infos}) == len(CHECKPOINTS)


def test_checkpoints_are_pinned_to_a_commit():
    for checkpoint in CHECKPOINTS.values():
        assert f"/{REPOSITORY_COMMIT}/" in checkpoint.url
        assert "/main/" not in checkpoint.url
        assert checkpoint.url.endswith(checkpoint.file_name)
        assert len(checkpoint.sha256) == 64
        int(checkpoint.sha256, 16)


def test_elements_are_hydrogen_to_plutonium():
    assert len(ELEMENTS) == 94
    assert {"H", "Pu"} <= ELEMENTS
    assert "Am" not in ELEMENTS


@pytest.fixture
def checkpoint(tmp_path):
    path = tmp_path / "model.pth"
    path.write_bytes(b"not a real checkpoint")
    return LocalWeights(path)


def test_local_weights_bring_model_to_none(checkpoint):
    spec = MatterSim(weights=checkpoint)
    assert spec.model is None
    assert spec.variant_id == f"mattersim-v1/default+local:{checkpoint.short_sha256}"
    assert mattersim_variant_info(spec).elements is None


def test_model_with_local_weights_is_ignored_with_a_warning(checkpoint):
    with pytest.warns(UserWarning, match="ignored"):
        spec = MatterSim(model="MatterSim-v1.0.0-5M", weights=checkpoint)
    assert spec.model is None


def test_neither_model_nor_weights_is_rejected():
    with pytest.raises(ValidationError, match="model, or local weights"):
        MatterSim(model=None)


@pytest.mark.parametrize(
    ("accelerator", "expected"), [("cpu", "cpu"), ("cuda", "cuda"), (None, "cpu")]
)
def test_torch_device(accelerator, expected):
    resolved = ResolvedResources(accelerator=accelerator, precision="f32")
    assert torch_device(resolved) == expected


@pytest.mark.parametrize(
    ("precision", "expected"),
    [("f32", "float32"), ("f64", "float64"), (None, "float32")],
)
def test_calculator_dtype(precision, expected):
    resolved = ResolvedResources(accelerator="cpu", precision=precision)
    assert calculator_dtype(resolved) == expected


def test_every_declared_capability_has_a_translation():
    for accelerator, precision in MatterSimResourceCapabilities.pairs():
        resolved = ResolvedResources(accelerator=accelerator, precision=precision)
        torch_device(resolved)
        calculator_dtype(resolved)


def test_undeclared_accelerator_is_rejected():
    with pytest.raises(ValueError, match="mps"):
        torch_device(ResolvedResources(accelerator="mps", precision="f32"))


def test_variant_info_names_the_weights_of_each_profile():
    tested = mattersim_variant_info(MatterSim(model="MatterSim-v1.0.0-5M"))
    latest = mattersim_variant_info(
        MatterSim(model="MatterSim-v1.0.0-5M", environment_profile="latest")
    )
    assert REPOSITORY_COMMIT in tested.checkpoint
    assert CHECKPOINTS["MatterSim-v1.0.0-5M"].sha256 in tested.checkpoint
    assert "/main/" in latest.checkpoint and "unpinned" in latest.checkpoint


MODEL_KEYS = ["sbf.coef", "atom_embedding.weight", "final.bias"]


def test_matching_checkpoint_keys_pass():
    check_state_dict_keys(MODEL_KEYS, ["atom_embedding.weight", "final.bias"], "x")


@pytest.mark.parametrize(
    "checkpoint_keys",
    [
        # Saved from DistributedDataParallel: every key prefixed.
        ["module.atom_embedding.weight", "module.final.bias"],
        # A parameter missing.
        ["atom_embedding.weight"],
        # An extra parameter.
        ["atom_embedding.weight", "final.bias", "extra.weight"],
    ],
)
def test_mismatched_checkpoint_keys_are_refused(checkpoint_keys):
    with pytest.raises(ValueError, match="does not match the MatterSim model"):
        check_state_dict_keys(MODEL_KEYS, checkpoint_keys, "x")
