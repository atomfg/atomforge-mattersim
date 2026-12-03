"""A local checkpoint whose keys do not match the model is refused.

mattersim loads state dicts with strict=False, which would leave such a model
with random parameters. The broken checkpoint is a copy of the published 1M
checkpoint with one parameter name changed (atom_embedding -> atom_embeddinX,
the same length, so the zip archive torch reads can be rewritten without
torch, which the host test process does not have).

    uv run pytest --atomforge-runtime tests/test_local_weights.py
"""

import zipfile
from pathlib import Path

import pytest
from atomforge_core.model.weights import LocalWeights
from atomforge_core.property import Property
from atomforge_core.resources.resource_models import ExecutionResources
from atomforge_core.structure import StructureData

from atomforge_mattersim import MatterSim
from atomforge_mattersim.cache import fetch_checkpoint
from atomforge_mattersim.definitions import CHECKPOINTS


def renamed_copy(source: Path, target: Path) -> int:
    """Copy a torch checkpoint, renaming atom_embedding in its pickle; the
    number of occurrences renamed."""
    renamed = 0
    with (
        zipfile.ZipFile(source) as zin,
        zipfile.ZipFile(target, "w", zipfile.ZIP_STORED) as zout,
    ):
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename.endswith("/data.pkl"):
                renamed += data.count(b"atom_embedding")
                data = data.replace(b"atom_embedding", b"atom_embeddinX")
            zout.writestr(item, data)
    return renamed


@pytest.mark.atomforge_runtime
def test_checkpoint_with_renamed_keys_is_refused(atomforge_backend, tmp_path):
    from atomforge_builtins.task.single_point import SinglePoint

    checkpoint = CHECKPOINTS["MatterSim-v1.0.0-1M"]
    source = fetch_checkpoint(checkpoint.url, checkpoint.sha256)
    broken = tmp_path / "renamed.pth"
    assert renamed_copy(source, broken) > 0

    spec = MatterSim(weights=LocalWeights(broken))
    structure = StructureData(
        positions=[[0.0, 0.0, 0.0], [1.4, 1.4, 1.4]],
        cell=[[2.8, 0.0, 0.0], [0.0, 2.8, 0.0], [0.0, 0.0, 2.8]],
        numbers=[26, 26],
        pbc=[True, True, True],
    )
    task = SinglePoint(structure=structure, properties=frozenset({Property.ENERGY}))
    cpu = ExecutionResources(accelerator="cpu", precision="f32", strict=True)
    with pytest.raises(Exception) as raised:
        atomforge_backend.execute(task, model=spec, exec_resources=cpu)
    message = str(raised.value)
    assert "does not match the MatterSim model" in message, message
    assert "atom_embeddinX" in message, message
