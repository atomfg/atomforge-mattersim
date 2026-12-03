"""atomforge's numbers against mattersim's own, computed outside atomforge by
mattersim_values.py, for both checkpoints. Also checks the pinned hashes
against the files mattersim downloaded by name.

    uv run pytest --atomforge-runtime tests/test_values.py
"""

import json
from pathlib import Path

import numpy as np
import pytest
from atomforge_core.property import Property
from atomforge_core.resources.resource_models import ExecutionResources
from atomforge_core.structure import StructureData

from atomforge_mattersim import MatterSim
from atomforge_mattersim.definitions import CHECKPOINTS

VALUES = json.loads((Path(__file__).parent / "mattersim_values.json").read_text())

# float32, and mattersim's default graph construction (through PyG, in
# float32) against the plugin's direct one: what remains is float32 rounding,
# measured at about 3e-7 eV/atom, 3e-6 eV/Å and 3e-8 eV/Å³.
F32 = {"energy_per_atom": 1e-5, "forces": 1e-4, "stress": 1e-6}
# The same route in float64 (dtype="float64", direct_graph=True): the same
# arithmetic, so only differences in summation order between machines remain.
F64 = {"energy_per_atom": 1e-10, "forces": 1e-9, "stress": 1e-10}


def cpu(precision: str) -> ExecutionResources:
    return ExecutionResources(accelerator="cpu", precision=precision, strict=True)


def single_point(backend, spec: MatterSim, name: str, precision: str):
    from atomforge_builtins.task.single_point import SinglePoint

    structure = StructureData(**VALUES["structures"][name])
    properties = {Property.ENERGY, Property.FORCES}
    if all(structure.pbc):
        properties.add(Property.STRESS)
    task = SinglePoint(structure=structure, properties=frozenset(properties))
    return backend.execute(task, model=spec, exec_resources=cpu(precision))


def voigt(stress) -> list[float]:
    s = np.asarray(stress)
    return [s[0, 0], s[1, 1], s[2, 2], s[1, 2], s[0, 2], s[0, 1]]


def assert_close(result, expected, tolerances):
    n_atoms = len(result.forces)
    deviation = abs(result.energy - expected["energy"]) / n_atoms
    assert deviation <= tolerances["energy_per_atom"]
    np.testing.assert_allclose(
        np.asarray(result.forces), expected["forces"], rtol=0, atol=tolerances["forces"]
    )
    if "stress" in expected:
        np.testing.assert_allclose(
            voigt(result.stress), expected["stress"], rtol=0, atol=tolerances["stress"]
        )


def test_pins_match_the_checkpoints_mattersim_downloads():
    assert set(VALUES["checkpoints"]) == set(CHECKPOINTS)
    for name, checkpoint in CHECKPOINTS.items():
        assert VALUES["checkpoints"][name]["sha256"] == checkpoint.sha256


@pytest.mark.atomforge_runtime
@pytest.mark.parametrize("structure", list(VALUES["structures"]))
@pytest.mark.parametrize("model", list(CHECKPOINTS))
def test_f32_matches_mattersims_default_calculator(atomforge_backend, model, structure):
    expected = VALUES["checkpoints"][model]["default"][structure]
    result = single_point(atomforge_backend, MatterSim(model=model), structure, "f32")
    assert_close(result, expected, F32)


@pytest.mark.atomforge_runtime
@pytest.mark.parametrize("structure", list(VALUES["structures"]))
@pytest.mark.parametrize("model", list(CHECKPOINTS))
def test_f64_matches_mattersim_in_float64(atomforge_backend, model, structure):
    values = VALUES["checkpoints"][model]
    result = single_point(atomforge_backend, MatterSim(model=model), structure, "f64")
    assert_close(result, values["float64"][structure], F64)
    # And the absolute energy of mattersim's default calculator, at float32
    # tolerances.
    assert_close(result, values["default"][structure], F32)


def float32_representable(values) -> bool:
    array = np.asarray(values, dtype=np.float64)
    return bool(np.all(array.astype(np.float32).astype(np.float64) == array))


@pytest.mark.atomforge_runtime
@pytest.mark.parametrize("model", list(CHECKPOINTS))
def test_each_precision_computes_in_its_dtype(atomforge_backend, model):
    """An f32 request computes in float32: mattersim returns float32 numbers,
    which the plugin widens to float64 exactly, so every value is a float32
    number. An f64 result has float64 digits beyond float32 (the chance that
    a float64 energy and all 24 force components are float32 numbers by
    accident is negligible). Unlike a comparison of values, this does not
    depend on how far apart the two precisions' results happen to be.
    (Stress is left out: mattersim scales it by ase.units.GPa in float64.)"""
    spec = MatterSim(model=model)
    f32 = single_point(atomforge_backend, spec, "Si-rattled", "f32")
    f64 = single_point(atomforge_backend, spec, "Si-rattled", "f64")
    assert float32_representable([f32.energy])
    assert float32_representable(f32.forces)
    assert not float32_representable([f64.energy])
    assert not float32_representable(f64.forces)


@pytest.mark.parametrize("model", list(CHECKPOINTS))
def test_thin_slab_distinguishes_open_from_periodic_z(model):
    """Cu111-thin is periodic in x and y only, in a cell short enough that
    its atoms are within the cutoff of their images across z: a z treated as
    periodic would give other numbers, far outside the value tolerances, so
    the value tests check that the open boundary is kept open."""
    values = VALUES["checkpoints"][model]
    assert VALUES["structures"]["Cu111-thin"]["pbc"] == [True, True, False]
    n_atoms = len(values["default"]["Cu111-thin"]["forces"])
    open_z = values["default"]["Cu111-thin"]["energy"]
    periodic_z = values["Cu111-thin-periodic-z"]
    assert abs(open_z - periodic_z) / n_atoms > 1000 * F32["energy_per_atom"]
