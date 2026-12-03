"""Values from mattersim itself, outside atomforge, for test_values.py.

For each checkpoint the plugin offers, loads it by name through mattersim's
own route (MatterSimCalculator(load_path=<name>), which downloads from the
repository's main branch into ~/.local/mattersim/pretrained_models, not the
plugin's pinned URL), evaluates fixed structures and writes energy, forces
and stress, the structures, the checkpoint hashes and the versions to
mattersim_values.json. Two calculators per checkpoint:

- "default": MatterSimCalculator with mattersim's defaults (float32, the
  graph built through PyG), what a user of mattersim gets;
- "float64": dtype="float64" with direct_graph=True, the plugin's f64 route.

Run with the tested pins, outside the plugin's environment:

    uv run --isolated --no-project --python 3.12 \
        --with mattersim==1.2.5 --with torch==2.15.0 \
        --with numpy==2.5.4 --with ase==3.30.0 \
        python tests/mattersim_values.py
"""

import hashlib
import json
import sys
import warnings
from importlib.metadata import version
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.build import bulk, fcc111, molecule

HERE = Path(__file__).parent
CHECKPOINTS = ["MatterSim-v1.0.0-1M", "MatterSim-v1.0.0-5M"]
DOWNLOADS = Path("~/.local/mattersim/pretrained_models").expanduser()


def structures() -> dict[str, Atoms]:
    rng = np.random.default_rng(7)
    si = bulk("Si", "diamond", a=5.43, cubic=True)
    si.positions += rng.normal(0, 0.05, si.positions.shape)
    mgo = bulk("MgO", "rocksalt", a=4.21, cubic=True)
    mgo.positions += rng.normal(0, 0.05, mgo.positions.shape)
    mgo.cell[0, 1] = 0.1  # a non-orthogonal cell
    water = molecule("H2O")
    water.center(vacuum=8.0)
    water.pbc = False
    slab = fcc111("Cu", (2, 2, 3), vacuum=6.0)
    slab.pbc = [True, True, False]
    slab.positions += rng.normal(0, 0.05, slab.positions.shape)
    return {"Si-rattled": si, "MgO-rattled": mgo, "H2O": water, "Cu111-slab": slab}


def evaluate(calc, atoms_by_name):
    out = {}
    for name, atoms in atoms_by_name.items():
        atoms = atoms.copy()
        atoms.calc = calc
        entry = {
            "energy": float(atoms.get_potential_energy()),
            "forces": atoms.get_forces().tolist(),
        }
        if atoms.pbc.all():
            entry["stress"] = atoms.get_stress().tolist()
        out[name] = entry
    return out


def main() -> None:
    warnings.simplefilter("ignore")
    from mattersim.forcefield.potential import MatterSimCalculator

    atoms_by_name = structures()
    result = {
        "versions": {p: version(p) for p in ("mattersim", "torch", "numpy", "ase")},
        "structures": {
            name: {
                "numbers": atoms.numbers.tolist(),
                "positions": atoms.positions.tolist(),
                "cell": atoms.cell.array.tolist(),
                "pbc": atoms.pbc.tolist(),
            }
            for name, atoms in atoms_by_name.items()
        },
        "checkpoints": {},
    }
    for name in CHECKPOINTS:
        print(name, file=sys.stderr)
        default = MatterSimCalculator(load_path=name, device="cpu")
        double = MatterSimCalculator(
            load_path=name, device="cpu", dtype="float64", direct_graph=True
        )
        # mattersim stores e.g. MatterSim-v1.0.0-1M as mattersim-v1.0.0-1M.pth.
        downloaded = DOWNLOADS / (name.replace("MatterSim", "mattersim") + ".pth")
        result["checkpoints"][name] = {
            "sha256": hashlib.sha256(downloaded.read_bytes()).hexdigest(),
            "default": evaluate(default, atoms_by_name),
            "float64": evaluate(double, atoms_by_name),
        }
    (HERE / "mattersim_values.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
