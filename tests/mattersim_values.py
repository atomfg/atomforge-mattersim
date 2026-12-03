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

"Cu111-thin" is a slab with an open z boundary in a cell short enough that
treating z as periodic changes the result; that energy is recorded as well.

Run with the tested pins, outside the plugin's environment:

    uv run --isolated --no-project --python 3.12 \
        --with mattersim==1.2.5 --with torch==2.15.0 \
        --with numpy==2.5.4 --with ase==3.30.0 \
        python tests/mattersim_values.py [--only NAME ...]

"Cu111-thin" was added with --only Cu111-thin, which leaves the existing
entries of the file as they are.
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
    return {
        "Si-rattled": si,
        "MgO-rattled": mgo,
        "H2O": water,
        "Cu111-slab": slab,
        "Cu111-thin": thin_slab(),
    }


def thin_slab() -> Atoms:
    """Cu(111), 3 layers (4.2 Å thick), periodic in x and y only, in a cell
    only 7 Å high: across the open z boundary the atoms are 2.8 Å from their
    images, inside the 5 Å cutoff, so treating z as periodic would change the
    numbers (by 0.12 eV/atom for the 1M model)."""
    thin = fcc111("Cu", (2, 2, 3), vacuum=None, periodic=False)
    thin.positions[:, 2] += 0.5
    thin.cell[2] = [0.0, 0.0, 7.0]
    thin.pbc = [True, True, False]
    rng = np.random.default_rng(11)
    thin.positions += rng.normal(0, 0.05, thin.positions.shape)
    return thin


def periodic_z(atoms: Atoms) -> Atoms:
    atoms = atoms.copy()
    atoms.pbc = True
    return atoms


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


def compute(names: list[str]) -> dict:
    """The values of the named structures, in the layout of the JSON file."""
    from mattersim.forcefield.potential import MatterSimCalculator

    atoms_by_name = {
        name: atoms for name, atoms in structures().items() if name in names
    }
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
        entry = {
            "sha256": hashlib.sha256(downloaded.read_bytes()).hexdigest(),
            "default": evaluate(default, atoms_by_name),
            "float64": evaluate(double, atoms_by_name),
        }
        if "Cu111-thin" in atoms_by_name:
            # The thin slab with z periodic, which test_values.py uses to
            # check that the slab distinguishes open from periodic z.
            entry["Cu111-thin-periodic-z"] = evaluate(
                default, {"Cu111-thin": periodic_z(atoms_by_name["Cu111-thin"])}
            )["Cu111-thin"]["energy"]
        result["checkpoints"][name] = entry
    return result


def merge(existing: dict, added: dict) -> dict:
    """``existing`` with the structures of ``added`` appended. Refuses other
    versions or checkpoints, so that every entry of the file comes from the
    same pins."""
    if added["versions"] != existing["versions"]:
        raise SystemExit(f"versions {added['versions']} != {existing['versions']}")
    merged = json.loads(json.dumps(existing))
    merged["structures"].update(added["structures"])
    for name, entry in added["checkpoints"].items():
        target = merged["checkpoints"][name]
        if entry["sha256"] != target["sha256"]:
            raise SystemExit(f"{name}: another checkpoint than the file's")
        for mode in ("default", "float64"):
            target[mode].update(entry[mode])
        if "Cu111-thin-periodic-z" in entry:
            target["Cu111-thin-periodic-z"] = entry["Cu111-thin-periodic-z"]
    return merged


def main() -> None:
    """Without arguments, computes every structure and rewrites the file.
    With ``--only NAME ...``, computes those structures and adds them to the
    existing file, leaving its other entries as they are. (mattersim's
    float32 forces and stress vary between processes by about 1e-6, so a
    full rewrite shifts the existing float32 values slightly.)"""
    warnings.simplefilter("ignore")
    path = HERE / "mattersim_values.json"
    arguments = sys.argv[1:]
    if arguments[:1] == ["--only"]:
        names = arguments[1:]
        unknown = set(names) - set(structures())
        if not names or unknown:
            raise SystemExit(f"name structures of {list(structures())}")
        result = merge(json.loads(path.read_text()), compute(names))
    elif arguments:
        raise SystemExit("usage: mattersim_values.py [--only NAME ...]")
    else:
        result = compute(list(structures()))
    path.write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
