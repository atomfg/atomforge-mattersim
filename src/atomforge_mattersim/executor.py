from contextlib import contextmanager
from pathlib import Path

from atomforge_core.model.executor import ModelExecutor
from atomforge_core.model.result import ModelResult
from atomforge_core.property import Property
from atomforge_core.resources.resource_models import ResolvedResources
from atomforge_core.structure import StructureData
from atomforge_core.structure_support import UnsupportedStructureError

from atomforge_mattersim.cache import fetch_checkpoint
from atomforge_mattersim.checkpoint import check_state_dict_keys
from atomforge_mattersim.definitions import CHECKPOINTS, MATTERSIM_DOWNLOAD_DIR
from atomforge_mattersim.resources import calculator_dtype, torch_device
from atomforge_mattersim.spec import MatterSim

# ase's names for the properties, for Calculator.calculate.
_ASE_NAMES = {
    Property.ENERGY: "energy",
    Property.FORCES: "forces",
    Property.STRESS: "stress",
}


class MatterSimExecutor(ModelExecutor[MatterSim]):
    """Loads the checkpoint into mattersim's Potential and evaluates it with
    MatterSimCalculator. The checkpoint is the local weights (whose hash
    atomforge has checked); with the tested profile, the pinned file,
    downloaded and checked against its hash; with the latest profile, the
    newest file, through mattersim's own download by name."""

    def __init__(self, spec: MatterSim, resolved_resources: ResolvedResources) -> None:
        super().__init__(spec, resolved_resources)
        import torch
        from mattersim.forcefield.potential import MatterSimCalculator, Potential

        self._torch = torch
        device = torch_device(resolved_resources)
        # The optimizer, scheduler and EMA state in the checkpoint are for
        # training; inference uses the model's own parameters either way.
        potential = Potential.from_checkpoint(
            load_path=self._load_path(spec),
            device=device,
            load_training_state=False,
        )
        # mattersim loads with strict=False: check that every parameter came
        # from the checkpoint.
        path = self._loaded_file(spec)
        state = torch.load(path, map_location="cpu", weights_only=True)["model"]
        check_state_dict_keys(potential.model.state_dict(), state, str(path))
        del state
        self._max_z = int(potential.model.model_args["max_z"])
        # direct_graph builds the graph from tensors in the calculator's dtype.
        # mattersim's default path builds it in float32 and casts afterwards,
        # so a float64 model would see positions rounded to float32 (about
        # 3e-8 eV/atom of noise under a translation, measured).
        self._calc = MatterSimCalculator(
            potential=potential,
            device=device,
            dtype=calculator_dtype(resolved_resources),
            direct_graph=True,
        )

    @staticmethod
    def _load_path(spec: MatterSim) -> str:
        """What Potential.from_checkpoint loads: a file, or, with the latest
        profile, the checkpoint's name, which mattersim downloads from the
        repository's main branch on first use."""
        if spec.weights is not None:
            return str(spec.weights.path)
        if spec.environment_profile == "latest":
            return spec.model
        checkpoint = CHECKPOINTS[spec.model]
        return str(fetch_checkpoint(checkpoint.url, checkpoint.sha256))

    @staticmethod
    def _loaded_file(spec: MatterSim) -> Path:
        if spec.weights is not None:
            return spec.weights.path
        checkpoint = CHECKPOINTS[spec.model]
        if spec.environment_profile == "latest":
            return Path(MATTERSIM_DOWNLOAD_DIR).expanduser() / checkpoint.file_name
        return fetch_checkpoint(checkpoint.url, checkpoint.sha256)

    @contextmanager
    def _model_state(self):
        # Loading sets torch.backends.cuda.matmul.allow_tf32 = False
        # (Potential.__init__), the same state as the float32 matmul
        # precision "highest": strict float32. Set it around each compute so
        # that other sessions in the worker do not change it under this one.
        torch = self._torch
        matmul = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision("highest")
        try:
            yield
        finally:
            torch.set_float32_matmul_precision(matmul)

    def compute(
        self, structure: StructureData, properties: frozenset[Property]
    ) -> ModelResult:
        import numpy as np
        from ase import Atoms

        want_stress = Property.STRESS in properties
        if want_stress and not all(structure.pbc):
            raise ValueError(
                "stress needs a structure periodic in all three directions"
            )
        if any(structure.pbc) and abs(np.linalg.det(np.asarray(structure.cell))) < 1e-8:
            # mattersim's neighbour search fails with a NaN otherwise.
            raise ValueError(
                "mattersim needs a cell of nonzero volume for a structure "
                "with a periodic direction"
            )
        if self.spec.weights is not None and max(structure.numbers) > self._max_z:
            raise UnsupportedStructureError(
                f"the local checkpoint embeds atomic numbers up to {self._max_z}"
            )

        atoms = Atoms(**structure.to_ase_dict())
        calc = self._calc
        # Stress costs a derivative with respect to strain; skip it when not
        # requested (the energy and forces are the same either way).
        calc.compute_stress = want_stress
        names = [_ASE_NAMES[p] for p in properties if p in _ASE_NAMES]
        with self._model_state():
            calc.reset()
            calc.calculate(atoms, properties=names)
        results = calc.results

        energy = forces = stress = None
        if Property.ENERGY in properties:
            energy = float(results["energy"])
        if Property.FORCES in properties:
            forces = np.array(results["forces"], dtype=np.float64)
        if want_stress:
            # ase's Voigt order: xx, yy, zz, yz, xz, xy, in eV/Å³.
            s = results["stress"]
            stress = np.array(
                [
                    [s[0], s[5], s[4]],
                    [s[5], s[1], s[3]],
                    [s[4], s[3], s[2]],
                ],
                dtype=np.float64,
            )
        return ModelResult(energy=energy, forces=forces, stress=stress)
