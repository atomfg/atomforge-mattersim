"""The atomforge-testing contracts for the mattersim-v1 kind.

    uv run pytest                            # wiring
    uv run pytest --atomforge-environment    # + the model environment resolves
    uv run pytest --atomforge-runtime        # + runs the model

The runtime contracts run both published checkpoints (MatterSim-v1.0.0-1M,
18 MB, and MatterSim-v1.0.0-5M, 91 MB), at f32 and f64 on the CPU.
"""

import shutil
from pathlib import Path

from atomforge_core.model.weights import LocalWeights
from atomforge_core.resources.resource_models import ExecutionResources
from atomforge_testing import ModelManifestCase, ModelPluginContract

from atomforge_mattersim.cache import fetch_checkpoint
from atomforge_mattersim.definitions import CHECKPOINTS
from atomforge_mattersim.manifest import mattersim_manifest

PYPROJECT = Path(__file__).resolve().parents[1] / "pyproject.toml"


def mattersim_spec(model_cls):
    return model_cls(model="MatterSim-v1.0.0-1M")


def mattersim_local_weights(spec, directory: Path) -> LocalWeights:
    # The variant's own published checkpoint, from the plugin's cache (urllib
    # and filelock only, so it runs in the test process).
    checkpoint = CHECKPOINTS[spec.model]
    path = directory / checkpoint.file_name
    shutil.copyfile(fetch_checkpoint(checkpoint.url, checkpoint.sha256), path)
    return LocalWeights(path)


class TestMatterSim(ModelPluginContract):
    manifest_case = ModelManifestCase(
        manifest=mattersim_manifest,
        entry_point_name="mattersim",
        entry_point_package="atomforge-mattersim",
        pyproject_path=PYPROJECT,
        expected_entry_point_target="atomforge_mattersim.manifest:mattersim_manifest",
        model_spec_factory=mattersim_spec,
        runtime_exec_resources=ExecutionResources(accelerator="cpu", precision="f32"),
        variants=tuple(CHECKPOINTS),
        local_weights_factory=mattersim_local_weights,
    )
