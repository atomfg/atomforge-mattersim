"""Host-side facts about the MatterSim v1 models: the published checkpoints
with their pinned URLs and hashes, and what the plugin declares about them.
Imports nothing heavy, so it can be tested without the model's packages."""

from dataclasses import dataclass

from atomforge_core.elements import SYMBOLS
from atomforge_core.model.metadata import ModelMetadata, Reference, VariantInfo
from atomforge_core.property import Property
from atomforge_core.resources.resource_caps import ResourceCapabilities

model_kind = "mattersim-v1"


@dataclass(frozen=True)
class Checkpoint:
    """A checkpoint in the ``pretrained_models`` folder of the MatterSim
    repository. ``url`` points at a fixed commit, not at ``main`` (where
    mattersim's own download goes), and ``sha256`` is the hash of that file,
    recorded when the plugin was written. The tested profile loads this
    file."""

    file_name: str
    url: str
    sha256: str
    size: int  # bytes
    parameters: int
    training_structures: str


# The last commit that changed pretrained_models/ (checked 2026-12-03): it
# moved both files there, unchanged since then.
REPOSITORY_COMMIT = "5cc5ea92534d7141939225a84fd098ee56083458"
_RAW = (
    "https://raw.githubusercontent.com/microsoft/mattersim/"
    f"{REPOSITORY_COMMIT}/pretrained_models"
)

# Where mattersim itself downloads a checkpoint given by name (the latest
# profile), from the repository's main branch. mattersim creates the folder on
# every load, even of a file elsewhere.
MATTERSIM_DOWNLOAD_DIR = "~/.local/mattersim/pretrained_models"
MAIN_URL = (
    "https://raw.githubusercontent.com/microsoft/mattersim/main/pretrained_models"
)

# The two checkpoints that mattersim 1.2.5 knows by name. Parameter counts
# from the loaded models; training set sizes from the model card.
CHECKPOINTS: dict[str, Checkpoint] = {
    "MatterSim-v1.0.0-1M": Checkpoint(
        file_name="mattersim-v1.0.0-1M.pth",
        url=f"{_RAW}/mattersim-v1.0.0-1M.pth",
        sha256="28b0b0b0f13efefee06b47ea4c9105a26bd3e2c8396da193430da96b3b49a8be",
        size=17932943,
        parameters=890034,
        training_structures="3M",
    ),
    "MatterSim-v1.0.0-5M": Checkpoint(
        file_name="mattersim-v1.0.0-5M.pth",
        url=f"{_RAW}/mattersim-v1.0.0-5M.pth",
        sha256="e3df9fa708725e3d453140646c7d1838324b347a3d1214cf1440522146f872b5",
        size=91176875,
        parameters=4548930,
        training_structures="6M",
    ),
}

# Both checkpoints store max_z = 94: the atom embedding has 95 rows, indexed
# by atomic number, so Z > 94 cannot be embedded (mattersim fails with "Class
# values must be smaller than num_classes"). H to Pu.
MAX_Z = 94
ELEMENTS = frozenset(SYMBOLS[1 : MAX_Z + 1])

# The energy is the model's output; forces and stress are its derivatives with
# respect to positions and strain (mattersim's Potential.forward), returned by
# MatterSimCalculator.
MatterSimSupportedProperties = frozenset(
    {Property.ENERGY, Property.FORCES, Property.STRESS}
)

# MatterSimCalculator runs float32 or float64 (its dtype argument) on any torch
# device. MPS is left out: mattersim's README warns of numerical instability
# on MPS and recommends the CPU on Macs. CUDA is plain torch here, declared
# before the plugin has run on an NVIDIA GPU.
MatterSimResourceCapabilities = ResourceCapabilities(
    accelerator=["cpu", "cuda"],
    precision={"cpu": ["f32", "f64"], "cuda": ["f32", "f64"]},
)

MatterSimMetadata = ModelMetadata(
    id=model_kind,
    name="MatterSim v1",
    method_family="mlip",
    implementation="mattersim",
    description=(
        "MatterSim v1 universal interatomic potentials (M3GNet architecture) "
        "from Microsoft Research AI for Science."
    ),
    references=(
        Reference(
            label="MatterSim repository",
            url="https://github.com/microsoft/mattersim",
            kind="repo",
        ),
        Reference(
            label="Documentation",
            url="https://microsoft.github.io/mattersim/",
            kind="docs",
        ),
        Reference(
            label="MatterSim",
            url="https://doi.org/10.48550/arXiv.2405.04967",
            kind="paper",
        ),
        Reference(
            label="M3GNet",
            url="https://doi.org/10.1038/s43588-022-00349-3",
            kind="paper",
        ),
    ),
)


def mattersim_variant_info(spec) -> VariantInfo:
    """Declared facts about each variant. Local weights (``model=None``) are
    the user's own checkpoint, about which nothing is known in advance; their
    element limit is checked by the executor after loading. The tested
    profile loads the pinned file; the latest profile loads the newest file
    from the main branch, through mattersim's own download, unverified."""
    if spec.model is None:
        return VariantInfo(description="A local MatterSim checkpoint (.pth).")
    checkpoint = CHECKPOINTS[spec.model]
    if spec.environment_profile == "latest":
        source = (
            f"{MAIN_URL}/{checkpoint.file_name} (newest file, unpinned; "
            "downloaded by mattersim)"
        )
    else:
        source = f"{checkpoint.url} (sha256 {checkpoint.sha256})"
    return VariantInfo(
        description=f"{spec.model}, M3GNet architecture.",
        training_data=(
            f"MatterSim training set ({checkpoint.training_structures} structures)",
        ),
        level_of_theory="PBE",
        checkpoint=source,
        parameters=checkpoint.parameters,
        elements=ELEMENTS,
    )
