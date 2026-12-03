from atomforge_core.env.env import EnvironmentSpec
from atomforge_core.env.factory import DependencySummary, EnvironmentFactory

from atomforge_mattersim.spec import MatterSim

# numpy is listed because ModelResult holds numpy arrays, ase because the
# executor calls MatterSimCalculator through ase.Atoms, and filelock because
# the plugin's checkpoint cache uses it; all are pinned so the versions are
# explicit.
TESTED_REQUIREMENTS = (
    "mattersim==1.2.5",
    "torch==2.15.0",
    "numpy==2.5.4",
    "ase==3.30.0",
    "filelock==4.3.2",
)
LATEST_REQUIREMENTS = (
    "mattersim>=1.2.5",
    "torch>=2.15.0",
    "numpy>=2.5.4",
    "ase>=3.30.0",
    "filelock>=4.3.2",
)

# The cap on latest: mattersim 1.2.5 has a Cython extension and publishes
# wheels for CPython 3.12 and 3.13 only, and only for macOS arm64 and Linux
# x86_64/i686 (elsewhere, e.g. macOS x86_64 or Linux aarch64, uv builds it
# from the sdist, which needs a C compiler). Python 3.14 would always need
# that build and is untested; lift the cap when a release ships cp314 wheels.
TESTED_PYTHON = "==3.12.*"
LATEST_PYTHON = ">=3.12,<3.14"

ENVIRONMENT_PROFILES = {
    "tested": EnvironmentSpec(
        name="mattersim", python=TESTED_PYTHON, requirements=TESTED_REQUIREMENTS
    ),
    "latest": EnvironmentSpec(
        name="mattersim", python=LATEST_PYTHON, requirements=LATEST_REQUIREMENTS
    ),
}


class MatterSimEnvironmentFactory(EnvironmentFactory[MatterSim]):
    dependency_summary = DependencySummary(
        possible_requirements=TESTED_REQUIREMENTS + LATEST_REQUIREMENTS,
        possible_python=(TESTED_PYTHON, LATEST_PYTHON),
    )

    def build(self, spec: MatterSim) -> EnvironmentSpec:
        return ENVIRONMENT_PROFILES[spec.environment_profile]
