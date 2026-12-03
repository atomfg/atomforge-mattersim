from atomforge_core.env.env import EnvironmentSpec
from atomforge_core.env.factory import DependencySummary, EnvironmentFactory

from atomforge_mattersim.spec import MatterSim

# numpy is listed because ModelResult holds numpy arrays, and ase because the
# executor calls MatterSimCalculator through ase.Atoms; both are pinned so the
# versions are explicit. filelock (a dependency of torch) guards the cache.
TESTED_REQUIREMENTS = (
    "mattersim==1.2.5",
    "torch==2.15.0",
    "numpy==2.5.4",
    "ase==3.30.0",
)
LATEST_REQUIREMENTS = (
    "mattersim>=1.2.5",
    "torch>=2.15.0",
    "numpy>=2.5.4",
    "ase>=3.30.0",
)

# The cap on latest: mattersim 1.2.5 publishes wheels for CPython 3.12 and
# 3.13 only (it has a Cython extension); lift it when a release adds cp314.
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
