from typing import Annotated, Literal
from warnings import warn

from atomforge_core.model.spec import ModelSpec, Variant
from atomforge_core.model.weights import LocalWeights
from pydantic import Field, model_validator

from atomforge_mattersim.definitions import model_kind

CheckpointName = Literal["MatterSim-v1.0.0-1M", "MatterSim-v1.0.0-5M"]


class MatterSim(ModelSpec):
    """A MatterSim v1 model: a published checkpoint, or a local one."""

    environment_profile: Literal["tested", "latest"] = "tested"
    kind: Literal["mattersim-v1"] = model_kind

    model: Annotated[CheckpointName | None, Variant] = Field(
        default="MatterSim-v1.0.0-1M",
        description=(
            "The published checkpoint, by its MatterSim name. The default is "
            "mattersim's own default, the 1M model; the 5M model is the more "
            "accurate one. None with local weights, whose checkpoint holds "
            "the whole model."
        ),
    )
    weights: LocalWeights | None = Field(
        default=None,
        description=(
            "A local MatterSim checkpoint (.pth, as written by mattersim's "
            "Potential.save, e.g. after fine-tuning). It replaces the "
            "published checkpoint."
        ),
    )

    @model_validator(mode="before")
    @classmethod
    def canonical_model(cls, data):
        """A local checkpoint holds the architecture and the parameters, so
        ``model`` has no effect with local weights: bring it to None, so that
        the spec has one canonical form."""
        if isinstance(data, dict) and data.get("weights") is not None:
            if data.get("model") is not None:
                warn(
                    f"model={data['model']!r} is ignored: the local weights "
                    "hold the whole model."
                )
            data = {**data, "model": None}
        return data

    @model_validator(mode="after")
    def check_model_or_weights(self):
        if self.model is None and self.weights is None:
            raise ValueError("Give a model, or local weights.")
        return self
