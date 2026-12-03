"""The check that a checkpoint's parameters fill the model.

mattersim loads a checkpoint's state dict with ``strict=False``, so a
checkpoint whose keys do not match the model (for example with the
``module.`` prefix of a model saved from DistributedDataParallel) would load
silently and leave the model with random parameters. The executor compares
the keys after loading. Plain Python, so it can be tested on the host.
"""

from collections.abc import Iterable

# A buffer M3Gnet computes in its constructor and does not save: the only key
# a strict load of the published checkpoints misses.
ALLOWED_MISSING = frozenset({"sbf.coef"})


def check_state_dict_keys(
    model_keys: Iterable[str], checkpoint_keys: Iterable[str], source: str
) -> None:
    """Raise ValueError unless the checkpoint has every key of the model
    (apart from ``ALLOWED_MISSING``) and no other."""
    model_keys, checkpoint_keys = set(model_keys), set(checkpoint_keys)
    missing = sorted(model_keys - checkpoint_keys - ALLOWED_MISSING)
    unexpected = sorted(checkpoint_keys - model_keys)
    if missing or unexpected:
        raise ValueError(
            f"the checkpoint {source} does not match the MatterSim model it "
            "describes, so its parameters would not be loaded: "
            f"{len(missing)} missing keys {missing[:5]}, "
            f"{len(unexpected)} unexpected keys {unexpected[:5]}"
        )
