# atomforge-mattersim

atomforge model plugin for the [MatterSim](https://github.com/microsoft/mattersim)
v1 interatomic potentials from Microsoft Research AI for Science.

```python
from atomforge_mattersim import MatterSim

MatterSim()                               # MatterSim-v1.0.0-1M
MatterSim(model="MatterSim-v1.0.0-5M")
```

Model kind: `mattersim-v1`.

Properties:

- energy
- forces
- stress (structures periodic in all three directions)

Resources:

- cpu: f32, f64
- cuda: f32, f64

## Spec

| Field | Role | Values |
|---|---|---|
| `model` | Variant | `MatterSim-v1.0.0-1M` (default), `MatterSim-v1.0.0-5M`; `None` with local weights |
| `weights` | local weights | a MatterSim checkpoint (`.pth`), e.g. a fine-tuned model |

`model` takes MatterSim's own checkpoint names;
the default is mattersim's default, the 1M model, and the 5M model is the more
accurate one. A local checkpoint holds the architecture and the parameters,
so with local weights `model` is `None` (a value given with weights is
ignored, with a warning).

## Checkpoints and the cache

With the `tested` profile (the default) the plugin downloads each checkpoint
from the MatterSim repository at a fixed commit, checks it against the sha256
pinned in `definitions.py`, and passes the file to mattersim. With the
`latest` profile it passes the checkpoint's name instead, so mattersim
downloads the newest file from the repository's `main` branch into
`~/.local/mattersim/pretrained_models`, without a hash check: a file
re-uploaded under the same name changes `latest` only. In both cases the
plugin checks after loading that the checkpoint's parameter names match the
model; mattersim itself loads with `strict=False`, which would leave a
mismatched checkpoint's parameters random. The plugin's cache is
`~/.atomforge/cache/mattersim/checkpoints/<sha256>.pth`, or
`$ATOMFORGE_MATTERSIM_CACHE_DIR`. Entries are written under a lock and renamed
into place, so parallel workers download once. Nothing is removed
automatically; delete the folder to clear it.

| Checkpoint | Size | Parameters |
|---|---|---|
| `MatterSim-v1.0.0-1M` | 18 MB | 0.89 M |
| `MatterSim-v1.0.0-5M` | 91 MB | 4.5 M |

## Run the tests

```bash
uv run pytest                            # wiring and host tests
uv run pytest --atomforge-environment    # + worker environments resolve
uv run pytest --atomforge-runtime        # + runs both checkpoints
```

The runtime tests download both checkpoints (109 MB in all).

## Model notes

The [model notes](https://github.com/atomfg/atomforge-mattersim/blob/main/model_notes.md)
give the evidence behind each declaration: the package and its pins, the
weights, training data, elements, periodicity, charge and spin, outputs,
physics, precision, resources, global state and files outside the
environment.

## Licences

This plugin is licensed under the Apache License 2.0 (see `LICENSE`). It does
not include the model's code or weights: the worker environment installs the
model's packages, and the plugin downloads the weights, each under its own
terms.

- Code and weights: [mattersim](https://github.com/microsoft/mattersim) is
  under the [MIT License](https://github.com/microsoft/mattersim/blob/main/LICENSE.txt),
  and the checkpoints are files in the same repository; the
  [model card](https://github.com/microsoft/mattersim/blob/main/MODEL_CARD.md)
  also declares MIT. The authors ask users of MatterSim v1.0.0 to cite the
  [MatterSim preprint](https://arxiv.org/abs/2405.04967).
