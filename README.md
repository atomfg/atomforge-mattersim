# atomforge model plugin template

A complete, working [atomforge](https://github.com/atomfg/atomforge) model plugin:
a Lennard-Jones potential written in PyTorch, with forces from autograd and support
for CPU and CUDA in single and double precision. Copy it and replace the model with
yours.

The comments in the code explain what each piece is for. For the concepts behind
them, see the docs:

- [Models](https://atomfg.github.io/atomforge/concepts/models/):
  specs, executors and manifests
- [Registries](https://atomfg.github.io/atomforge/concepts/registries/):
  how plugins are discovered
- [Testing a model plugin](https://atomfg.github.io/atomforge/development/plugin-testing/)
  and [how the plugin tests work](https://atomfg.github.io/atomforge/development/plugin-tests/)

## Layout

```
src/atomforge_mattersim/
├── spec.py          # user-facing settings (host)
├── definitions.py   # model kind, supported properties, resources, metadata (host)
├── environment.py   # the worker environment: the model's real dependencies (host)
├── resources.py     # atomforge resource names -> torch device and dtype
├── executor.py      # runs the model; the only module that imports torch (worker)
└── manifest.py      # ties the above together; target of the entry point
```

The host never installs torch. If a host-side module imports it, the tests fail.

A plugin can provide several models. Then give each model its own subpackage with
these modules, a manifest and an entry point per model, and put code they share at
the package root.

## Run the tests

```bash
uv run pytest                            # wiring
uv run pytest --atomforge-environment    # + the model environment resolves
uv run pytest --atomforge-runtime        # + runs the model
```

The options combine. Add `--atomforge-cuda` on a machine with an NVIDIA GPU,
`--atomforge-rocm` on one with an AMD GPU if your model declares `rocm`, and
`--atomforge-mps` on a Mac with Apple silicon if your model declares `mps`. Use `-m`
to select, e.g. `uv run pytest --atomforge-runtime -m atomforge_runtime` runs only
the tests that execute the model.

With `--atomforge-runtime`, the model's results are also compared with reference
values stored in `tests/test_contracts/` (one `.npz` file per structure). A missing
reference is recorded by the first run, which fails so that you commit the file;
after an intended change, `--force-regen` rewrites the references that differ.

## Make it yours

1. Rename the distribution (`pyproject.toml`), the package `atomforge_mattersim` and
   the model kind `torch-lj`. Update the entry point and the strings in
   `manifest.py` to match.
2. `[tool.uv.sources]` in `pyproject.toml` says where atomforge comes from. Keep
   it, point it at a newer atomforge commit, or at your own atomforge checkout.
3. Replace the spec fields, the requirements in `environment.py` and the model in
   `executor.py`. Export the spec from the package's `__init__.py`, so users can
   write `from atomforge_<name> import <Spec>`. Update the supported properties, resource capabilities and
   metadata in `definitions.py`.
4. Rewrite `resources.py` for your framework, and replace the reference values in
   `tests/test_torch_lj.py` with ones for your model.
5. Delete `tests/test_contracts/torch-lj-*.npz`, run
   `uv run pytest --atomforge-runtime` once to record your model's references,
   and commit them.
