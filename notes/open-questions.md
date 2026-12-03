# Open questions

- **CI index (settled).** The reusable workflow resolves worker environments
  with the CPU-only torch index first. That index mirrors `tqdm` only up to
  4.66.5, and mattersim needs `tqdm>=4.67` through `torch-sim-atomistic`, so
  with uv's default `first-index` strategy neither profile resolves. The
  plugin's workflow sets `index-strategy: unsafe-best-match`; a lock with the
  tested pins under that strategy still takes `torch 2.15.0+cpu` (and the
  `+cpu` torchvision and torchaudio) on Linux.
- **CUDA** is declared (f32, f64) but has not run.
- **MPS** is not declared, following mattersim's README, which warns of
  numerical instability on MPS. Whether the contracts pass on MPS at f32 has
  not been measured; if they do, the warning may concern something the
  contracts do not see (long MD runs, say).
- **Default variant.** The spec defaults to `MatterSim-v1.0.0-1M`, as
  mattersim does. Matbench Discovery evaluates the 5M model. Whether the
  atomforge default should follow the library or the more accurate model is
  a maintainer decision.
- **mattersim's other speed options** (`compile=True` for `torch.compile`,
  AOTInductor-compiled models via `mattersim.forcefield.aoti_compile`,
  `batch_converter`) are not exposed. They would be Settings, decided with a
  performance measurement.
- **torchaudio.** mattersim requires torchaudio, whose newest release (2.11.1)
  resolves next to torch 2.15. The plugin never imports it.
