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
- **Default variant (settled).** The spec defaults to `MatterSim-v1.0.0-1M`,
  as mattersim does, although Matbench Discovery evaluates the 5M model. The
  maintainer kept the library's default (2026-12-03).
- **mattersim's other speed options** (`compile=True` for `torch.compile`,
  AOTInductor-compiled models via `mattersim.forcefield.aoti_compile`,
  `batch_converter`) are not exposed. They would be Settings, decided with a
  performance measurement.
- **torchaudio.** mattersim requires torchaudio, whose newest release (2.11.1)
  resolves next to torch 2.15. The plugin never imports it.
- **Mixed-boundary value structure (pending).** The Cu(111) slab in
  `mattersim_values.py` has more vacuum than the 5 Å cutoff, so it cannot
  tell an open z boundary from a periodic one. A thin slab (3 layers in a
  7 Å cell, pbc [T, T, F]) separates them by 0.12 eV/atom (1M) and
  0.15 eV/atom (5M). Regenerating `mattersim_values.json` with it did not
  reproduce the existing float32 values of mattersim's default calculator
  exactly: energies and all float64 values were identical, but float32
  forces differed by up to 1.9e-6 eV/Å and stress by up to 5e-8 eV/Å³
  between the two runs (separate processes; within one process 20 repeated
  calls are bit-identical). Both are far inside the test tolerances. The
  values file was left unchanged until the maintainer decides between
  appending the new structure to the existing values and regenerating all.
- **latest at runtime.** atomforge-testing runs the runtime contracts with
  the `tested` profile only, so the `latest` route (mattersim's own download
  by name, unpinned) is resolved but not executed by the tests.
