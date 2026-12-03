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
- **Mixed-boundary value structure (settled).** The Cu(111) slab in
  `mattersim_values.py` has more vacuum than the 5 Å cutoff, so it cannot
  tell an open z boundary from a periodic one. "Cu111-thin" (3 layers in a
  7 Å cell, pbc [T, T, F]) separates them by 0.12 eV/atom (1M) and
  0.15 eV/atom (5M); `test_values.py` checks both that and atomforge's
  values on it. It was added with `mattersim_values.py --only Cu111-thin`,
  which leaves the existing entries of `mattersim_values.json` byte-identical,
  because a full regeneration does not reproduce them exactly: mattersim's
  float32 forces and stress vary from run to run (separate processes) by up
  to about 2e-6 eV/Å and 5e-8 eV/Å³, while 20 repeated calls within one
  process are bit-identical and energies and all float64 values were
  identical. A full regeneration therefore shifts the float32 values, well
  inside the test tolerances (1e-4 eV/Å, 1e-6 eV/Å³).
- **latest at runtime.** atomforge-testing runs the runtime contracts with
  the `tested` profile only, so the `latest` route (mattersim's own download
  by name, unpinned) is resolved but not executed by the tests.
