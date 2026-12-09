# atomforge-mattersim: model notes

What the plugin's declarations rest on, with the evidence for each. The
user-facing summary is in the [README](README.md).

- **Package.** [`mattersim`](https://pypi.org/project/mattersim/) 1.2.5
  (MIT), with torch 2.15.0 and Python 3.12 in `tested`. mattersim has a
  Cython extension and publishes wheels for CPython 3.12 and 3.13 only, and
  only for macOS arm64 and Linux x86_64 (and i686); on other platforms, such
  as macOS x86_64 or Linux aarch64, uv builds it from the sdist, which needs
  a C compiler. `latest` is capped below 3.14, where every platform would
  need that build, untested. It pulls in a large dependency tree
  (pymatgen, phonopy, phono3py, atomate2, torch-geometric, torch-sim,
  torchvision, torchaudio, wandb, Azure clients); all have wheels.
- **Weights.** mattersim 1.2.5 knows two checkpoints by name,
  `MatterSim-v1.0.0-1M` and `MatterSim-v1.0.0-5M`
  ([README](https://github.com/microsoft/mattersim#pre-trained-models)), and
  downloads them from the repository's `main` branch into
  `~/.local/mattersim/pretrained_models`. For `tested` the plugin downloads
  them itself from commit
  [`5cc5ea9`](https://github.com/microsoft/mattersim/tree/5cc5ea92534d7141939225a84fd098ee56083458/pretrained_models),
  the last that changed them, and loads them with
  `Potential.from_checkpoint(load_path=<file>)`; for `latest` it uses
  mattersim's own download (the README's "Checkpoints and the cache"), unpinned. `test_values.py` checks the
  pins against the files mattersim downloads from `main`. The 5M file is the `checkpoint_url` of
  `mattersim-v1-5m` on Matbench Discovery. mattersim loads the state dict with
  `strict=False`; the only key that a strict load misses is `sbf.coef`, a
  buffer the model computes in its constructor, so every learned parameter is
  loaded. The plugin compares the keys after every load and refuses any
  other mismatch (for example the `module.` prefix of a checkpoint saved
  from DistributedDataParallel).
- **Training data.** From the
  [model card](https://github.com/microsoft/mattersim/blob/main/MODEL_CARD.md):
  3M (1M model) and 6M (5M model) structures generated with the workflows of
  the [MatterSim paper](https://arxiv.org/abs/2405.04967), labelled with
  PBE. The model card describes the models as meant for bulk materials;
  surfaces, interfaces and long-range interactions are outside that scope.
- **Elements.** Both checkpoints embed atomic numbers up to 94 (`max_z`), so
  H to Pu, declared per variant. A heavier element fails inside mattersim. A
  local checkpoint's own `max_z` is checked by the executor after loading.
- **Periodicity.** Periodic, isolated and mixed boundary conditions all run.
  For a structure with no periodic direction mattersim builds a cubic box
  25 Å larger than the structure (five times the 5 Å cutoff), so there is no
  interaction with periodic images. A structure with a periodic direction
  needs a cell of nonzero volume (the plugin raises a clear error otherwise).
  Stress for a structure that is not periodic in all three directions is an
  error.
- **Charge and spin.** Not read; a charged or non-singlet structure is
  rejected by atomforge.
- **Outputs.** `MatterSimCalculator` returns energy (eV), forces (eV/Å) and
  stress (eV/Å³, ase's sign convention, in ase's Voigt order, converted to
  3×3). It computes the stress in GPa and converts it with `ase.units.GPa`.
- **Physics.** Forces and stress are derivatives of the predicted energy with
  respect to positions and a strain (`Potential.forward`), so forces are
  conservative. The architecture is M3GNet
  ([Chen and Ong 2022](https://doi.org/10.1038/s43588-022-00349-3)), built
  from interatomic distances and three-body angles, so the energy is
  invariant to rotation and translation by construction.
- **Precision.** `MatterSimCalculator(dtype=...)` runs float32 (mattersim's
  default) or float64. The plugin passes `direct_graph=True`, mattersim's
  option to build the graph from tensors in the model's dtype: the default
  path builds it in float32 and casts afterwards, so a float64 model would
  see positions rounded to float32 (measured: 3e-8 eV/atom change under a
  translation in float64, against 6e-16 with the direct graph). In float32
  the two paths agree to float32 rounding (3e-7 eV/atom, 3e-6 eV/Å), and
  `test_values.py` compares the plugin with mattersim's default calculator.
- **Resources.** CPU and CUDA, each at f32 and f64. CUDA is plain torch in
  mattersim and is declared before the plugin has run on an NVIDIA GPU. MPS
  is not declared: mattersim's README warns of numerical instability on MPS
  and recommends the CPU on Macs. ROCm is not declared (not run).
- **Global state.** Loading a model sets
  `torch.backends.cuda.matmul.allow_tf32 = False` (`Potential.__init__`),
  which is strict float32. The executor sets the float32 matmul precision to
  `highest` around each compute and restores it afterwards. Loading does not
  change torch's default dtype.
- **Files outside the environment.** The plugin's cache (the README's "Checkpoints and the cache"), and
  `~/.local/mattersim/pretrained_models`: mattersim creates that folder on
  every load, even of a file elsewhere, and with the `latest` profile it
  downloads the checkpoints there. The tests' `mattersim_values.py` also uses
  mattersim's own download.
