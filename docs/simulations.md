# Packaged Simulations

<em>k</em>UPS ships with several ready-to-use simulation applications as CLI tools. Each is a thin layer built on the core primitives (propagators, potentials, lenses, tables) and serves as both a useful tool and a reference implementation. All commands take a YAML configuration file via and use [nanoargs](https://github.com/cusp-ai-oss/nanoargs) for argument parsing, so any configuration value can also be overridden from the command line. Example configurations are provided in the [`examples/`](https://github.com/cusp-ai-oss/kups/tree/main/examples) directory and should be run from there.

## Units in Configuration Files

Every dimensioned setting is written as `"<number> <unit>"`, and the unit always comes from the file:

```yaml
temperature: "298.15 K"
time_step: "2.0 fs"
force_tolerance: "0.001 eV/angstrom"
compressibility: "4.5e-5 1/Pa"
```

- Any unit of the setting's dimension is accepted: `"1 bar"` and `"100000 Pa"` are the same pressure. Unit names come from [`kups.core.units.catalog`][kups.core.units.catalog] (`angstrom`, `nm`, `fs`, `eV`, `kcal`, `mol`, `K`, `Pa`, `bar`, ...), take an SI prefix (`keV`, `MPa`), and combine with `*`, `/` and `^` (`eV/angstrom^2`, `kJ/mol`).
- An array is a one-entry mapping from a unit to its numbers: `center: {angstrom: [0.0, 0.0, 0.0]}`.
- A bare number is rejected, zero included: write `"0.0 Pa"`, not `0`. A unit of the wrong dimension is rejected too.
- The configuration echoed at startup shows each value in its dimension's display unit (Å, eV, K, fs, Pa, ...), whatever unit the file used.

Optimizer settings under `run.optimizer` of `kups_relax` are the exception: they are bare numbers in the base units Å and eV.

## Molecular Dynamics

Run molecular dynamics trajectories in the NVE, NVT, or NPT ensemble with `kups_md`. The force field is selected by the `potential.backend` field:

| `potential.backend` | Force Field | Description |
|---------------------|-------------|-------------|
| `lj` | Lennard-Jones | Classical pair potential with configurable mixing rules |
| `lj_ewald` | Lennard-Jones and Coulomb | Adds the Coulomb interactions of the input charges, with the reciprocal sum on a particle mesh (`reciprocal: pme`) or over k-vectors (`ewald`) |
| `tojax` | MACE, UMA, ORB | Machine-learned interatomic potentials loaded via [Tojax](https://github.com/cusp-ai-oss/tojax) |
| `mace`, `uma` | MACE, UMA | Native PyTorch MLFFs bridged into JAX (see [Direct PyTorch Bridge](#direct-pytorch-bridge)) |

```sh
cd examples
kups_md md_lj_argon_nvt.yaml
kups_md md_lj_argon_nve.yaml
kups_md md_lj_ewald_nacl.yaml
kups_md md_mace.yaml
kups_md md_orb.yaml
```

**Ensembles and integrators:**

- **NVE** — velocity Verlet. Constant energy, useful for validating energy conservation.
- **NVT** — Langevin thermostat (BAOAB splitting) or canonical sampling via velocity rescaling (CSVR). Constant temperature.
- **NPT** — CSVR thermostat with stochastic cell rescaling barostat (`csvr_npt_euler` or `csvr_npt`), or fully-flexible-cell BAOAB NPT Langevin (`baoab_npt_langevin`, Gao–Fang–Wang JCP 2016). Constant temperature and pressure. Use `csvr_npt_euler` for production runs: it evaluates forces once per step and suits barostats that are slow against the time step (a `pressure_coupling_time` of many time steps). `csvr_npt` is the time-reversible reference: it evaluates forces again after the barostat rescales the cell, two force evaluations per step.

All integrators are built from the same composable propagator primitives described in the Propagators tutorial.

## Geometry Optimization

Relax atomic positions (and optionally lattice vectors) to a local energy minimum with `kups_relax`. The force field is selected by the `potential.backend` field:

| `potential.backend` | Force Field | Description |
|---------------------|-------------|-------------|
| `lj` | Lennard-Jones | Classical relaxation |
| `tojax` | MACE, UMA, ORB | Machine-learned force field relaxation via JAX-exported models ([Tojax](https://github.com/cusp-ai-oss/tojax)) |
| `mace`, `uma` | MACE, UMA | Native PyTorch MLFFs (MACE checkpoints, Meta's UMA via [fairchem-core](https://github.com/facebookresearch/fairchem)) bridged into JAX |

```sh
cd examples
kups_relax relax_mace.yaml
kups_relax relax_orb.yaml
kups_relax relax_torch_mace.yaml   # native MACE .model checkpoint
kups_relax relax_torch_uma.yaml    # native UMA .pt checkpoint (fairchem)
```

`inp_files` may list several structures with the same periodicity. They all relax at once, or `run.batch_size` at a time: the next one starts as soon as one converges or reaches `run.max_steps`.

The HDF5 file has one record per step; [`StreamingRelaxStepData`][kups.application.relaxation.streaming.StreamingRelaxStepData] describes its fields. Energies and forces belong to the previous record's geometry, except in a structure's last record. [`analyze_streaming_relax_file`][kups.application.relaxation.analysis.analyze_streaming_relax_file] returns the result of every structure that finished.

**Optimizers:**

- **FIRE** — fast inertial relaxation engine. Adaptive timestep, robust for rough energy landscapes.
- **L-BFGS** — limited-memory quasi-Newton method. Fast convergence near the minimum.
- Stateless **Optax** transforms (`scale`, `sgd`, ...) chain with them. Transforms that keep state, such as `scale_by_adam`, are rejected: their state cannot be reset when a slot changes structure.

### Streaming batches as a library

`kups_relax` calls
[`run_streaming_relax`][kups.application.relaxation.streaming.run_streaming_relax],
which takes all structures up front. The parts below it serve applications
that bring their own input queue and output.

Streaming relaxation keeps a fixed number of *slots* on the device, one
structure per slot, and refills a slot from the host once its structure has
converged or used its step budget.
[`kups.core.stream`][kups.core.stream] holds the parts that do not depend on
relaxation: [`reserve_slots`][kups.core.stream.reserve_slots] reserves a fixed
number of particle rows per slot,
[`slot_rows_lens`][kups.core.stream.slot_rows_lens] reads and writes those
rows, and [`RefillGate`][kups.core.stream.RefillGate] asks the host for new
structures through a failing runtime assertion.

[`make_streaming_relax_propagator`][kups.application.relaxation.streaming.make_streaming_relax_propagator]
returns the numerical step, the optimizer initializer and the per-slot
optimizer reset;
[`make_streaming_relax_state`][kups.application.relaxation.streaming.make_streaming_relax_state]
creates idle slots that request their first refill. The application supplies
the refill callback: it reads finished slots through
[`slot_payload_lens`][kups.application.relaxation.streaming.slot_payload_lens],
packs new structures with
[`payload_from_structures`][kups.application.relaxation.streaming.payload_from_structures]
(or takes [`idle_payload`][kups.application.relaxation.streaming.idle_payload]
rows, ordinal `-1`, once the input is exhausted) and passes one payload row per
slot to [`replace_slots`][kups.application.relaxation.streaming.replace_slots].
That installs the requested rows, resets their optimizer state and clears their
requests, leaving the other slots as they are. Jobs share periodicity, dtypes
and the species vocabulary; packing promotes lower-triangular cells to a common
triclinic frame.

The optimizer must be [`Resettable`][kups.relaxation.optimizer.Resettable], so
that a refill reinitializes only the refilled slots. Every native transform is;
chain them with
[`resettable_chain`][kups.relaxation.optimizer.resettable_chain] and wrap
stateless Optax transforms in
[`Stateless`][kups.relaxation.optimizer.Stateless], as in
`resettable_chain(ScaleByAseLbfgs(), MaxStepSize(0.2), Stateless(optax.scale(-1.0)))`.
A custom optimizer subclasses `Resettable` and declares all of its per-system
state in `reset_layout`; state shared between systems cannot be reset per slot.

One host cycle services pending refills, then runs a bounded block of steps:

```python
import jax
import jax.numpy as jnp
from jax import Array

from kups.application.relaxation.streaming import StreamingRelaxState
from kups.application.utils.propagate import make_cycle_function
from kups.core.propagator import LoopPropagator, SequentialPropagator, propagate_and_fix
from kups.core.stream import RefillGate

# numerical_step comes from make_streaming_relax_propagator, state from
# make_streaming_relax_state; refill(state, requested) is the application's
# input/output adapter.
def repetitions[OptState](state: StreamingRelaxState[OptState]) -> Array:
    # No steps while a refill is pending or once every slot is idle.
    run = ~state.finished.data.any() & (state.ordinal >= 0).any()
    return jnp.where(run, 8, 0)

cycle = make_cycle_function(SequentialPropagator((
    RefillGate(lambda state: state.finished, refill),
    LoopPropagator(numerical_step, repetitions),
)))

# The stream ends once a refill has left every slot idle.
while state.finished.data.any() or (state.ordinal >= 0).any():
    key, subkey = jax.random.split(key)
    state = propagate_and_fix(cycle, subkey, state)
```

The block size (8 here) trades refill latency against dispatch overhead, since
finished slots wait for the block to end; measure it and the slot count on the
intended workload. Collect per-job results in the refill callback, keyed by
their `ordinal`. JIT a closure around `replace_slots` with
`kups.core.utils.jax.jit`, which validates tables and indices when tracing
instead of on every call.

The cycle donates its state, so copy results out (for example with
`jax.device_get`) instead of keeping references to state arrays. A non-finite
gradient in an occupied slot fails a runtime assertion that has no fix:
`propagate_and_fix` raises, and the jobs still in flight are lost with the
donated state. Screen structures before packing them (coincident atoms give
non-finite gradients), and bound the step of strongly distorted ones, for
example with `MaxStepSize`.

The [streaming integration test](https://github.com/cusp-ai-oss/kUPS/blob/main/test/application/test_relax_streaming.py)
shows a complete source, collector and refill callback.

## Grand-Canonical Monte Carlo (GCMC)

Simulate adsorption of rigid molecules in a host framework at constant chemical potential, volume, and temperature (μVT ensemble).

| Command | Force Field | Description |
|---------|-------------|-------------|
| `kups_mcmc_rigid` | Lennard-Jones + Ewald | Rigid-body GCMC for gas adsorption in porous materials |

```sh
cd examples
kups_mcmc_rigid mcmc_rigid.yaml
```

**Monte Carlo moves:**

- **Translation** — displace a molecule by a random vector.
- **Rotation** — rotate a molecule about its center of mass.
- **Reinsertion** — delete a molecule and reinsert it at a random position and orientation.
- **Exchange** — insert or delete a molecule based on the chemical potential (fugacity computed via the Peng-Robinson equation of state).

Move probabilities and step sizes are configurable. The simulation supports multiple adsorbate species (CO₂, CH₄, H₂O, N₂, etc.) with pre-defined molecular geometries.

## Widom Test-Particle Insertion

Compute the excess chemical potential, Henry coefficient, and isosteric heat of adsorption for a rigid adsorbate in a host framework. Ghost insertions accumulate Boltzmann factors $\exp(-\beta\Delta U)$ alongside an optional NVT displacement chain over real adsorbates.

| Command | Force Field | Description |
|---------|-------------|-------------|
| `kups_mcmc_widom` | Lennard-Jones + Ewald | Widom ghost insertion for $\mu^\mathrm{ex}$, $K_H$, $q_\mathrm{st}$ |

```sh
cd examples
kups_mcmc_widom mcmc_widom.yaml
```

Per-cycle [`WidomStatistics`][kups.mcmc.widom.WidomStatistics] snapshots are written to the HDF5 output file. [`analyze_widom_file`][kups.application.mcmc.analysis.analyze_widom_file] reduces them post-hoc into block-averaged $\mu^\mathrm{ex}$, $K_H$, and $q_\mathrm{st}$ with standard errors (Vlugt 2008 eq. 16, $N=0$).

## Flat-Histogram (TMMC) Adsorption

Compute full adsorption isotherms, isosteric heats, and working capacities from a *single* simulation temperature using transition-matrix Monte Carlo (Witman, Mahynski & Smit 2018). The entry point fans out $N_\mathrm{max} + 1$ parallel NVT systems — one per macrostate $N = 0, \ldots, N_\mathrm{max}$ — over a shared host framework; ghost insertion/deletion probes accumulate the TMMC collection matrix and per-macrostate energy moments.

| Command | Force Field | Description |
|---------|-------------|-------------|
| `kups_mcmc_tmmc` | Lennard-Jones + Ewald | Flat-histogram NVT+W for isotherms and $q_\mathrm{st}$ over a $(T, P)$ range |

```sh
cd examples
kups_mcmc_tmmc mcmc_tmmc.yaml
```

Per-cycle accumulator snapshots are written to the HDF5 output file. Post-processing with [`TMMCSummary`][kups.mcmc.flat_histogram.TMMCSummary] reconstructs $\ln Q_c(N, V, \beta)$ from the C-matrix, Taylor-extrapolates it in $\beta$ using the collected energy cumulants, and evaluates isotherms and isosteric heats at arbitrary $(T, P)$. The isosteric heat is a forward-mode [`jax.jacfwd`][jax.jacfwd] through the loading function — including the Peng-Robinson equation of state — with no finite-difference hyperparameter.

All macrostates share one displacement loop, and each move displaces one molecule per system. With a fixed `num_displacements_per_cycle`, macrostate $N$ therefore gets $1/N$ of the moves per molecule, which under-samples the dense macrostates of a condensing adsorbate such as water. The loop therefore runs `max(num_displacements_per_cycle, ceil(displacements_per_molecule * n_max))` moves per cycle, so every macrostate gets at least `displacements_per_molecule` moves per molecule (default 10). Set it to 0 to use the fixed count only.

# Machine-learning Force Fields

CuspAI publishes JAX exports of MACE and Orb on the Hugging Face Hub — one repository per model so each retains its upstream license:

| Model | Hugging Face repository | License |
|-------|-------------------------|---------|
| [MACE](https://github.com/ACEsuit/mace-foundations) | [CuspAI/kUPS-mace-jax](https://huggingface.co/CuspAI/kUPS-mace-jax) | MIT |
| [MatterSim](https://github.com/microsoft/mattersim) | [CuspAI/kUPS-mattersim-jax](https://huggingface.co/CuspAI/kUPS-mattersim-jax) | MIT |
| [Orb](https://github.com/orbital-materials/orb-models) | [CuspAI/kUPS-orb-jax](https://huggingface.co/CuspAI/kUPS-orb-jax) | Apache 2.0 |

These are re-exports (via [Tojax](https://github.com/cusp-ai-oss/tojax)), not retrainings — weights and architectures are unchanged from upstream.

> Meta's [UMA](https://huggingface.co/facebook/UMA) model is not redistributed by CuspAI. Two routes to run it with <em>k</em>UPS: (1) download the PyTorch checkpoint from Hugging Face and run it natively via [`kups_relax`](#direct-pytorch-bridge) (`potential.backend: uma`); or (2) port it to JAX using [Tojax](https://github.com/cusp-ai-oss/tojax) following the instructions [here](notebooks/potentials.md#tojax-machine-learned-force-fields) and run via `kups_relax` (`potential.backend: tojax`).

Any `potential.model_path:` field accepts either an `hf://<owner>/<repo>/<filename>` URI (fetched via `huggingface_hub.hf_hub_download` and cached on first use) or a local filesystem path to a Tojax-exported `.zip`:

```yaml
potential:
  backend: tojax
  # Remote (HF Hub, requires pip install kups[hf])
  model_path: hf://CuspAI/kUPS-mace-jax/mace-mpa-0-medium_32.zip
  # ...or local (anything readable by TojaxedMliap.from_zip_file)
  # model_path: ./my_model.zip
```

The `hf://` scheme requires the optional `huggingface_hub` dependency: `pip install kups[hf]`. Local paths work without it.

## Direct PyTorch Bridge

The `mace` and `uma` backends (for both `kups_relax` and `kups_md`) load native PyTorch MLFF checkpoints (no Tojax conversion) and run them from JAX via a [DLPack-based bridge](https://pytorch.org/docs/stable/dlpack.html). Functionality across the two paths is identical (forces, stress, optimisation, HDF5 trajectory output) — the differences are about *how* the model is plumbed in.

**Pros**

- **No JAX-traceability requirement.** Any `torch.nn.Module` plugs in as-is: you write one adapter forward that consumes the universal [`AtomGraphInput`][kups.potential.mliap.torch.interface.AtomGraphInput] dict and you're done. The model never has to be expressible in pure JAX ops or jaxprs.
- **Run upstream checkpoints unmodified** (MACE `.model`, UMA `.pt`) — no export step, no risk of conversion drift, easy to diff against the reference implementation.
- **Full upstream feature surface** — every inference toggle the original library exposes is still accessible. For UMA that means tunable [`InferenceSettings`](https://github.com/facebookresearch/fairchem) and all five dataset heads (`omat`/`omol`/`oc20`/`odac`/`omc`) selected per-call, without re-exporting one zip per head.
- **Custom CUDA kernels** (e.g. [cuequivariance](https://github.com/NVIDIA/cuEquivariance) for MACE/UMA) execute on the original PyTorch path, no JAX reimplementation required.
- **UMA turbo is faster than its Tojax export.** `inference_settings: turbo` merges the mixture-of-linear-experts at lazy-init, beating the JAX-exported equivalent on the same model.

**Cons**

- **Per-call JAX↔PyTorch hand-off.** Zero-copy via DLPack but a serial dispatch — adds latency on every potential evaluation.
- **MACE is slower than its Tojax export.** For MACE specifically the JAX build wins; use the bridge mainly for unconverted checkpoints or reference diffs.
- **Extra runtime dependency** — you install the model's own PyTorch package (`mace-torch`, `fairchem-core`, …) alongside kUPS.
- **Python-version constraints** from upstream propagate (e.g. `fairchem-core>=2.0` caps at Python ≤3.13).

**Backends** are selected via the discriminated `potential:` union in the YAML config:

```yaml
# MACE — native .model checkpoint
potential:
  backend: mace
  model_path: ./mace-mpa-0-medium.model
  device: cuda
  dtype: float32           # or float64
```

```yaml
# UMA — native .pt checkpoint via fairchem-core
potential:
  backend: uma
  model_path: ./uma-s-1p2.pt
  device: cuda
  task_name: omat          # one of: omat | omol | oc20 | odac | omc
  inference_settings: default   # or "turbo" (compiled MOLE merge — same composition every call)
```

**Optional extras** install the model's own PyTorch package alongside kUPS:

```sh
pip install kups[mace]   # mace-torch
pip install kups[uma]    # fairchem-core (≥2.0; Python ≤3.13)
```

Under the hood both backends share the universal [`TorchMliap`][kups.potential.mliap.torch.interface.TorchMliap] container — adding a third backend means writing one `torch.nn.Module` that consumes the [`AtomGraphInput`][kups.potential.mliap.torch.interface.AtomGraphInput] schema and returns `{"energy", "position_gradients", "cell_gradients"}`. See `kups.potential.mliap.torch.mace` and `kups.potential.mliap.torch.uma` for the adapter pattern.
