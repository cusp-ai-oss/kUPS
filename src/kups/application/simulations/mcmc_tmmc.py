# Copyright 2024-2026 Cusp AI
# SPDX-License-Identifier: Apache-2.0

r"""Flat-histogram (TMMC) Monte Carlo simulation entry point.

Samples in the $NVT\!+\!W$ scheme of Witman 2018: canonical ($NVT$) moves at
each fixed loading plus Widom ($W$) ghost insertions/deletions.

Builds $N_\mathrm{max} + 1$ parallel NVT simulations (one per macrostate
$N = 0, \ldots, N_\mathrm{max}$) that share a single host framework. Each
cycle runs a loop of rigid-body displacement moves at fixed $N$, then
performs ghost insertion/deletion trials via
[GhostProbe][kups.mcmc.widom.GhostProbe] to accumulate the TMMC collection
matrix and per-macrostate energy cumulants.

Post-processing with
[TMMCSummary][kups.mcmc.flat_histogram.TMMCSummary] reconstructs
$\ln Q_c(N, V, \beta_\mathrm{sim})$ from the C-matrix (eq 7--8 of
Witman 2018) and Taylor-extrapolates it in $\beta$ (eq 9--10) to deliver
adsorption isotherms and isosteric heats over a wide $(T, P)$ range from
a single simulation temperature.
"""

from __future__ import annotations

import math
import time

import jax
import jax.numpy as jnp
import rich
from jax import Array
from nanoargs.cli import NanoArgs
from pydantic import BaseModel

from kups.application.mcmc.data import (
    AdsorbateConfig,
    HostConfig,
    MCMCGroup,
    MCMCParticles,
    MCMCSystems,
    assemble_mcmc_parameters,
    place_adsorbates,
    prepare_system,
)
from kups.application.mcmc.logging import make_tmmc_logged_data
from kups.application.potential.classical.blocking import (
    make_blocking_spheres_from_state,
)
from kups.application.potential.classical.ewald import (
    make_ewald_from_state,
)
from kups.application.potential.classical.lennard_jones import (
    make_lennard_jones_from_state,
    make_lennard_jones_tail_correction_from_state,
)
from kups.application.simulations.mcmc_rigid import (
    EwaldConfig,
    LJConfig,
    MCMCStateBase,
    MCMCStateUpdate,
)
from kups.application.utils.propagate import (
    make_cycle_function,
    run_simulation_cycles,
    run_warmup_cycles,
)
from kups.core import units
from kups.core.data import Table
from kups.core.data.buffered import add_buffers
from kups.core.data.index import unify_keys_by_cls
from kups.core.lens import bind, identity_lens
from kups.core.logging import CompositeLogger, TqdmLogger
from kups.core.potential import (
    PotentialAsPropagator,
    sum_potentials,
)
from kups.core.propagator import (
    LoopPropagator,
    Propagator,
    ResetOnErrorPropagator,
    SequentialPropagator,
    propagate_and_fix,
)
from kups.core.result import as_result_function
from kups.core.storage import HDF5StorageWriter
from kups.core.typing import GroupId, ParticleId, SystemId
from kups.core.utils.jax import dataclass, key_chain
from kups.mcmc.flat_histogram import AdsorbateEOS, TMMCSummary
from kups.mcmc.moves import (
    ParticlePositionChanges,
    exchange_changes_from_position_changes,
    make_displacement_mcmc_propagator,
    make_exchange_move,
)
from kups.mcmc.probability import make_muvt_probability_ratio
from kups.mcmc.widom import (
    EnergyMoments,
    GhostProbe,
    TransitionStatistics,
)
from kups.potential.classical.blocking import (
    BlockingSpheresParameters,
)

jax.config.update("jax_compilation_cache_dir", "/tmp/jax_cache")
jax.config.update("jax_enable_x64", True)
jax.config.update("jax_default_matmul_precision", "highest")


class TMMCRunConfig(BaseModel):
    """Run-time configuration for a TMMC simulation."""

    out_file: str
    n_max: int
    """Maximum macrostate particle count. Creates ``n_max + 1`` parallel systems."""
    num_cycles: int
    num_warmup_cycles: int
    num_displacements_per_cycle: int = 20
    """Minimum displacement moves per cycle per system (thermalises at fixed $N$)."""
    displacements_per_molecule: float = 10.0
    r"""Displacement moves per cycle per molecule of the largest macrostate.

    Each displacement move picks one molecule per system, and all macrostates
    share one move loop. A fixed count therefore gives macrostate $N$ only
    $1/N$ of the moves per molecule, which under-samples the dense
    macrostates of a condensing adsorbate such as water. The loop runs
    ``max(num_displacements_per_cycle, ceil(displacements_per_molecule * n_max))``
    moves per cycle, so every macrostate gets at least
    ``displacements_per_molecule`` moves per molecule. The cost per cycle is
    the same for every macrostate, because the systems move in parallel.
    Set it to 0 to use the fixed ``num_displacements_per_cycle`` only.
    """
    num_widom_per_cycle: int = 5
    """Ghost insertion + deletion trials per cycle per macrostate."""
    translation_prob: float = 1 / 3
    rotation_prob: float = 1 / 3
    reinsertion_prob: float = 1 / 3
    seed: int | None = None

    @property
    def displacements_per_cycle(self) -> int:
        """Displacement moves per cycle, scaled with the largest macrostate."""
        scaled = math.ceil(self.displacements_per_molecule * self.n_max)
        return max(self.num_displacements_per_cycle, scaled)


class Config(BaseModel):
    """Top-level TMMC configuration."""

    adsorbates: tuple[AdsorbateConfig, ...]
    host: HostConfig
    """Single host framework, replicated across all macrostates."""
    run: TMMCRunConfig
    lj: LJConfig
    ewald: EwaldConfig


@dataclass
class TMMCState(MCMCStateBase):
    """State for the TMMC simulation.

    Inherits every field from [MCMCStateBase][kups.application.simulations.mcmc_rigid.MCMCStateBase]
    so that existing MCMC propagators, potentials, and neighbor-list machinery
    operate without any adapter layer. Adds three accumulator fields for the
    flat-histogram pipeline:

    Attributes:
        transition_statistics: Per-macrostate TMMC C-matrix sums
            (insertion/deletion acceptances + trial counts).
        energy_moments: Per-macrostate Pébay/Welford running moments of the
            total potential energy.
        macrostate_n: Per-system macrostate particle count, shape
            ``(n_max + 1,)``.
    """

    transition_statistics: Table[SystemId, TransitionStatistics]
    energy_moments: Table[SystemId, EnergyMoments]
    macrostate_n: Array


def _probe(state: TMMCState, update: MCMCStateUpdate) -> MCMCStateUpdate:
    del state
    return update


def build_tmmc_state(
    key: Array,
    host: HostConfig,
    adsorbates: tuple[AdsorbateConfig, ...],
    lj: LJConfig,
    ewald: EwaldConfig,
    n_max: int,
) -> TMMCState:
    """Build a fully-initialised :class:`TMMCState`.

    Parses the host CIF once, fans out a single-system copy per macrostate
    $N \\in \\{0, \\ldots, N_\\mathrm{max}\\}$, unifies them into one batched
    table, adds buffer slots for ghost insertions, and initialises the LJ /
    Ewald / neighbor-list parameters and per-system adaptive-step schedulers.
    """
    assert len(adsorbates) == 1, (
        "TMMC macrostates track a single adsorbate species; got "
        f"{len(adsorbates)} adsorbate configs."
    )
    chain = key_chain(key)
    macrostates = range(n_max + 1)

    # Expensive step (CIF parse, supercell, motifs, Peng-Robinson) — once.
    prepared = prepare_system(host, adsorbates)

    ps: list[Table[ParticleId, MCMCParticles]] = []
    gs: list[Table[GroupId, MCMCGroup]] = []
    ss: list[Table[SystemId, MCMCSystems]] = []
    for n in macrostates:
        p, g, s = place_adsorbates(next(chain), prepared, (n,))
        ps.append(p)
        gs.append(g)
        ss.append(s)

    particles, groups, system = Table.union(ps, gs, ss)
    n_sys = len(system)

    motifs = prepared.motifs
    lj_params = lj.make_parameters(particles.data.labels.keys + motifs.data.labels.keys)
    max_motif_size = motifs.data.motif.max_count
    assert max_motif_size is not None
    particles, groups, motifs, system = unify_keys_by_cls(
        (particles, groups, motifs, system)
    )

    # Buffer: one motif-sized slack per system for ghost insertions, plus
    # absolute headroom for the largest macrostate.
    num_buffer_particles = (n_max + n_sys) * max_motif_size
    num_buffer_groups = n_max + n_sys
    particles, groups = add_buffers(
        (particles, num_buffer_particles),
        (groups, num_buffer_groups),
    )

    # Each macrostate replicates the same host, so the same spheres apply to
    # every system.
    blocking_spheres = BlockingSpheresParameters.from_data(
        [host.blocking_spheres] * n_sys
    )
    params = assemble_mcmc_parameters(
        particles,
        system,
        lj_params,
        blocking_spheres,
        ewald_epsilon_total=ewald.epsilon_total,
        ewald_real_cutoff=ewald.real_cutoff,
        buffer_particles_per_system=num_buffer_particles / n_sys,
    )

    return TMMCState(
        particles=particles,
        groups=groups,
        motifs=motifs,
        systems=system,
        neighborlist_params=params.neighborlist_params,
        blocking_spheres_neighborlist_params=params.blocking_spheres_neighborlist_params,
        lj_parameters=params.lj_parameters,
        ewald_parameters=params.ewald_parameters,
        blocking_spheres_parameters=params.blocking_spheres_parameters,
        translation_params=params.translation_params,
        rotation_params=params.rotation_params,
        reinsertion_params=params.reinsertion_params,
        exchange_params=params.exchange_params,
        transition_statistics=Table.arange(
            TransitionStatistics.zeros(n_sys), label=SystemId
        ),
        energy_moments=Table.arange(EnergyMoments.zeros(n_sys), label=SystemId),
        macrostate_n=jnp.arange(n_max + 1),
    )


def init_state(key: Array, config: Config) -> TMMCState:
    """Build the batched TMMC state via :func:`build_tmmc_state`."""
    return build_tmmc_state(
        key,
        config.host,
        config.adsorbates,
        config.lj,
        config.ewald,
        config.run.n_max,
    )


@dataclass
class EnergyMomentsObserver(Propagator[TMMCState]):
    """Folds ``state.systems.data.potential_energy`` into the Pébay moment
    accumulator at ``state.energy_moments``."""

    def __call__(self, key: Array, state: TMMCState) -> TMMCState:
        del key
        energy = state.systems.data.potential_energy.total
        return bind(state, lambda x: x.energy_moments.data).apply(
            lambda moments: moments.update(energy)
        )


def update_insertion_stats(
    _state: TMMCState, stats: TransitionStatistics, ln_alpha: Array
) -> TransitionStatistics:
    r"""Ghost-probe insertion hook: accumulate $\ln\alpha$ into the TMMC C-matrix."""
    return stats.update_insertion(ln_alpha)


def update_deletion_stats(
    state: TMMCState, stats: TransitionStatistics, ln_alpha: Array
) -> TransitionStatistics:
    r"""Ghost-probe deletion hook: $\ln\alpha$ accumulator, with $N=0$ masking via
    ``state.macrostate_n``."""
    return stats.update_deletion(ln_alpha, state.macrostate_n)


def make_propagator(
    state: TMMCState,
    config: TMMCRunConfig,
) -> tuple[Propagator[TMMCState], Propagator[TMMCState]]:
    """Build the init / production propagator pair.

    Ewald and blocking spheres are added automatically based on
    ``state.is_charged`` / ``has_blocking_spheres``.

    Returns:
        ``(init, production)`` — the first computes the initial cached
        potential energies (one pass); the second runs one TMMC cycle per
        call: displacement loop + Widom ghost probes + energy-moments
        observer.
    """
    state_lens = identity_lens(TMMCState)

    potentials = [
        make_lennard_jones_from_state(state_lens, _probe),
        make_lennard_jones_tail_correction_from_state(state_lens),
    ]
    if state.is_charged:
        potentials.append(
            make_ewald_from_state(state_lens, _probe, include_exclusion_mask=True)
        )
    if state.has_blocking_spheres:
        potentials.append(make_blocking_spheres_from_state(state_lens))
    potential = sum_potentials(*potentials)
    cached_potential, muvt_ratio = make_muvt_probability_ratio(state_lens, potential)

    def displacement_patch_fn(
        key: Array, state: TMMCState, proposal: ParticlePositionChanges
    ) -> MCMCStateUpdate:
        exchange = exchange_changes_from_position_changes(
            proposal, state.particles, state.groups
        )
        return MCMCStateUpdate.from_changes(key, state, exchange)

    # NVT translation/rotation/reinsertion loop — no exchange, $N$ is fixed.
    nvt_propagator = make_displacement_mcmc_propagator(
        state_lens,
        displacement_patch_fn,
        muvt_ratio.boltzmann_log_likelihood_ratio,
        translation_weight=config.translation_prob,
        rotation_weight=config.rotation_prob,
        reinsertion_weight=config.reinsertion_prob,
    )
    nvt_loop: Propagator[TMMCState] = LoopPropagator(
        nvt_propagator, config.displacements_per_cycle
    )

    # Ghost probes reuse kUPS's existing GCMC proposal machinery: the
    # `ExchangeMove` wraps `insert_random_motif` / `delete_random_motif` as
    # `ChangesFn`s over the full state, and the μVT ratio supplies the
    # fugacity-corrected log acceptance. `GhostProbe` runs the probe but
    # discards the resulting patch — state is never modified.
    exchange = make_exchange_move(state_lens)
    stat_lens = state_lens.focus(lambda x: x.transition_statistics.data)

    ghost_insertion = GhostProbe(
        propose_fn=exchange.propose_insertion,
        patch_fn=MCMCStateUpdate.from_changes,
        log_probability_ratio_fn=muvt_ratio,
        stat_lens=stat_lens,
        update_fn=update_insertion_stats,
    )
    ghost_deletion = GhostProbe(
        propose_fn=exchange.propose_deletion,
        patch_fn=MCMCStateUpdate.from_changes,
        log_probability_ratio_fn=muvt_ratio,
        stat_lens=stat_lens,
        update_fn=update_deletion_stats,
    )
    energy_observer: Propagator[TMMCState] = EnergyMomentsObserver()

    # The ghost probes discard their patches, so the potential energy is
    # unchanged across the widom loop: sample it once per cycle, outside it.
    widom_loop = LoopPropagator(
        SequentialPropagator((ghost_insertion, ghost_deletion)),
        config.num_widom_per_cycle,
    )
    production = SequentialPropagator(
        (ResetOnErrorPropagator(nvt_loop), widom_loop, energy_observer)
    )
    init_prop = ResetOnErrorPropagator(PotentialAsPropagator(cached_potential))
    return init_prop, production


def _reset_accumulators(state: TMMCState) -> TMMCState:
    """Zero the C-matrix and energy-moments accumulators."""
    state = bind(state, lambda x: x.transition_statistics.data).apply(
        TransitionStatistics.reset
    )
    return bind(state, lambda x: x.energy_moments.data).apply(EnergyMoments.reset)


def run(config: Config) -> TMMCState:
    """Initialise, warm up, and run the TMMC production loop."""
    seed = time.time_ns() if config.run.seed is None else config.run.seed
    chain = key_chain(jax.random.key(seed))

    state = init_state(next(chain), config)
    init_prop, propagator = make_propagator(state, config.run)
    state = propagate_and_fix(as_result_function(init_prop), next(chain), state)

    # Warmup: thermalise configurations; accumulators are reset afterwards so
    # the extreme transients from random adsorbate placement do not poison
    # the production moments.
    cycle_fn = make_cycle_function(propagator)
    state = run_warmup_cycles(
        next(chain), cycle_fn, state, config.run.num_warmup_cycles
    )
    state = _reset_accumulators(state)

    logged_data = make_tmmc_logged_data(state)
    logger = CompositeLogger(
        HDF5StorageWriter(
            config.run.out_file, logged_data, state, config.run.num_cycles
        ),
        TqdmLogger(config.run.num_cycles),
    )
    return run_simulation_cycles(
        next(chain), cycle_fn, state, config.run.num_cycles, logger
    )


def _add_row_axis(x: Array) -> Array:
    """Prepend a length-1 axis."""
    return x[None]


def summarize(config: Config, state: TMMCState) -> TMMCSummary:
    r"""Regroup the per-macrostate systems into one ladder row of a :class:`TMMCSummary`."""

    def ladder[T](per_macrostate: T) -> Table[SystemId, T]:
        """One host row whose trailing axis is the macrostate $N$."""
        return Table.arange(jax.tree.map(_add_row_axis, per_macrostate), label=SystemId)

    adsorbate = config.adsorbates[0]
    systems = state.systems.data
    return TMMCSummary.from_transition_statistics(
        ladder(state.transition_statistics.data),
        cumulants=ladder(state.energy_moments.data.finalize()),
        beta_sim=ladder(1.0 / (units.constants.k_B * systems.temperature[0])),
        log_fugacity_sim=ladder(systems.log_fugacity[0, 0]),
        adsorbates=AdsorbateEOS.single_species(
            critical_pressure=adsorbate.critical_pressure,
            critical_temperature=adsorbate.critical_temperature,
            acentric_factor=adsorbate.acentric_factor,
        ),
    )


def main() -> None:
    """Run the TMMC simulation configured on the command line and print $\ln Q_c$."""
    cli = NanoArgs(Config)
    config = cli.parse()
    rich.print(config)
    state = run(config)
    summary = summarize(config, state)
    rich.print("Macrostate N:", state.macrostate_n)
    rich.print("ln Q_c(N, V, β_sim):", summary.log_partition_sim.data[0])


if __name__ == "__main__":
    main()
