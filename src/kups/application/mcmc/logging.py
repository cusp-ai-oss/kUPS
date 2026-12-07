# Copyright 2024-2026 Cusp AI
# SPDX-License-Identifier: Apache-2.0

"""Logging for rigid-body MCMC simulations."""

from __future__ import annotations

from typing import Protocol

import jax
import numpy as np
from jax import Array

from kups.application.mcmc.data import (
    MCMCGroup,
    MCMCParticles,
    MCMCSystems,
    MotifParticles,
    StressResult,
)
from kups.core import units
from kups.core.capacity import Capacity
from kups.core.data import Buffered, Index, Table
from kups.core.data.wrappers import WithCache
from kups.core.parameter_scheduler import ParameterSchedulerState
from kups.core.potential import EmptyType, PotentialOut
from kups.core.propagator import StateProperty
from kups.core.storage import EveryNStep, Once, WriterGroupConfig
from kups.core.typing import GroupId, MotifId, MotifParticleId, ParticleId, SystemId
from kups.core.units import catalog as u
from kups.core.utils.jax import dataclass
from kups.core.utils.kahan import KahanSummand
from kups.mcmc.widom import EnergyMoments, TransitionStatistics, WidomStatistics
from kups.potential.classical.ewald import EwaldCache, EwaldParameters
from kups.potential.classical.lennard_jones import (
    GlobalTailCorrectedLennardJonesParameters,
)


class IsMCMCState(Protocol):
    """Protocol for states compatible with MCMC logging."""

    @property
    def particles(self) -> Buffered[ParticleId, MCMCParticles]: ...
    @property
    def groups(self) -> Buffered[GroupId, MCMCGroup]: ...
    @property
    def systems(self) -> Table[SystemId, MCMCSystems]: ...
    @property
    def motifs(self) -> Table[MotifParticleId, MotifParticles]: ...
    @property
    def translation_params(
        self,
    ) -> Table[SystemId, ParameterSchedulerState[units.Length]]: ...
    @property
    def rotation_params(self) -> Table[SystemId, ParameterSchedulerState[Array]]: ...
    @property
    def reinsertion_params(
        self,
    ) -> Table[SystemId, ParameterSchedulerState[Array]]: ...
    @property
    def exchange_params(self) -> Table[SystemId, ParameterSchedulerState[Array]]: ...
    @property
    def lj_parameters(
        self,
    ) -> WithCache[
        GlobalTailCorrectedLennardJonesParameters,
        KahanSummand[PotentialOut[EmptyType, EmptyType]],
    ]: ...
    @property
    def ewald_parameters(
        self,
    ) -> WithCache[EwaldParameters, EwaldCache[EmptyType, EmptyType]]: ...


@dataclass
class MCMCFixedData:
    """Immutable data logged once at the start of the simulation.

    Contains the host framework particles (which never change) and
    system-level thermodynamic state.

    Attributes:
        systems: Per-system thermodynamic state and cell.
        motifs: Adsorbate template atoms.
        host_particles: Host framework particles.
    """

    systems: Table[SystemId, MCMCSystems]
    motifs: Table[MotifParticleId, MotifParticles]
    host_particles: Table[ParticleId, MCMCParticles]


@dataclass
class MCMCSystemStepData:
    """Per-system, per-cycle data: energies, move statistics, and stress.

    Every array holds one entry per system.

    Attributes:
        potential_energy: Total potential energy.
        lj_energy: Lennard-Jones energy.
        ewald_short_range_energy: Ewald real-space energy.
        ewald_long_range_energy: Ewald reciprocal-space energy plus the
            net-charge correction.
        ewald_self_energy: Ewald self-interaction energy.
        ewald_exclusion_energy: Ewald intramolecular exclusion correction.
        translation_step_width: Current translation step width.
        rotation_step_width: Current rotation magnitude, from 0 (none) to 1
            (fully random).
        translation_acceptance: Translation acceptance rate over the scheduler
            history window.
        rotation_acceptance: Rotation acceptance rate over the scheduler history
            window.
        reinsertion_acceptance: Reinsertion acceptance rate over the scheduler
            history window.
        exchange_acceptance: Insertion/deletion acceptance rate over the
            scheduler history window.
        guest_stress: Guest stress tensor components, each shape
            ``(n_systems, 3, 3)``; zeros when stress is not computed.
    """

    potential_energy: units.Energy
    lj_energy: units.Energy
    ewald_short_range_energy: units.Energy
    ewald_long_range_energy: units.Energy
    ewald_self_energy: units.Energy
    ewald_exclusion_energy: units.Energy
    translation_step_width: units.Length
    rotation_step_width: Array
    translation_acceptance: Array
    rotation_acceptance: Array
    reinsertion_acceptance: Array
    exchange_acceptance: Array
    guest_stress: StressResult


@dataclass
class MCMCStepData:
    """Per-cycle MCMC data: adsorbate positions, energies, and move statistics.

    Attributes:
        particles: Adsorbate particle buffer, padding rows included.
        groups: Molecular group buffer.
        particle_count: Number of adsorbate molecules per ``(system, motif)``.
        systems: Per-system energies, move statistics, and stress.
    """

    particles: Table[ParticleId, MCMCParticles]
    groups: Table[GroupId, MCMCGroup]
    particle_count: Table[tuple[SystemId, MotifId], Array]
    systems: Table[SystemId, MCMCSystemStepData]


@dataclass
class MCMCLoggedData[S]:
    """HDF5 writer group layout: one-shot host data + per-cycle adsorbate data.

    Attributes:
        fixed: Writer for the data logged once at the start.
        per_step: Writer for the data logged every cycle.
    """

    fixed: WriterGroupConfig[S, MCMCFixedData]
    per_step: WriterGroupConfig[S, MCMCStepData]


def make_mcmc_logged_data[S: IsMCMCState](
    state: S,
    stress_fn: StateProperty[S, Table[SystemId, StressResult]] | None = None,
) -> MCMCLoggedData[S]:
    """Create MCMC logging config that logs host particles once and adsorbate buffer per step.

    Host particles are identified by having out-of-bounds group indices
    (they belong to no molecular group). This works for any number of
    host systems regardless of how particles are interleaved in the buffer.

    Args:
        state: The initial MCMC state (after padding).
        stress_fn: Optional stress tensor function. When provided, the
            guest stress tensor is logged each cycle.

    Returns:
        Configured logging data with host/adsorbate split.
    """

    particles = state.particles
    is_occupied = np.asarray(particles.occupation)
    is_host = ~particles.data.group.valid_mask & is_occupied

    host_positions = np.where(is_host)[0]
    ads_positions = np.where(~is_host)[0]

    host_idx = particles.index[host_positions]
    ads_idx = particles.index[ads_positions]
    host_keys = tuple(particles.keys[int(i)] for i in host_positions)
    ads_keys = tuple(particles.keys[int(i)] for i in ads_positions)

    def fixed_view(state: S) -> MCMCFixedData:
        return MCMCFixedData(
            systems=state.systems,
            motifs=state.motifs,
            host_particles=Table(host_keys, state.particles[host_idx]),
        )

    def step_view(state: S) -> MCMCStepData:
        counts = Index.combine(state.groups.data.system, state.groups.data.motif).counts
        ewald = state.ewald_parameters.cache
        if stress_fn is not None:
            guest_stress = stress_fn(jax.random.key(0), state)
        else:
            z = units.zeros((len(state.systems), 3, 3), u.eV / u.angstrom**3)
            guest_stress = Table(state.systems.keys, StressResult(z, z, z))
        sys_keys = state.systems.keys
        system_step = MCMCSystemStepData(
            potential_energy=state.systems.data.potential_energy.total,
            lj_energy=state.lj_parameters.cache.total.total_energies.data,
            ewald_short_range_energy=ewald.short_range.total.total_energies.data,
            ewald_long_range_energy=ewald.long_range.total.total_energies.data
            + ewald.net_charge.total.total_energies.data,
            ewald_self_energy=ewald.self_interaction.total.total_energies.data,
            ewald_exclusion_energy=ewald.exclusion.total.total_energies.data,
            translation_step_width=state.translation_params.map_data(
                lambda p: p.value
            ).data,
            rotation_step_width=state.rotation_params.map_data(lambda p: p.value).data,
            translation_acceptance=state.translation_params.map_data(
                lambda p: p.history.values.mean(axis=-1)
            ).data,
            rotation_acceptance=state.rotation_params.map_data(
                lambda p: p.history.values.mean(axis=-1)
            ).data,
            reinsertion_acceptance=state.reinsertion_params.map_data(
                lambda p: p.history.values.mean(axis=-1)
            ).data,
            exchange_acceptance=state.exchange_params.map_data(
                lambda p: p.history.values.mean(axis=-1)
            ).data,
            guest_stress=guest_stress.data,
        )
        return MCMCStepData(
            particles=Table(ads_keys, state.particles[ads_idx]),
            groups=state.groups,
            particle_count=counts,
            systems=Table(sys_keys, system_step),
        )

    return MCMCLoggedData(
        fixed=WriterGroupConfig(fixed_view, Once()),
        per_step=WriterGroupConfig(step_view, EveryNStep(1)),
    )


class IsWidomState(IsMCMCState, Protocol):
    """Protocol for states compatible with Widom logging and probe wiring."""

    @property
    def widom_statistics(self) -> Table[SystemId, WidomStatistics]: ...
    @property
    def move_capacity(self) -> Capacity[int]: ...


@dataclass
class WidomFixedData:
    """One-shot Widom-run metadata: per-system thermodynamic state.

    Attributes:
        systems: Per-system thermodynamic state and cell.
    """

    systems: Table[SystemId, MCMCSystems]


@dataclass
class WidomLoggedData[S]:
    """HDF5 writer layout for ``kups_mcmc_widom``: thermo state once, cumulative
    ``WidomStatistics`` snapshot per cycle.

    Attributes:
        fixed: Writer for the thermodynamic state, logged once.
        per_step: Writer for the cumulative per-system Widom statistics, logged
            every cycle.
    """

    fixed: WriterGroupConfig[S, WidomFixedData]
    per_step: WriterGroupConfig[S, Table[SystemId, WidomStatistics]]


def make_widom_logged_data[S: IsWidomState](state: S) -> WidomLoggedData[S]:
    """Snapshot ``state.systems`` once and ``state.widom_statistics`` each cycle."""
    del state

    def fixed_view(state: S) -> WidomFixedData:
        return WidomFixedData(systems=state.systems)

    def step_view(state: S) -> Table[SystemId, WidomStatistics]:
        return state.widom_statistics

    return WidomLoggedData(
        fixed=WriterGroupConfig(fixed_view, Once()),
        per_step=WriterGroupConfig(step_view, EveryNStep(1)),
    )


class IsTMMCState(IsMCMCState, Protocol):
    """Protocol for states compatible with TMMC (flat-histogram) logging."""

    @property
    def transition_statistics(self) -> Table[SystemId, TransitionStatistics]: ...
    @property
    def energy_moments(self) -> Table[SystemId, EnergyMoments]: ...
    @property
    def macrostate_n(self) -> Array: ...
    @property
    def move_capacity(self) -> Capacity[int]: ...


@dataclass
class TMMCFixedData:
    """One-shot TMMC-run metadata: thermodynamic state and macrostate labels.

    Attributes:
        systems: Per-system thermodynamic state (temperature, fugacity, cell).
        macrostate_n: Particle count $N$ of each system, shape ``(n_max + 1,)``.
    """

    systems: Table[SystemId, MCMCSystems]
    macrostate_n: Array


@dataclass
class TMMCStepData:
    """Per-cycle cumulative TMMC accumulators (C-matrix + energy moments).

    Attributes:
        transition_statistics: Per-system TMMC collection-matrix sums.
        energy_moments: Per-system running moments of the potential energy.
    """

    transition_statistics: Table[SystemId, TransitionStatistics]
    energy_moments: Table[SystemId, EnergyMoments]


@dataclass
class TMMCLoggedData[S]:
    """HDF5 writer layout for ``kups_mcmc_tmmc``.

    Attributes:
        fixed: Thermodynamic state and macrostate labels, written once.
        per_step: Cumulative accumulator snapshot, written every cycle.
    """

    fixed: WriterGroupConfig[S, TMMCFixedData]
    per_step: WriterGroupConfig[S, TMMCStepData]


def make_tmmc_logged_data[S: IsTMMCState](state: S) -> TMMCLoggedData[S]:
    """Snapshot systems + macrostates once, TMMC accumulators each cycle."""
    del state

    def fixed_view(state: S) -> TMMCFixedData:
        return TMMCFixedData(systems=state.systems, macrostate_n=state.macrostate_n)

    def step_view(state: S) -> TMMCStepData:
        return TMMCStepData(
            transition_statistics=state.transition_statistics,
            energy_moments=state.energy_moments,
        )

    return TMMCLoggedData(
        fixed=WriterGroupConfig(fixed_view, Once()),
        per_step=WriterGroupConfig(step_view, EveryNStep(1)),
    )
