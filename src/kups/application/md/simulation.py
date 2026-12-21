# Copyright 2024-2026 Cusp AI
# SPDX-License-Identifier: Apache-2.0

"""Molecular dynamics runs: the recovering step and the warmup and production loop."""

import logging
from typing import Any, Protocol

from jax import Array

from kups.application.md.data import (
    MDParticles,
    MdRunConfig,
    MDSystems,
)
from kups.application.md.integrators import make_md_step_from_state
from kups.application.md.logging import MDLoggedData
from kups.application.utils.propagate import (
    make_cycle_function,
    run_simulation_cycles,
    run_warmup_cycles,
)
from kups.core import units
from kups.core.cell import AnyPeriodicity, Cell
from kups.core.data import Table
from kups.core.lens import Lens, lens
from kups.core.logging import CompositeLogger, TqdmLogger
from kups.core.neighborlist import (
    IsUniversalNeighborlistParams,
    SkinList,
    SkinListUpdate,
)
from kups.core.potential import (
    EMPTY,
    CachedPotential,
    EmptyType,
    LinearMappedPotential,
    LinearMappedPotentialInput,
    Potential,
    PotentialAsPropagator,
    PotentialOut,
)
from kups.core.propagator import (
    LoopPropagator,
    Propagator,
    ResetOnErrorPropagator,
    SequentialPropagator,
    step_counter_propagator,
)
from kups.core.storage import HDF5StorageWriter
from kups.core.typing import IsState, ParticleId, SystemId
from kups.core.utils.jax import key_chain
from kups.md.integrators import Integrator


class IsMdGradients(Protocol):
    """Protocol for MD gradient outputs.

    Attributes:
        positions: Position gradients ``dE/dr``.
        cell: Cell gradients as Table[SystemId, Cell].
    """

    @property
    def positions(self) -> Table[ParticleId, units.Force]: ...
    @property
    def cell(self) -> Table[SystemId, Cell[AnyPeriodicity]]: ...


class IsMdState(IsState[MDParticles, MDSystems], Protocol):
    """Protocol for the full MD simulation state.

    Attributes:
        particles: Per-particle data (positions, momenta, forces, etc.).
        systems: Per-system data (cell, thermostat parameters, etc.).
        step: Current simulation step counter.
        neighborlist_params: Capacity hints for the neighbor list.
        skin_list: Neighbor pairs kept across steps.
    """

    @property
    def step(self) -> Array: ...
    @property
    def neighborlist_params(self) -> IsUniversalNeighborlistParams: ...
    @property
    def skin_list(self) -> SkinList: ...


def potential_map[State: IsMdState, Grad: IsMdGradients](
    input: LinearMappedPotentialInput[State, Grad, EmptyType],
) -> PotentialOut[tuple[units.Force, Cell[AnyPeriodicity]], EmptyType]:
    """Map the full potential output to the specific gradients needed for MD."""
    return PotentialOut(
        input.potential_out.total_energies,
        (
            input.potential_out.gradients.positions.data,
            input.potential_out.gradients.cell.data,
        ),
        EMPTY,
    )


def make_md_propagator[State: IsMdState, Grad: IsMdGradients](
    state_lens: Lens[State, State],
    integrator: Integrator,
    potential: Potential[State, Grad, EmptyType, Any],
) -> tuple[Propagator[State], Propagator[State]]:
    """Build the MD force evaluation and one MD step with step counting.

    States start without forces, so evaluate them once before the first step.
    A failed evaluation or step leaves the state as it was.

    The state's skin list is checked before each force evaluation and rebuilt
    if its skin is used up, so ``potential`` reads it with
    ``SkinNeighborList.from_state``.

    Args:
        state_lens: Lens focusing on the MD sub-state within the full state.
        integrator: Integration algorithm for equations of motion.
        potential: Potential energy function providing forces and gradients.

    Returns:
        The force evaluation, and the propagator that advances the state by one
        MD step.
    """
    mapped_potential = LinearMappedPotential(potential, potential_map)
    derivative_computation = PotentialAsPropagator(
        CachedPotential(
            mapped_potential,
            lens(
                lambda x: PotentialOut(
                    x.systems.map_data(lambda x: x.potential_energy),
                    (
                        x.particles.data.position_gradients,
                        x.systems.data.cell_gradients,
                    ),
                    EMPTY,
                )
            ),
            lambda x: PotentialOut(
                # pyrefly: ignore[bad-argument-type]
                x.systems.index,
                (x.particles.data.system, x.systems.index),
                EMPTY,
            ),
        )
    )
    force_evaluation = SequentialPropagator(
        (SkinListUpdate(state_lens), derivative_computation)
    )
    md_propagator = make_md_step_from_state(state_lens, force_evaluation, integrator)
    step_count_propagator = step_counter_propagator(state_lens.focus(lambda x: x.step))
    keep = state_lens.focus(lambda x: x.skin_list)
    return (
        ResetOnErrorPropagator(force_evaluation, keep=keep),
        ResetOnErrorPropagator(
            SequentialPropagator((md_propagator, step_count_propagator)), keep=keep
        ),
    )


def run_md[State: IsMdState](
    key: Array, propagator: Propagator[State], state: State, config: MdRunConfig
) -> State:
    """Run a full MD simulation with warmup and production phases.

    Args:
        key: JAX PRNG key.
        propagator: MD step produced by `make_md_propagator`.
        state: Initial simulation state, with its forces evaluated.
        config: Run configuration (steps, output file, seed).

    Returns:
        Final simulation state after production run.
    """
    chain = key_chain(key)
    # Check assertions after each step during warmup cycles
    cycle_fn = make_cycle_function(propagator)
    logging.info("Warmup")
    state = run_warmup_cycles(next(chain), cycle_fn, state, config.num_warmup_steps)

    logging.info("Starting MD simulation")
    # Each cycle fuses block_size steps into one dispatch and saves its final frame, so the
    # trajectory keeps num_steps // block_size frames (block_size=1 = one step per cycle).
    cycle_fn = make_cycle_function(LoopPropagator(propagator, config.block_size))
    num_cycles = config.num_steps // config.block_size
    logger = CompositeLogger(
        TqdmLogger(num_cycles),
        HDF5StorageWriter(config.out_file, MDLoggedData(), state, num_cycles),
    )
    return run_simulation_cycles(next(chain), cycle_fn, state, num_cycles, logger)
