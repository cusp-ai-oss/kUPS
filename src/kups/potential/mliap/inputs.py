# Copyright 2024-2026 Cusp AI
# SPDX-License-Identifier: Apache-2.0

"""Graph inputs shared by the Torch and Tojax adapters."""

from typing import Literal, Protocol, TypedDict

import jax.numpy as jnp
from jax import Array

from kups.core.cell import AnyPeriodicity
from kups.core.data import Table
from kups.core.neighborlist import NeighborListPoints
from kups.core.typing import (
    UNSPECIFIED_SPIN,
    HasAtomicNumbers,
    HasCell,
    HasChargeAndSpin,
    SystemId,
)
from kups.core.units import catalog as u
from kups.potential.common.graph import HyperGraph

type UMATaskName = Literal["omat", "omol", "oc20", "odac", "omc"]


class IsAtomGraphParticle(NeighborListPoints, HasAtomicNumbers, Protocol):
    """Particle fields read by the Torch and Tojax adapters."""


class AtomGraphInput(TypedDict):
    """Inputs for an atomic graph with N atoms, B systems and E edges.

    Positions and cells are magnitudes in Å; the model returns energies in eV.
    """

    pos: Array  # (N, 3)
    atomic_numbers: Array  # (N,)
    cell: Array  # (B, 3, 3)
    pbc: Array  # (B, 3)
    edge_index: Array  # (2, E)
    cell_offsets: Array  # (E, 3)
    batch: Array  # (N,)
    charge: Array  # (B,)
    spin: Array  # (B,)


def model_charge_and_spin(
    systems: Table[SystemId, HasCell[AnyPeriodicity]], default_spin: int | None
) -> tuple[Array, Array]:
    """Resolve missing spins per row. Undeclared Tojax archives keep zero inputs."""
    data = systems.data
    if default_spin is None:
        zeros = jnp.zeros(systems.size, int)
        return zeros, zeros
    if not isinstance(data, HasChargeAndSpin):
        return jnp.zeros(systems.size, int), jnp.full(systems.size, default_spin, int)
    spin = data.spin_multiplicity
    return data.total_charge, jnp.where(spin == UNSPECIFIED_SPIN, default_spin, spin)


def atom_graph_input(
    graph: HyperGraph[IsAtomGraphParticle, HasCell[AnyPeriodicity], Literal[2]],
    default_spin: int | None,
) -> AtomGraphInput:
    """Convert a sorted graph to model units before backend-specific padding."""
    particles = graph.particles.data
    cell = graph.systems.data.cell
    charge, spin = model_charge_and_spin(graph.systems, default_spin)
    return AtomGraphInput(
        pos=particles.positions.to(u.angstrom),
        atomic_numbers=particles.atomic_numbers,
        cell=cell.vectors.to(u.angstrom),
        pbc=jnp.broadcast_to(jnp.asarray(cell.periodic), (graph.systems.size, 3)),
        edge_index=graph.edges.indices.indices_in(graph.particles.keys).T,
        cell_offsets=graph.edges.shifts.squeeze(1),
        batch=particles.system.indices_in(graph.systems.keys),
        charge=charge,
        spin=spin,
    )
