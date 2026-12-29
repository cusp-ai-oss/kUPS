# Copyright 2024-2026 Cusp AI
# SPDX-License-Identifier: Apache-2.0

"""Adaptive cutoff neighbor list with per-call, cost-based dispatch.

:class:`AdaptiveNeighborList` is itself a ``NeighborList[Literal[2]]``. It holds
a tuple of ``(implementation, cost)`` pairs where each ``cost`` is a
:class:`NeighborListCost` -- a numerical estimate of that implementation's
runtime for a given call. On every ``__call__`` it evaluates each cost from the
call's particle and system counts and dispatches to the cheapest implementation,
so a single object routes differently across calls.

The :meth:`AdaptiveNeighborList.new` / :meth:`AdaptiveNeighborList.from_state`
classmethods seed the tuple with the library implementations
(:class:`DenseNearestNeighborList`, :class:`CellListNeighborList`,
:class:`AllDenseNearestNeighborList`) and their default cost guesses. Augmenting
the set is just appending another ``(implementation, cost)`` pair to
``implementations``; all implementations are built from one lens, so they share
the ``UniversalNeighborlistParameters`` capacities.

The cell-list estimate uses the grid and candidate capacities. These reflect
box geometry and cutoff but are static at trace time. Only the selected
implementation compiles.
"""

from __future__ import annotations

import math
from typing import Literal, Protocol, overload

import jax
import jax.numpy as jnp

from kups.core import units
from kups.core.data import Index, Table
from kups.core.lens import Lens, lens
from kups.core.neighborlist.all_dense import AllDenseNearestNeighborList
from kups.core.neighborlist.cell_list import CellListNeighborList
from kups.core.neighborlist.compact import ReduceCompactor
from kups.core.neighborlist.cuda import MAX_MASK_PARTICLES, supports_cuda
from kups.core.neighborlist.dense import DenseNearestNeighborList
from kups.core.neighborlist.edges import Edges
from kups.core.neighborlist.masks import (
    DistanceCutoffMask,
    ExclusionMask,
    InBoundsMask,
    InclusionMatchMask,
)
from kups.core.neighborlist.pipeline import build_radius_graph, select_candidates
from kups.core.neighborlist.types import (
    CandidateBatch,
    IsNeighborListState,
    IsUniversalNeighborlistParams,
    Mask,
    NeighborList,
    NeighborListPoints,
    NeighborListSystems,
    SelectableNeighborList,
)
from kups.core.typing import ParticleId, SystemId
from kups.core.utils.jax import dataclass, field


class NeighborListCost(Protocol):
    """Estimates the relative runtime cost of a neighbor list for one call.

    Lower is cheaper; :class:`AdaptiveNeighborList` dispatches to the minimum.
    Return ``math.inf`` to mark an implementation invalid for the given shape.
    """

    def __call__(self, num_particles: int, num_systems: int) -> float: ...


@dataclass
class NeighborListCandidate:
    """A backing neighbor list paired with its cost estimator.

    Attributes:
        neighborlist: The candidate implementation.
        cost: Estimates the implementation's cost for a call's counts.
    """

    neighborlist: NeighborList[Literal[2]]
    cost: NeighborListCost = field(static=True)


# Bound dense work even when the shared buffers have grown to fit all pairs.
_CELL_LIST_CROSSOVER = 10_000
# Express grid setup in units of a small dense search on each backend.
_GRID_SETUP_JAX = 1024
_GRID_SETUP_CUDA = 2048
_GRID_SETUP_CUDA_BATCH_F64 = 2560


def dense_cost(num_particles: int, num_systems: int) -> float:
    """Default cost for :class:`DenseNearestNeighborList` (``O(N^2/K)``)."""
    return num_particles**2 / max(num_systems, 1)


def cell_list_cost(num_particles: int, num_systems: int) -> float:
    """Fallback cell-list cost when only particle and system counts are known."""
    return _CELL_LIST_CROSSOVER * num_particles


@dataclass
class _CellListCost:
    """Estimate grid work and padded candidate work in dense-pair units."""

    cells: int
    candidates: int
    single_precision: bool

    def __call__(
        self, num_particles: int, num_systems: int, *, cuda: bool = False
    ) -> float:
        # A single small float64 system uses the JAX dense search. Batched
        # CUDA searches share one grid launch and filter pairs in float32.
        setup = dense_cost(_GRID_SETUP_JAX, num_systems)
        if cuda and self.single_precision:
            setup = _GRID_SETUP_CUDA**2
        elif cuda and num_systems > 1:
            setup = _GRID_SETUP_CUDA_BATCH_F64**2
        grid = num_systems * self.cells
        # A cell candidate needs a grid lookup and a pair check.
        pairs = 2 * num_particles * self.candidates
        return min(cell_list_cost(num_particles, num_systems), setup + grid + pairs)


def all_dense_cost(num_particles: int, num_systems: int) -> float:
    """Default cost for :class:`AllDenseNearestNeighborList`.

    ``O(N^2)`` across all particles, so it ties dense for a single system and is
    invalid (``inf``) for multiple systems, which it would incorrectly merge.
    """
    return num_particles**2 if num_systems <= 1 else math.inf


@dataclass
class AdaptiveNeighborList(NeighborList[Literal[2]]):
    """Neighbor list that dispatches to the cheapest backing implementation.

    Holds ``(implementation, cost)`` pairs and, on each call, picks the
    implementation whose :class:`NeighborListCost` is smallest for that call's
    counts. Augment by appending pairs to :attr:`implementations`; the seeded
    implementations share the ``UniversalNeighborlistParameters`` capacities, so
    growing one grows the shared state.

    Attributes:
        implementations: Candidate :class:`NeighborListCandidate` pairs. Ties
            resolve to the earlier entry.

    Example:
        ```python
        nl = AdaptiveNeighborList.from_state(state, cutoffs)
        edges = nl(particles, systems)
        ```
    """

    implementations: tuple[NeighborListCandidate, ...]

    @classmethod
    def new[S](
        cls,
        state: S,
        lens: Lens[S, IsUniversalNeighborlistParams],
        cutoffs: Table[SystemId, units.Length],
    ) -> AdaptiveNeighborList:
        """Seed the library implementations with their default cost guesses.

        Args:
            state: Object exposing ``UniversalNeighborlistParameters`` via ``lens``.
            lens: Lens focusing the shared ``IsUniversalNeighborlistParams``.
            cutoffs: Per-system cutoffs bound onto each implementation.

        Returns:
            An ``AdaptiveNeighborList`` over dense, cell-list, and all-dense.
        """
        cell_list = CellListNeighborList.new(state, lens, cutoffs)
        cell_cost = _CellListCost(
            cells=cell_list.cells.size,
            single_precision=cutoffs.data.dtype == jnp.float32,
            candidates=max(
                cell_list.avg_candidates.size, cell_list.avg_image_candidates.size
            ),
        )
        return cls(
            (
                NeighborListCandidate(
                    DenseNearestNeighborList.new(state, lens, cutoffs), dense_cost
                ),
                NeighborListCandidate(cell_list, cell_cost),
                NeighborListCandidate(
                    AllDenseNearestNeighborList.new(state, lens, cutoffs),
                    all_dense_cost,
                ),
            )
        )

    @classmethod
    def from_state(
        cls,
        state: IsNeighborListState[IsUniversalNeighborlistParams],
        cutoffs: Table[SystemId, units.Length],
    ) -> AdaptiveNeighborList:
        """Seed from a state exposing ``neighborlist_params``."""
        return cls.new(state, lens(lambda s: s.neighborlist_params), cutoffs)

    def _choose(
        self, num_particles: int, num_systems: int, *, cuda: bool = False
    ) -> NeighborList[Literal[2]]:
        """Use ordinary JAX costs unless this call can launch CUDA kernels."""

        def cost(candidate: NeighborListCandidate) -> float:
            if isinstance(candidate.cost, _CellListCost):
                return candidate.cost(num_particles, num_systems, cuda=cuda)
            return candidate.cost(num_particles, num_systems)

        return min(self.implementations, key=cost).neighborlist

    def pair_candidates(
        self,
        keys: Table[ParticleId, NeighborListPoints],
        systems: Table[SystemId, NeighborListSystems],
        *,
        inclusion: bool,
        exclusion: bool,
    ) -> CandidateBatch[Literal[2]]:
        """Full neighbors with shared group masks and retained image flags.

        Apply group masks shared by every pair term before compaction. Terms
        with differing policies apply their remaining masks during evaluation.
        Uses the same selectors and capacity repair as normal graph construction.
        The selected implementation must satisfy ``SelectableNeighborList``.
        """
        selected = self._choose(keys.size, systems.size)
        if not isinstance(selected, SelectableNeighborList):
            raise TypeError("Pair candidates require a SelectableNeighborList")
        masks: list[Mask[Literal[2]]] = [InBoundsMask()]
        if inclusion:
            masks.append(InclusionMatchMask())
        if exclusion:
            masks.append(ExclusionMask())
        else:
            # Always exclude a particle's zero-shift interaction with itself.
            masks.append(
                lambda batch, ctx: (
                    jnp.not_equal(*Index.match(batch.key_idx, batch.query_idx))
                    | ~batch.is_minimum_image
                )
            )
        masks.append(DistanceCutoffMask(selected.cutoffs))
        batch, keep, ctx = select_candidates(
            keys, systems, selected.selector(keys.size, systems), tuple(masks)
        )
        return ReduceCompactor(selected.avg_edges.multiply(keys.size)).compact_batch(
            keep, batch, ctx
        )

    @overload
    def __call__(
        self,
        keys: Table[ParticleId, NeighborListPoints],
        systems: Table[SystemId, NeighborListSystems],
        *,
        queries: Table[ParticleId, NeighborListPoints],
    ) -> Edges[Literal[2]]: ...
    @overload
    def __call__(
        self,
        keys: Table[ParticleId, NeighborListPoints],
        systems: Table[SystemId, NeighborListSystems],
        *,
        queried_keys: Index[ParticleId] | None = None,
    ) -> Edges[Literal[2]]: ...
    def __call__(
        self,
        keys: Table[ParticleId, NeighborListPoints],
        systems: Table[SystemId, NeighborListSystems],
        *,
        queries: Table[ParticleId, NeighborListPoints] | None = None,
        queried_keys: Index[ParticleId] | None = None,
    ) -> Edges[Literal[2]]:
        nl = self._choose(keys.size, systems.size)
        if queries is not None:
            return nl(keys, systems, queries=queries)
        if queried_keys is not None:
            return nl(keys, systems, queried_keys=queried_keys)
        # CUDA setup can only raise the cost of a cell search. Reconsider it
        # only for an eligible full graph, never for a query or a cached list.
        if (
            not isinstance(nl, CellListNeighborList)
            or nl.cache is not None
            or keys.size > MAX_MASK_PARTICLES
            or not supports_cuda(nl, keys, systems)
        ):
            return nl(keys, systems)
        dense = self._choose(keys.size, systems.size, cuda=True)
        if not isinstance(dense, DenseNearestNeighborList) or not supports_cuda(
            dense, keys, systems
        ):
            return nl(keys, systems)

        # Only the implicit mask can reserve the worst-case join without
        # allocating all pairs. Keep the cell buffers and repair lenses intact.
        width = dense.avg_candidates.size
        if width < keys.size:
            factor = math.ceil(keys.size / width)
            dense = DenseNearestNeighborList(
                avg_candidates=dense.avg_candidates.multiply(factor),
                avg_image_candidates=dense.avg_image_candidates.multiply(factor),
                avg_edges=dense.avg_edges,
                cutoffs=dense.cutoffs,
            )
        return jax.lax.platform_dependent(
            cuda=lambda: dense(keys, systems),
            default=lambda: build_radius_graph(
                nl, keys, systems, queries=None, queried_keys=None
            ),
        )
