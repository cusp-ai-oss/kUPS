# Copyright 2024-2026 Cusp AI
# SPDX-License-Identifier: Apache-2.0

"""Refinement neighbor lists that post-process precomputed edges.

These let one expensive base neighbor list be shared across multiple potentials
with different masking rules
([`RefineMaskNeighborList`][kups.core.neighborlist.refine.RefineMaskNeighborList])
or tighter cutoffs
([`RefineCutoffNeighborList`][kups.core.neighborlist.refine.RefineCutoffNeighborList]).
"""

from __future__ import annotations

from typing import Literal, overload

import jax.numpy as jnp

from kups.core import units
from kups.core.capacity import Capacity
from kups.core.data import Index, Table
from kups.core.neighborlist.compact import MaskOnlyCompactor, ReduceCompactor
from kups.core.neighborlist.edges import Edges
from kups.core.neighborlist.masks import (
    DistanceCutoffMask,
    ExclusionMask,
    InBoundsMask,
    InclusionMatchMask,
    TouchesQueriedKeysMask,
)
from kups.core.neighborlist.pipeline import Pipeline
from kups.core.neighborlist.types import (
    CandidateBatch,
    NeighborListPoints,
    NeighborListSystems,
    PipelineContext,
)
from kups.core.neighborlist.verlet import FollowWrapsSelector, SkinReference
from kups.core.typing import ParticleId, SystemId
from kups.core.utils.jax import dataclass, jit


@dataclass
class PrecomputedEdgesSelector:
    """Selector that returns precomputed ``Edges`` with the shifts they carry.

    Precomputed edges index ``keys``, or for a bipartite ``queries`` call the
    union of ``keys`` and ``queries``, matching the neighbor-list convention.

    Attributes:
        candidates: Precomputed edges.
    """

    candidates: Edges[Literal[2]]

    def __call__(self, ctx: PipelineContext) -> CandidateBatch[Literal[2]]:
        edges = Edges(
            self.candidates.indices.update_labels(ctx.edge_keys),
            self.candidates.shifts,
        )
        return CandidateBatch(
            edges=edges,
            is_minimum_image=jnp.ones((len(self.candidates),), dtype=bool),
        )


def _resolve_precomputed_inputs(
    keys: Table[ParticleId, NeighborListPoints],
    queries: Table[ParticleId, NeighborListPoints] | None,
    queried_keys: Index[ParticleId] | None,
) -> tuple[
    Table[ParticleId, NeighborListPoints],
    Table[ParticleId, NeighborListPoints] | None,
]:
    """Return the tables that precomputed refine candidates address."""
    assert queries is None or queried_keys is None, (
        "Refine neighbor lists cannot combine queries with queried_keys."
    )
    return keys, queries


@dataclass
class RefineMaskNeighborList:
    """Refine a precomputed neighbor list by applying inclusion/exclusion masks.

    This neighbor list takes an existing set of candidate edges and filters them
    based on segmentation masks, without recomputing distances. Enables sharing
    a single base neighbor list across multiple potentials with different
    interaction rules.

    **Key benefit**: Compute expensive neighbor list once, apply different masks
    for different potentials (e.g., Lennard-Jones excludes 1-4 interactions,
    Coulomb has different exclusions).

    Attributes:
        candidates: Precomputed edges to refine

    Use cases:
        - Multiple potentials sharing one neighbor list with different exclusions
        - Excluding bonded pairs (1-2, 1-3, 1-4) from non-bonded interactions
        - Applying group-specific interaction rules
        - Multi-scale simulations with different interaction levels

    Example:
        ```python
        # Compute base neighbor list once
        base_edges = base_nl(particles, cells)

        # Share across potentials with different masks
        lj_nl = RefineMaskNeighborList(candidates=base_edges)
        lj_edges = lj_nl(lj_particles, cells)  # 1-4 exclusions

        coulomb_nl = RefineMaskNeighborList(candidates=base_edges)
        coulomb_edges = coulomb_nl(coulomb_particles, cells)  # 1-2 exclusions only
        ```
    """

    candidates: Edges[Literal[2]]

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

    @jit
    def __call__(
        self,
        keys: Table[ParticleId, NeighborListPoints],
        systems: Table[SystemId, NeighborListSystems],
        *,
        queries: Table[ParticleId, NeighborListPoints] | None = None,
        queried_keys: Index[ParticleId] | None = None,
    ) -> Edges[Literal[2]]:
        resolved_keys, resolved_queries = _resolve_precomputed_inputs(
            keys, queries, queried_keys
        )
        pipeline = Pipeline[Literal[2]](
            selector=PrecomputedEdgesSelector(self.candidates),
            masks=(
                InBoundsMask(),
                InclusionMatchMask(),
                TouchesQueriedKeysMask(),
                ExclusionMask(),
            ),
            compactor=MaskOnlyCompactor(),
        )
        if resolved_queries is not None:
            return pipeline(resolved_keys, systems, queries=resolved_queries)
        return pipeline(resolved_keys, systems, queried_keys=queried_keys)


@dataclass
class RefineCutoffNeighborList:
    """Refine precomputed edges by re-checking distances with new cutoffs.

    This neighbor list takes an existing set of candidate edges and filters them
    by computing actual distances and comparing to cutoffs. Enables sharing a
    single conservative neighbor list across multiple potentials with different
    cutoff distances.

    **Key benefit**: Compute expensive neighbor list once with maximum cutoff,
    then refine for each potential with its specific cutoff (e.g., Lennard-Jones
    at 10 Å, Coulomb at 15 Å).

    Candidates keep their periodic images: each stored shift follows the wraps
    of its particles since ``reference``, so a base list with several images
    of a pair returns each of them once. Particles may have moved by less than
    half a cell since ``reference``.

    Attributes:
        candidates: Precomputed edges to refine (should be conservative/over-inclusive).
        reference: Positions and cells that ``candidates`` were computed from.
        avg_edges: Capacity for output edge array.
        cutoffs: Per-system cutoff distances used by this refinement.

    Example:
        ```python
        # Compute base neighbor list once with maximum cutoff
        max_cutoff = 15.0 * u.angstrom  # Maximum of all potential cutoffs
        base_edges = base_nl(particles, cells)
        reference = SkinReference(particles.data.positions, cells.data.cell)

        # Share across potentials with different cutoffs
        lj_nl = RefineCutoffNeighborList(
            base_edges, reference, avg_edges=cap1, cutoffs=lj_cutoffs
        )
        lj_edges = lj_nl(particles, cells)  # LJ cutoff

        coulomb_nl = RefineCutoffNeighborList(
            base_edges, reference, avg_edges=cap2, cutoffs=coulomb_cutoffs
        )
        coulomb_edges = coulomb_nl(particles, cells)  # Coulomb cutoff
        ```
    """

    candidates: Edges[Literal[2]]
    reference: SkinReference
    avg_edges: Capacity[int]
    cutoffs: Table[SystemId, units.Length]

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

    @jit
    def __call__(
        self,
        keys: Table[ParticleId, NeighborListPoints],
        systems: Table[SystemId, NeighborListSystems],
        *,
        queries: Table[ParticleId, NeighborListPoints] | None = None,
        queried_keys: Index[ParticleId] | None = None,
    ) -> Edges[Literal[2]]:
        resolved_keys, resolved_queries = _resolve_precomputed_inputs(
            keys, queries, queried_keys
        )
        query_size = (
            queried_keys.size
            if queried_keys is not None
            else (queries.size if queries is not None else keys.size)
        )
        cutoffs = Table.broadcast_to(self.cutoffs, systems)
        pipeline = Pipeline[Literal[2]](
            selector=FollowWrapsSelector(self.candidates, self.reference),
            masks=(
                InBoundsMask(),
                InclusionMatchMask(),
                DistanceCutoffMask(cutoffs=cutoffs),
                TouchesQueriedKeysMask(),
                ExclusionMask(),
            ),
            compactor=ReduceCompactor(avg_edges=self.avg_edges.multiply(query_size)),
        )
        if resolved_queries is not None:
            return pipeline(resolved_keys, systems, queries=resolved_queries)
        return pipeline(resolved_keys, systems, queried_keys=queried_keys)
