# Copyright 2024-2026 Cusp AI
# SPDX-License-Identifier: Apache-2.0

"""Pipeline runner: selector → mask sequence → compactor → postprocessors.

A [`Pipeline[D]`][kups.core.neighborlist.pipeline.Pipeline] is the
modularized form of a neighbor list. Concrete public NL classes
(``CellListNeighborList``, ``DenseNearestNeighborList``, etc.) build and run
a ``Pipeline`` internally inside their ``__call__``.
"""

from __future__ import annotations

from typing import Literal, overload

import jax.numpy as jnp
from jax import Array

from kups.core.data import Index, Table
from kups.core.neighborlist.compact import ReduceCompactor
from kups.core.neighborlist.edges import Edges
from kups.core.neighborlist.masks import (
    DistanceCutoffMask,
    ExclusionMask,
    InBoundsMask,
    InclusionMatchMask,
    QueriedKeysDedupMask,
)
from kups.core.neighborlist.postprocess import MirrorPairEdges
from kups.core.neighborlist.types import (
    CandidateBatch,
    CandidateSelector,
    Compactor,
    FractionalPoints,
    Mask,
    NeighborListPoints,
    NeighborListSystems,
    PipelineContext,
    Postprocessor,
    SelectableNeighborList,
)
from kups.core.typing import ExclusionId, InclusionId, ParticleId, SystemId
from kups.core.utils.jax import dataclass, field


@dataclass
class Pipeline[D: int]:
    """Selector → mask sequence → compactor → postprocessors.

    Attributes:
        selector: Produces a ``CandidateBatch[D]`` (handles PBC replication).
        masks: Tuple of mask criteria over ``CandidateBatch[D]``; results
            are conjuncted via ``&``.
        compactor: Produces compacted ``Edges[D]`` from the accumulated mask.
        postprocessors: Edge transforms applied sequentially after compaction.
    """

    selector: CandidateSelector[D]
    masks: tuple[Mask[D], ...] = field(static=True)
    compactor: Compactor[D]
    postprocessors: tuple[Postprocessor[D], ...] = field(default=(), static=True)

    @overload
    def __call__(
        self,
        keys: Table[ParticleId, NeighborListPoints],
        systems: Table[SystemId, NeighborListSystems],
        *,
        queries: Table[ParticleId, NeighborListPoints],
    ) -> Edges[D]: ...
    @overload
    def __call__(
        self,
        keys: Table[ParticleId, NeighborListPoints],
        systems: Table[SystemId, NeighborListSystems],
        *,
        queried_keys: Index[ParticleId] | None = None,
    ) -> Edges[D]: ...
    def __call__(
        self,
        keys: Table[ParticleId, NeighborListPoints],
        systems: Table[SystemId, NeighborListSystems],
        *,
        queries: Table[ParticleId, NeighborListPoints] | None = None,
        queried_keys: Index[ParticleId] | None = None,
    ) -> Edges[D]:
        batch, keep, ctx = select_candidates(
            keys,
            systems,
            self.selector,
            self.masks,
            queries=queries,
            queried_keys=queried_keys,
        )
        edges = self.compactor(keep, batch, ctx)
        for postprocessor in self.postprocessors:
            edges = postprocessor(edges, ctx)
        return edges


def build_radius_graph(
    neighborlist: SelectableNeighborList[Literal[2]],
    keys: Table[ParticleId, NeighborListPoints],
    systems: Table[SystemId, NeighborListSystems],
    *,
    queries: Table[ParticleId, NeighborListPoints] | None,
    queried_keys: Index[ParticleId] | None,
) -> Edges[Literal[2]]:
    """Share cutoff, group masks and update symmetry across radius selectors."""
    assert queries is None or queried_keys is None, (
        "Neighbor-list calls cannot combine queries with queried_keys. "
        "Use queried_keys for self-graph updates, or queries for bipartite queries."
    )
    query_size = (
        queried_keys.size
        if queried_keys is not None
        else (queries.size if queries is not None else keys.size)
    )
    pipeline = Pipeline[Literal[2]](
        selector=neighborlist.selector(query_size, systems),
        masks=(
            InBoundsMask(),
            InclusionMatchMask(),
            QueriedKeysDedupMask(),
            DistanceCutoffMask(neighborlist.cutoffs),
            ExclusionMask(),
        ),
        compactor=ReduceCompactor(neighborlist.avg_edges.multiply(query_size)),
        postprocessors=(MirrorPairEdges(),),
    )
    if queries is not None:
        return pipeline(keys, systems, queries=queries)
    return pipeline(keys, systems, queried_keys=queried_keys)


def select_candidates[D: int](
    keys: Table[ParticleId, NeighborListPoints],
    systems: Table[SystemId, NeighborListSystems],
    selector: CandidateSelector[D],
    masks: tuple[Mask[D], ...],
    *,
    queries: Table[ParticleId, NeighborListPoints] | None = None,
    queried_keys: Index[ParticleId] | None = None,
) -> tuple[CandidateBatch[D], Array, PipelineContext]:
    """Prepare and mask candidates, returning the batch, keep mask and context.

    Both graph pipelines and pair evaluators use this selection phase; the
    latter retain image flags when compacting the result.
    """
    ctx = prepare_context(keys, queries, systems, queried_keys)
    batch = selector(ctx)
    keep = jnp.ones((len(batch.edges),), dtype=bool)
    for mask in masks:
        keep &= mask(batch, ctx)
    return batch, keep, ctx


@dataclass
class _FractionalParticles:
    """The particle fields a pipeline reads, with positions in fractional coords.

    Attributes:
        positions: Cell-relative positions, ``(n, 3)``.
        system: System each particle belongs to.
        inclusion: Inclusion group of each particle.
        exclusion: Exclusion group of each particle.
    """

    positions: Array
    system: Index[SystemId]
    inclusion: Index[InclusionId]
    exclusion: Index[ExclusionId]


def prepare_context(
    keys: Table[ParticleId, NeighborListPoints],
    queries: Table[ParticleId, NeighborListPoints] | None,
    systems: Table[SystemId, NeighborListSystems],
    queried_keys: Index[ParticleId] | None,
) -> PipelineContext:
    """Transform positions to fractional coords and resolve ``queried_keys``."""
    assert queries is None or queried_keys is None, (
        "Neighbor-list calls cannot combine queries with queried_keys. "
        "Use queried_keys for self-graph updates, or queries for bipartite queries."
    )
    frames = systems.map_data(lambda s: s.cell.frame.materialize())

    def fractional(
        points: Table[ParticleId, NeighborListPoints],
    ) -> Table[ParticleId, FractionalPoints]:
        frame = frames[points.data.system]
        return points.map_data(
            lambda p: _FractionalParticles(
                positions=frame.to_fractional(p.positions),
                system=p.system,
                inclusion=p.inclusion,
                exclusion=p.exclusion,
            )
        )

    return PipelineContext(
        keys=fractional(keys),
        queries=fractional(queries) if queries is not None else None,
        systems=systems,
        queried_keys=(
            queried_keys.update_labels(keys.keys) if queried_keys is not None else None
        ),
    )
