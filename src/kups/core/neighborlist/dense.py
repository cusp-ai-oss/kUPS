# Copyright 2024-2026 Cusp AI
# SPDX-License-Identifier: Apache-2.0

"""Dense O(N²/K²) neighbor list respecting system boundaries."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal, Protocol, overload

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from kups.core import units
from kups.core.capacity import Capacity, LensCapacity
from kups.core.data import Index, Table, subselect
from kups.core.lens import Lens, lens
from kups.core.neighborlist.common import (
    Candidates,
    candidate_image_counts,
    lift_query_candidates,
    real_distance_sq,
    replicate_for_images,
    required_image_capacity,
)
from kups.core.neighborlist.cuda import cuda_edges, supports_cuda
from kups.core.neighborlist.edges import Edges
from kups.core.neighborlist.pipeline import build_radius_graph
from kups.core.neighborlist.types import (
    CandidateBatch,
    FractionalPoints,
    IsNeighborListState,
    NeighborListPoints,
    NeighborListSystems,
    PipelineContext,
)
from kups.core.typing import ParticleId, SystemId
from kups.core.utils.jax import dataclass, is_traced
from kups.core.utils.ops import first_true_indices
from kups.core.utils.segment import bincount

if TYPE_CHECKING:
    from kups.core.neighborlist.all_dense import AllDenseNearestNeighborList

# Limit the working set of the CPU distance calculation.
_TILE_PAIRS = 16_384


class IsDenseNeighborlistParams(Protocol):
    """Protocol for parameters required by ``DenseNearestNeighborList``."""

    @property
    def avg_candidates(self) -> int: ...
    @property
    def avg_edges(self) -> int: ...
    @property
    def avg_image_candidates(self) -> int: ...


def _dense_segments(
    keys: Table[ParticleId, FractionalPoints],
    queries: Table[ParticleId, FractionalPoints],
    systems: Table[SystemId, NeighborListSystems],
) -> tuple[Array, Array, int]:
    # A query's own system vocabulary can be a subset of the keys' vocabulary.
    ids = keys.data.system.indices_in(systems.keys)
    targets = ids if queries is keys else queries.data.system.indices_in(systems.keys)
    return ids, targets[:, None], systems.size


def _dense_subselect(
    keys: Table[ParticleId, FractionalPoints],
    queries: Table[ParticleId, FractionalPoints],
    systems: Table[SystemId, NeighborListSystems],
    max_num_candidates: Capacity[int],
) -> Candidates:
    ids, targets, size = _dense_segments(keys, queries, systems)
    selection_result = subselect(
        ids, targets.ravel(), output_buffer_size=max_num_candidates, num_segments=size
    )
    return Candidates(
        key_idx=Index(keys.keys, selection_result.scatter_idxs, _cls=keys.cls),
        query_idx=Index(queries.keys, selection_result.gather_idxs, _cls=queries.cls),
    )


@dataclass
class DenseSelector:
    """Selector for the per-system dense ``O(N²/K²)`` algorithm.

    Attributes:
        cutoffs: Cutoff distance per system.
        max_candidates: Buffer size for same-system candidate pairs.
        max_image_candidates: Buffer size for candidate pairs after replication
            over periodic images.
    """

    cutoffs: Table[SystemId, units.Length]
    max_candidates: Capacity[int]
    max_image_candidates: Capacity[int]

    def segments(self, ctx: PipelineContext) -> tuple[Array, Array, int]:
        """Group keys and queries by system."""
        return _dense_segments(ctx.keys, ctx.query_table, ctx.systems)

    def __call__(self, ctx: PipelineContext) -> CandidateBatch[Literal[2]]:
        query = ctx.query_table
        candidates = _dense_subselect(
            ctx.keys, query, ctx.systems, max_num_candidates=self.max_candidates
        )
        candidates = lift_query_candidates(candidates, ctx)
        return replicate_for_images(
            candidates,
            ctx.keys,
            ctx.edge_query_table,
            ctx.systems,
            self.cutoffs,
            self.max_image_candidates,
        )


@dataclass
class DenseNearestNeighborList:
    """Dense O(N²) neighbor list respecting system boundaries.

    This implementation generates all particle pairs within each system
    separately, avoiding cross-system interactions. Efficient when the cutoff
    is comparable to the box size (cutoff/box ~ 1).

    Complexity: O(N² / K²) where N is total particles and K is number of systems.

    Attributes:
        avg_candidates: Capacity for candidate pair storage.
        avg_edges: Capacity for final edge array.
        avg_image_candidates: Capacity for image candidate pairs.
        cutoffs: Per-system cutoff distances used by this neighbor list.

    When to use:
        - When cutoff/box_size ~ 1 (cutoff comparable to box dimensions)
        - Small box relative to cutoff (few cells would fit)
        - Non-periodic systems

    Example:
        ```python
        # Example: 15 Å cutoff in 20 Å box → cutoff/box = 0.75
        nl = DenseNearestNeighborList.new(state, lens(lambda s: s.nl_params), cutoffs)

        # Or, if the state implements IsNeighborListState:
        nl = DenseNearestNeighborList.from_state(state, cutoffs)

        edges = nl(particles, systems)
        ```
    """

    avg_candidates: Capacity[int]
    avg_edges: Capacity[int]
    avg_image_candidates: Capacity[int]
    cutoffs: Table[SystemId, units.Length]

    @classmethod
    def new[S](
        cls,
        state: S,
        lens: Lens[S, IsDenseNeighborlistParams],
        cutoffs: Table[SystemId, units.Length],
    ) -> DenseNearestNeighborList:
        params = lens.get(state)
        return DenseNearestNeighborList(
            avg_candidates=LensCapacity(
                params.avg_candidates, lens.focus(lambda x: x.avg_candidates)
            ),
            avg_edges=LensCapacity(params.avg_edges, lens.focus(lambda x: x.avg_edges)),
            avg_image_candidates=LensCapacity(
                params.avg_image_candidates,
                lens.focus(lambda x: x.avg_image_candidates),
            ),
            cutoffs=cutoffs,
        )

    @classmethod
    def from_state(
        cls,
        state: IsNeighborListState[IsDenseNeighborlistParams],
        cutoffs: Table[SystemId, units.Length],
    ) -> DenseNearestNeighborList:
        return cls.new(state, lens(lambda s: s.neighborlist_params), cutoffs)

    def selector(
        self, query_size: int, systems: Table[SystemId, NeighborListSystems]
    ) -> DenseSelector:
        """Build the candidate selector shared by graph and pair evaluation."""
        return DenseSelector(
            cutoffs=Table.broadcast_to(self.cutoffs, systems),
            max_candidates=self.avg_candidates.multiply(query_size),
            max_image_candidates=self.avg_image_candidates.multiply(query_size),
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
        def fallback() -> Edges[Literal[2]]:
            return build_dense_graph(
                self,
                keys,
                systems,
                avg_candidates=self.avg_candidates,
                queries=queries,
                queried_keys=queried_keys,
            )

        # Eager capacity repairs can enable multiple images during the call.
        jax_limit = 4096 if keys.data.positions.dtype == jnp.float64 else 2048
        if (
            queries is not None
            or queried_keys is not None
            or (systems.size == 1 and keys.size <= jax_limit)
            or not is_traced(keys.data.positions)
            or not supports_cuda(self, keys, systems)
        ):
            return fallback()
        dense_mask = _fits_dense_mask(keys.size, self.avg_candidates.size, 4)
        return jax.lax.platform_dependent(
            cuda=lambda: cuda_edges(self, keys, systems, dense_mask=dense_mask),
            default=fallback,
        )


def _fits_dense_mask(n: int, width: int, max_expansion: int) -> bool:
    return 2 <= n <= max_expansion * width and n * n <= jnp.iinfo(jnp.int32).max


def _packed_indices(keep: Array, capacity: Capacity[int]) -> tuple[Array, Array]:
    """Expand occupied bytes in row order, scanning one count per eight pairs."""
    packed = jnp.packbits(keep.ravel(), bitorder="little")
    counts = jax.lax.population_count(packed).astype(jnp.int32)
    ends = jnp.cumsum(counts, dtype=jnp.int32)
    size = capacity.generate_assertion(ends[-1].astype(int)).size
    byte = jnp.repeat(
        jnp.arange(packed.size, dtype=jnp.int32), counts, total_repeat_length=size
    )
    # Each table row lists the set bit positions of a byte in ascending order.
    bits = np.unpackbits(
        np.arange(256, dtype=np.uint8)[:, None], axis=1, bitorder="little"
    )
    positions = jnp.asarray(
        np.argsort(-bits.astype(np.int8), axis=1, kind="stable"), jnp.int32
    )
    slot = jnp.arange(size, dtype=jnp.int32)
    rank = slot - (ends - counts)[byte]
    flat = byte * 8 + positions[packed[byte], jnp.minimum(rank, 7)]
    return flat, slot < ends[-1]


def build_dense_graph(
    neighborlist: DenseNearestNeighborList | AllDenseNearestNeighborList,
    keys: Table[ParticleId, NeighborListPoints],
    systems: Table[SystemId, NeighborListSystems],
    *,
    avg_candidates: Capacity[int] | None = None,
    queries: Table[ParticleId, NeighborListPoints] | None,
    queried_keys: Index[ParticleId] | None,
) -> Edges[Literal[2]]:
    """Filter a dense self graph before materializing its pair indices and shifts.

    Symmetric searches expand each pair in both directions in the order
    of the stable system join. All-dense skips the system join,
    so its cross-system pairs need not have symmetric cutoffs. Keep those,
    sparse joins and replicated images on the general path.
    """
    n = keys.size
    avg_image_candidates = neighborlist.avg_image_candidates
    width = n if avg_candidates is None else avg_candidates.size
    backend = jax.default_backend()
    single_precision = keys.data.positions.dtype == jnp.float32
    # Bound the extra comparisons across systems relative to the join buffer.
    max_expansion = 2 if backend == "cpu" and single_precision else 4
    if (
        queries is not None
        or queried_keys is not None
        or (avg_candidates is None and systems.size != 1)
        or not _fits_dense_mask(n, width, max_expansion)
        or avg_image_candidates.size > width
    ):
        return build_radius_graph(
            neighborlist, keys, systems, queries=queries, queried_keys=queried_keys
        )

    points = keys.data
    cells = systems.data.cell
    cutoffs = Table.broadcast_to(neighborlist.cutoffs, systems)
    system = points.system.indices_in(systems.keys)
    counts = bincount(system, length=systems.size)
    pairs = counts * n if avg_candidates is None else counts**2
    if avg_candidates is not None:
        avg_candidates.multiply(n).generate_assertion(pairs.sum())
    images = candidate_image_counts(cells, cutoffs.data).prod(axis=-1)
    required = required_image_capacity(
        n * width, (pairs * images).sum(), ((pairs > 0) & (images > 1)).any()
    )
    image_capacity = avg_image_candidates.multiply(n).generate_assertion(required)
    if image_capacity.size > n * width:
        # An eager capacity repair can enable periodic copies during this call.
        return build_radius_graph(
            neighborlist, keys, systems, queries=None, queried_keys=None
        )

    frames = systems.map_data(lambda s: s.cell.frame.materialize())[points.system]
    positions = frames.to_fractional(points.positions)
    cutoff_sq = cutoffs[points.system] ** 2
    inclusion = points.inclusion.indices_in(points.inclusion.keys)
    exclusion = points.exclusion.indices_in(points.exclusion.keys)
    valid = points.inclusion.valid_mask

    # GPU float32 uses full rows to avoid the extra packing and mirroring.
    symmetric = not (backend == "gpu" and single_precision)
    half = n // 2
    columns = (positions, valid, inclusion, exclusion, system)
    if symmetric:
        # On an odd ring each pair occurs once in a forward half. Pad even
        # sizes with an inactive particle, then append the wraparound rows.
        pad = 2 * half + 1 - n
        columns = tuple(
            jnp.concatenate([x, jnp.zeros_like(x[:pad]), x[:half]]) for x in columns
        )

    def row(i: Array) -> Array:
        queries_xyz, active, groups, excluded, query_system = (
            (jax.lax.dynamic_slice_in_dim(x, i + 1, half) for x in columns)
            if symmetric
            else columns
        )
        keep = valid[i] & active if symmetric else valid[i]
        keep &= inclusion[i] == groups
        keep &= exclusion[i] != excluded
        if avg_candidates is not None:
            keep &= (system[i] < systems.size) & (system[i] == query_system)
        shifts = cells.minimum_image_shifts(positions[i] - queries_xyz)
        dist_sq = real_distance_sq(positions[i], queries_xyz, frames[i, None], shifts)
        hits = keep & (dist_sq < cutoff_sq[i])
        if not symmetric:
            return hits
        # Rotate the half row back to original query order before mirroring.
        return jnp.roll(jnp.pad(hits, (0, half + 1)), i + 1)[:n]

    rows = jnp.arange(n)
    if backend == "cpu" and n * half > _TILE_PAIRS:
        forward = jax.lax.map(row, rows, batch_size=max(1, _TILE_PAIRS // half))
    else:
        forward = jax.vmap(row)(rows)
    capacity = neighborlist.avg_edges.multiply(n)
    if symmetric:
        flat, present = _packed_indices(forward | forward.T, capacity)
    else:
        capacity = capacity.generate_assertion(forward.sum())
        flat = first_true_indices(forward.ravel(), capacity.size, forward.size)
        present = flat < forward.size
    i, j = (flat // n).astype(int), (flat % n).astype(int)
    indices = Index(keys.keys, jnp.stack((i, j), axis=-1), _cls=keys.cls)
    shifts = cells.minimum_image_shifts(positions[i] - positions[j])
    return Edges(
        indices.apply_mask(present[:, None]),
        jnp.where(present[:, None], shifts, 0)[:, None, :],
    )
