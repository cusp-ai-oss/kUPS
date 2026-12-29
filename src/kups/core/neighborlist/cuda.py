# Copyright 2024-2026 Cusp AI
# SPDX-License-Identifier: Apache-2.0

"""Search stable query ranges without expanding the dense or cell-list join."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Literal, NewType

import jax
import jax.numpy as jnp
from jax import Array

from kups.core import units
from kups.core.assertion import runtime_assert
from kups.core.capacity import Capacity
from kups.core.cell import AnyPeriodicity
from kups.core.data import Index, Table
from kups.core.neighborlist.common import (
    candidate_image_counts,
    required_image_capacity,
)
from kups.core.neighborlist.edges import Edges
from kups.core.neighborlist.pipeline import prepare_context
from kups.core.neighborlist.types import NeighborListPoints, NeighborListSystems
from kups.core.typing import ParticleId, SystemId
from kups.core.utils import cuda
from kups.core.utils.jax import dataclass, field
from kups.core.utils.subselect import segment_ranges

if TYPE_CHECKING:
    from kups.core.neighborlist.cell_list import CellListNeighborList
    from kups.core.neighborlist.dense import DenseNearestNeighborList

_SOURCE = Path(__file__).with_suffix(".cu")
# Bound the symmetric bit matrix to 32 MiB.
MAX_MASK_PARTICLES = 16_384
NeighborCounts = NewType("NeighborCounts", Array)


@dataclass
class CudaCandidates:
    """Inputs shared by the dense and range-based CUDA searches.

    Attributes:
        positions: Fractional coordinates.
        metadata: Inclusion ID, exclusion ID, query start and exclusive end per key.
        geometry: Row-major cell matrix and squared cutoff per key.
        queries: Particle indices in stable segment order.
        periodic: Periodic axes.
    """

    positions: Array
    metadata: Array
    geometry: Array
    queries: Array
    periodic: AnyPeriodicity = field(static=True)

    def __post_init__(self) -> None:
        n = len(self.positions)
        if self.positions.shape != (n, 3) or not 0 < n <= 65536:
            raise ValueError("Expected (N, 3) positions with 1 <= N <= 65536")
        if self.metadata.shape != (n, 4) or self.geometry.shape != (n, 10):
            raise ValueError("Expected (N, 4) metadata and (N, 10) geometry")
        if self.queries.ndim != 1 or not 0 < self.queries.size < 2**31:
            raise ValueError("Expected a flat list of query slots")
        if self.queries.dtype != jnp.int32 or self.metadata.dtype != jnp.int32:
            raise TypeError("Query indices and metadata must be int32")
        dtype = self.positions.dtype
        if dtype not in (jnp.float32, jnp.float64) or self.geometry.dtype != dtype:
            raise TypeError("Expected matching float32 or float64 precision")

    def _launch(
        self,
        name: str,
        *inputs: Array,
        out: Array,
        grid: int | tuple[int, int, int] | None = None,
    ) -> Array:
        n = len(self.positions)
        mask = sum(int(p) << k for k, p in enumerate(self.periodic))
        # Indices are discrete. JAX differentiates the vectors downstream.
        return cuda.cuda_call(
            _SOURCE,
            name,
            *jax.lax.stop_gradient(inputs),
            grid=(n + 3) // 4 if grid is None else grid,
            block=128,
            out=out,
            defines=(
                f"KUPS_EPSILON={float(jnp.finfo(jnp.float32).eps)}f",
                f"KUPS_REAL={'float' if self.positions.dtype == jnp.float32 else 'double'}",
                f"KUPS_PERIODIC={mask}",
                f"KUPS_N={n}",
                f"KUPS_QUERY_SIZE={self.queries.size}",
            ),
        )

    @property
    def _inputs(self) -> tuple[Array, Array, Array, Array, Array]:
        packed = self.positions
        if packed.dtype == jnp.float64:
            # The filter bounds rounding only on [-1, 1]. Mark other values
            # before the cast so they always take the original double path.
            packed = jnp.where(jnp.abs(packed) <= 1, packed, 2).astype(jnp.float32)
        return self.positions, packed, self.metadata, self.geometry, self.queries

    def count_neighbors(self) -> NeighborCounts:
        """Count the retained neighbors of each key."""
        counts = jnp.zeros(len(self.positions), jnp.int32)
        return NeighborCounts(
            self._launch("count_neighbors", *self._inputs, out=counts)
        )

    def _buffers(
        self, counts: NeighborCounts, capacity: Capacity[int]
    ) -> tuple[Array, Array]:
        """Check the full count before clipping writes to the output buffer."""
        n = len(self.positions)
        if counts.dtype != jnp.int32:
            raise TypeError("Neighbor counts must be int32")
        if counts.shape != (n,) or not 0 <= capacity.size < 2**31:
            raise ValueError("Expected one count per key and valid int32 capacity")
        offsets = jnp.cumulative_sum(counts, dtype=int, include_initial=True)
        capacity = capacity.generate_assertion(offsets[-1])
        pairs = jnp.full((capacity.size, 2), n, jnp.int32)
        offsets = jnp.clip(offsets, 0, capacity.size).astype(jnp.int32)
        return offsets, pairs

    def write_neighbors(
        self, counts: NeighborCounts, *, capacity: Capacity[int]
    ) -> Array:
        """Repeat the query traversal to write the retained pairs in order."""
        offsets, pairs = self._buffers(counts, capacity)
        if not pairs.size:
            return pairs
        return self._launch("write_neighbors", *self._inputs, offsets, out=pairs)

    def symmetric_pairs(self, capacity: Capacity[int]) -> Array:
        """Visit each unordered dense pair once and unpack both directed rows."""
        n = len(self.positions)
        if self.queries.shape != (n,):
            raise ValueError("Expected a permutation of the dense keys")
        tiles = (n + 31) // 32
        masks = self._launch(
            "dense_masks",
            *self._inputs,
            grid=(tiles, (tiles + 3) // 4, 1),
            out=jnp.zeros((tiles, n), jnp.uint32),
        )
        counts = jax.lax.population_count(masks).sum(axis=0, dtype=jnp.int32)
        offsets, pairs = self._buffers(NeighborCounts(counts), capacity)
        if not pairs.size:
            return pairs
        return self._launch(
            "dense_write",
            self.queries,
            masks,
            offsets,
            grid=(n + 127) // 128,
            out=pairs,
        )


def supports_cuda(
    nl: DenseNearestNeighborList | CellListNeighborList,
    keys: Table[ParticleId, NeighborListPoints],
    systems: Table[SystemId, NeighborListSystems],
) -> bool:
    """Check the static requirements for a single-image CUDA self graph."""
    n = keys.size
    dtype = keys.data.positions.dtype
    if (
        not cuda.cuda_available()
        or not systems.size
        or not 0 < n <= 65536
        or nl.avg_image_candidates.size != nl.avg_candidates.size
        or nl.avg_edges.size * n >= 2**31
        or not 0 < nl.avg_candidates.size * n < 2**31
        or dtype not in (jnp.float32, jnp.float64)
        or nl.cutoffs.data.dtype != dtype
    ):
        return False
    # Changing units before vs. after squaring can reverse a strict cutoff.
    frame = systems.data.cell.frame.materialize()
    return (
        frame.unit == units.active_base().unit(units.LENGTH)
        and frame.matrix.array.dtype == dtype
        and frame.inverse_matrix.array.dtype == dtype
    )


def cuda_edges(
    nl: DenseNearestNeighborList | CellListNeighborList,
    keys: Table[ParticleId, NeighborListPoints],
    systems: Table[SystemId, NeighborListSystems],
    *,
    dense_mask: bool = False,
) -> Edges[Literal[2]]:
    """Build an eligible CUDA self graph in stable query order."""
    n = keys.size
    ctx = prepare_context(keys, None, systems, None)
    selector = nl.selector(n, systems)
    capacity = nl.avg_edges.multiply(n)
    ids, targets, num_segments = selector.segments(ctx)
    points = ctx.keys.data
    cell = systems.data.cell
    cuts = selector.cutoffs
    starts, lengths = segment_ranges(ids, targets.ravel(), num_segments)
    offsets = jnp.cumulative_sum(lengths, include_initial=True)
    if n * n > jnp.iinfo(offsets.dtype).max:
        runtime_assert((offsets >= 0).all(), "Candidate count exceeds the index range")
    candidates = selector.max_candidates.generate_assertion(offsets[-1])
    # Only subselect truncates its input. A dense mask counts every pair,
    # even on overflow, so both candidate limits can be repaired together.
    if not dense_mask:
        lengths = jnp.diff(jnp.clip(offsets, 0, candidates.size))
    images = systems.set_data(candidate_image_counts(cell, cuts.data).prod(-1))[
        points.system
    ]
    required = required_image_capacity(
        candidates.size, (images * lengths).sum(), ((images > 1) & (lengths > 0)).any()
    )
    selector.max_image_candidates.generate_assertion(required)

    order = jnp.argsort(targets.ravel()) // targets.shape[1]
    lengths = jnp.where(points.inclusion.valid_mask, lengths, 0)
    metadata = jnp.stack(
        (
            points.inclusion.indices_in(points.inclusion.keys),
            points.exclusion.indices_in(points.exclusion.keys),
            starts,
            starts + lengths,
        ),
        axis=1,
    )
    frames = systems.map_data(lambda s: s.cell.frame.materialize())[points.system]
    cutoff_sq = (cuts[points.system] ** 2).to(frames.unit**2)
    geometry = jnp.concatenate(
        (frames.matrix.array.reshape(n, 9), cutoff_sq[:, None]), axis=1
    )
    search = CudaCandidates(
        points.positions,
        metadata.astype(jnp.int32),
        geometry,
        order.astype(jnp.int32),
        cell.periodic,
    )
    if dense_mask and n <= MAX_MASK_PARTICLES:
        pairs = search.symmetric_pairs(capacity)
    else:
        pairs = search.write_neighbors(search.count_neighbors(), capacity=capacity)
    i, j = pairs.T
    shifts = cell.minimum_image_shifts(points.positions[i] - points.positions[j])
    indices = Index(keys.keys, pairs.astype(int), _cls=keys.cls)
    return Edges(indices, jnp.where((i < n)[:, None], shifts, 0)[:, None, :])
