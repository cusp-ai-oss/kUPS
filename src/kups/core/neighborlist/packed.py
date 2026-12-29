# Copyright 2024-2026 Cusp AI
# SPDX-License-Identifier: Apache-2.0

"""Source rows of a skin list, in build order."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import jax
import jax.numpy as jnp
from jax import Array

from kups.core import units
from kups.core.data import Index, Table
from kups.core.neighborlist.edges import Edges
from kups.core.neighborlist.types import PipelineContext
from kups.core.typing import ParticleId, SystemId
from kups.core.utils import cuda
from kups.core.utils.jax import dataclass, field, jit


@dataclass
class PackedRows:
    """Store one target and three signed image shifts per pair.

    Attributes:
        targets: Target particle per slot, including padding.
        offsets: Start of each row and the start of trailing padding.
        shifts: Integer image shifts per slot.
        index_dtype: Original endpoint precision.
        shift_dtype: Original shift precision.
    """

    targets: Index[ParticleId]
    offsets: Array
    shifts: Array
    index_dtype: jnp.dtype = field(static=True)
    shift_dtype: jnp.dtype = field(static=True)

    def __len__(self) -> int:
        return self.targets.size

    @classmethod
    def from_edges(cls, edges: Edges[Literal[2]]) -> PackedRows:
        """Compress build rows, retaining wide shifts when necessary."""
        rows, valid = cls.pack(edges)
        if not valid:
            rows, valid = cls.pack(edges, wide=True)
            if not valid:
                raise ValueError("Expected sorted skin pairs with trailing padding")
        return rows

    @staticmethod
    @jit(static_argnames=("wide",))
    def pack(
        edges: Edges[Literal[2]], *, wide: bool = False
    ) -> tuple[PackedRows, Array]:
        """Return rows and whether they reproduce every slot exactly."""
        keys = edges.indices.keys
        n = len(keys)
        if max(n, len(edges)) > jnp.iinfo(jnp.uint32).max:
            raise ValueError("Skin row offsets and targets must fit uint32")
        i, j = edges.indices.raw_indices.T
        shifts = edges.shifts[:, 0]
        images = shifts if wide else shifts.astype(jnp.int8)
        valid = (
            jnp.all(i[:-1] <= i[1:])
            & jnp.all((i >= 0) & (i <= n) & (j >= 0) & (j <= n) & ((i < n) == (j < n)))
            & jnp.all(shifts == images.astype(shifts.dtype))
            & jnp.all((i[:, None] < n) | (shifts == 0))
        )
        offsets = jnp.searchsorted(i, jnp.arange(n + 1)).astype(jnp.uint32)
        targets = edges.indices.with_raw_indices(j.astype(jnp.uint32))
        return PackedRows(targets, offsets, images, i.dtype, shifts.dtype), valid

    def widen(self) -> PackedRows:
        """Retain the original shift precision for large image counts."""
        return PackedRows(
            self.targets,
            self.offsets,
            self.shifts.astype(self.shift_dtype),
            self.index_dtype,
            self.shift_dtype,
        )

    def pad(self, count: int) -> PackedRows:
        if len(self) + count > jnp.iinfo(jnp.uint32).max:
            raise ValueError("Skin row offsets must fit uint32")
        n = len(self.targets.keys)
        targets = self.targets.with_raw_indices(
            jnp.pad(self.targets.raw_indices, (0, count), constant_values=n)
        )
        return PackedRows(
            targets,
            self.offsets,
            jnp.pad(self.shifts, ((0, count), (0, 0))),
            self.index_dtype,
            self.shift_dtype,
        )

    @jit
    def unpack(self) -> Edges[Literal[2]]:
        """Restore the original edges for queries, compaction and capacity repair."""
        boundaries = jnp.append(self.offsets, jnp.uint32(len(self)))
        i = jnp.repeat(
            jnp.arange(self.offsets.size, dtype=self.index_dtype),
            jnp.diff(boundaries).astype(self.index_dtype),
            total_repeat_length=len(self),
        )
        pairs = jnp.stack(
            (i, self.targets.raw_indices.astype(self.index_dtype)), axis=1
        )
        return Edges(
            self.targets.with_raw_indices(pairs),
            self.shifts[:, None].astype(self.shift_dtype),
        )

    def read(
        self, ctx: PipelineContext, wraps: Array, cutoffs: Table[SystemId, units.Length]
    ) -> Edges[Literal[2]]:
        """Write the masked rows directly into the two output buffers."""
        assert self.targets.keys == ctx.edge_keys
        points = ctx.keys.data
        frame = ctx.systems.data.cell.frame.materialize()
        n, m = len(self.targets.keys), len(self)
        assert self.offsets.shape == (n + 1,) and self.targets.shape == (m,)
        assert self.offsets.dtype == self.targets.raw_indices.dtype == jnp.uint32
        assert self.shifts.shape == (m, 3) and self.shifts.dtype == jnp.int8
        assert points.positions.shape == wraps.shape == (n, 3)
        assert points.positions.dtype == wraps.dtype == jnp.float64
        ids = jnp.where(
            points.inclusion.valid_mask,
            points.system.indices_in(ctx.systems.keys),
            ctx.systems.size,
        )
        inputs = (
            self.offsets,
            self.targets.raw_indices,
            self.shifts,
            points.positions,
            wraps,
            ids.astype(jnp.uint32),
            frame.matrix.array,
            (cutoffs.data**2).to(frame.unit**2),
        )
        pairs, shifts = cuda.cuda_call(
            Path(__file__).with_suffix(".cu"),
            "mask_skin",
            *jax.lax.stop_gradient(inputs),
            grid=(n + 3) // 4,
            block=128,
            out=(jnp.empty((m, 2), jnp.int64), jnp.empty((m, 1, 3), jnp.float64)),
            overwrite=True,
            defines=(
                f"KUPS_N={n}",
                f"KUPS_SYSTEMS={ctx.systems.size}",
                f"KUPS_EDGES={m}",
            ),
        )
        # WORKAROUND: XLA dynamic_slice_fusion drops aliased outputs in scans.
        pairs, shifts = jax.lax.optimization_barrier((pairs, shifts))
        return Edges(self.targets.with_raw_indices(pairs), shifts)
