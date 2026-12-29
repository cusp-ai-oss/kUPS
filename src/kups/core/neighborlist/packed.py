# Copyright 2024-2026 Cusp AI
# SPDX-License-Identifier: Apache-2.0

"""Source rows of a CUDA skin list, in build order."""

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
    """Store a 16-bit target and three base-32 image digits per pair.

    Attributes:
        keys: Particle labels in row order.
        offsets: Start of each row and the start of trailing padding.
        codes: Target and image in each occupied slot.
    """

    keys: tuple[ParticleId, ...] = field(static=True)
    offsets: Array
    codes: Array

    def __len__(self) -> int:
        return self.codes.size

    @staticmethod
    @jit
    def pack(edges: Edges[Literal[2]]) -> tuple[PackedRows, Array]:
        """Return rows and whether they reproduce every slot exactly."""
        keys = edges.indices.keys
        n = len(keys)
        assert 0 < n <= 65536 and 0 < len(edges) < 2**30
        i, j = edges.indices.raw_indices.T
        shifts = edges.shifts[:, 0]
        valid = (
            jnp.all(i[:-1] <= i[1:])
            & jnp.all((i >= 0) & (i <= n) & (j >= 0) & (j <= n) & ((i < n) == (j < n)))
            & jnp.all((shifts >= -16) & (shifts < 16) & (shifts == jnp.round(shifts)))
            & jnp.all((i[:, None] < n) | (shifts == 0))
        )
        x, y, z = (shifts.astype(jnp.int32) + 16).T
        image = x + 32 * (y + 32 * z)
        codes = j.astype(jnp.uint32) + 65536 * image.astype(jnp.uint32)
        offsets = jnp.searchsorted(i, jnp.arange(n + 1)).astype(jnp.uint32)
        return PackedRows(keys, offsets, codes), valid

    @jit
    def unpack(self) -> Edges[Literal[2]]:
        """Restore the original edges for queries, compaction and capacity repair."""
        slots = jnp.arange(len(self), dtype=jnp.uint32)
        i = jnp.searchsorted(self.offsets[1:], slots, side="right").astype(jnp.int64)
        n = len(self.keys)
        j = jnp.where(i < n, self.codes % 65536, n).astype(jnp.int64)
        digits = (self.codes[:, None] // 65536) // jnp.array([1, 32, 1024], jnp.uint32)
        shifts = jnp.where(i[:, None] < n, (digits % 32).astype(jnp.float64) - 16, 0)
        return Edges(Index(self.keys, jnp.stack((i, j), axis=1)), shifts[:, None])

    def read(
        self, ctx: PipelineContext, wraps: Array, cutoffs: Table[SystemId, units.Length]
    ) -> Edges[Literal[2]]:
        """Write the masked rows directly into the two output buffers."""
        assert self.keys == ctx.edge_keys
        points = ctx.keys.data
        frame = ctx.systems.data.cell.frame.materialize()
        n, m = len(self.keys), len(self)
        assert self.offsets.shape == (n + 1,) and self.codes.shape == (m,)
        assert self.offsets.dtype == self.codes.dtype == jnp.uint32
        assert points.positions.shape == wraps.shape == (n, 3)
        assert points.positions.dtype == wraps.dtype == jnp.float64
        ids = jnp.where(
            points.inclusion.valid_mask,
            points.system.indices_in(ctx.systems.keys),
            ctx.systems.size,
        )
        inputs = (
            self.offsets,
            self.codes,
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
        return Edges(Index(self.keys, pairs), shifts)
