# Copyright 2024-2026 Cusp AI
# SPDX-License-Identifier: Apache-2.0

"""Ewald energies, caches and potential construction.

Incremental values use cached structure factors and prefactors, while
derivatives always include every current particle.
"""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING, Any, Literal, NamedTuple, Protocol

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from kups.core import units
from kups.core.cell import AnyPeriodicity, Periodic3D
from kups.core.data import Index, Table, WithIndices
from kups.core.lens import Lens, View, bind, lens
from kups.core.neighborlist import (
    EmptyNeighborList,
    NeighborList,
    all_connected_neighborlist,
)
from kups.core.patch import Accept, IdPatch, Patch, Probe, WithPatch
from kups.core.potential import (
    EMPTY,
    EMPTY_LENS,
    Potential,
    PotentialOut,
    ScaledPotential,
    SummedPotential,
)
from kups.core.typing import (
    ExclusionId,
    HasCell,
    HasCharges,
    HasPositions,
    InclusionId,
    ParticleId,
    SystemId,
)
from kups.core.utils.functools import constant, pipe
from kups.core.utils.jax import (
    astype_floating,
    dataclass,
    field,
    jit,
    no_jax_tracing,
    tree_zeros_like,
)
from kups.core.utils.kahan import KahanSummand
from kups.core.utils.math import erfc_over
from kups.core.utils.ops import where_broadcast_last
from kups.potential.classical.coulomb import (
    coulomb_pair_energy,
    pairwise_coulomb_energy,
)
from kups.potential.common.energy import (
    EnergyFunction,
    FullSumComposer,
    LocalSumComposer,
    PotentialFromEnergy,
    Sum,
    SumComposer,
    Summand,
)
from kups.potential.common.graph import (
    GraphConstructor,
    GraphInputConstructor,
    GraphPairEnergy,
    GraphPotentialInput,
    IsParticleProbe,
    PointCloud,
)
from kups.potential.common.pair import PairEnergy
from kups.potential.common.rigid_body_composition import RigidBodyComposition

from .parameters import (
    EwaldParameters,
    IsEwaldPointData,
    IsEwaldScreening,
    ReciprocalGridBound,
    reciprocal_grid_index,
)
from .reciprocal import _structure_factor_full, _use_grid_response

# Dimension of a squared charge.
type ChargeSquared = units.Quantity[0, 0, 2, 2, 0]

# Dimension of an energy per squared charge.
type EnergyPerChargeSquared = units.Quantity[2, 1, -4, -2, 0]

type WavenumberSquared = units.Quantity[-2, 0, 0, 0, 0]


@dataclass
class EwaldCache[Gradient, Hessian]:
    """Compensated structure factors, prefactors and component outputs for updates.

    Attributes:
        structure_factor: Compensated real and imaginary structure factors,
            shape ``(n_systems, n_kvecs, 2)``.
        prefactor: Reciprocal weights ``P(k)``, shape ``(n_systems, n_kvecs)``.
        short_range: Compensated real-space potential output.
        long_range: Compensated reciprocal-space potential output.
        self_interaction: Compensated self-interaction potential output.
        net_charge: Compensated neutralizing-background potential output.
        exclusion: Compensated excluded-pair correction output.
    """

    structure_factor: KahanSummand[units.Charge]  # (n_groups, n_kvecs, 2)
    prefactor: units.Wavenumber  # (n_groups, n_kvecs)
    short_range: KahanSummand[PotentialOut[Gradient, Hessian]]
    long_range: KahanSummand[PotentialOut[Gradient, Hessian]]
    self_interaction: KahanSummand[PotentialOut[Gradient, Hessian]]
    net_charge: KahanSummand[PotentialOut[Gradient, Hessian]]
    exclusion: KahanSummand[PotentialOut[Gradient, Hessian]]

    @classmethod
    @no_jax_tracing
    def make[G, H](
        cls, n_sys: int, n_kvecs: int, gradient: G = EMPTY, hessian: H = EMPTY
    ) -> EwaldCache[G, H]:
        """Create zeroed caches with the supplied derivative shapes.

        Args:
            n_sys: Number of systems.
            n_kvecs: Number of reciprocal vectors per system, including padding.
            gradient: Template defining cached gradient shapes.
            hessian: Template defining cached Hessian shapes.

        Returns:
            Structure-factor, prefactor and component-output caches set to zero.
        """
        out = PotentialOut(
            Table.arange(
                units.from_dim(jnp.zeros(n_sys, float), units.ENERGY), label=SystemId
            ),
            gradient,
            hessian,
        )
        return EwaldCache(
            KahanSummand.init(
                units.from_dim(jnp.zeros((n_sys, n_kvecs, 2), float), units.CHARGE)
            ),
            units.from_dim(jnp.zeros((n_sys, n_kvecs), float), units.WAVENUMBER),
            KahanSummand.init(tree_zeros_like(out)),
            KahanSummand.init(tree_zeros_like(out)),
            KahanSummand.init(tree_zeros_like(out)),
            KahanSummand.init(tree_zeros_like(out)),
            KahanSummand.init(tree_zeros_like(out)),
        )


@dataclass
class EwaldCachePatch[State, Gradient, Hessian](Patch[State]):
    """Accept or reject each system's structure factor and prefactor.

    Attributes:
        new_structure_factor: Proposed compensated structure factors, shape
            ``(n_systems, n_kvecs, 2)``.
        new_prefactor: Proposed reciprocal weights, shape ``(n_systems, n_kvecs)``.
        system_idx: System of each row of the proposed arrays.
        lens: Lens to the Ewald cache in the state.
    """

    new_structure_factor: KahanSummand[units.Charge]
    new_prefactor: units.Wavenumber
    system_idx: Index[SystemId]
    lens: Lens[State, EwaldCache[Gradient, Hessian]] = field(static=True)

    def __call__(self, state: State, accept: Accept) -> State:
        """Apply structure-factor updates for accepted systems.

        Args:
            state: State containing the Ewald cache.
            accept: Per-system acceptance mask.

        Returns:
            State with accepted structure factors, their compensation and
            prefactors updated.
        """
        mask = accept[self.system_idx]
        update = (self.new_structure_factor, self.new_prefactor)

        def select(new: Array, old: Array) -> Array:
            return where_broadcast_last(mask, new, old)

        return self.lens.focus(lambda c: (c.structure_factor, c.prefactor)).apply(
            state,
            lambda current: jax.tree.map(select, update, current),
        )


@dataclass
class EwaldCacheDeltaPatch[State, Gradient, Hessian](Patch[State]):
    """Add each accepted system's structure-factor change to the compensated cache.

    Attributes:
        structure_factor_delta: New-minus-old structure factors, shape
            ``(n_systems, n_kvecs, 2)``.
        system_idx: System of each row of the delta.
        lens: Lens to the Ewald cache in the state.
    """

    structure_factor_delta: units.Charge
    system_idx: Index[SystemId]
    lens: Lens[State, EwaldCache[Gradient, Hessian]] = field(static=True)

    def __call__(self, state: State, accept: Accept) -> State:
        """Apply structure-factor updates for accepted systems.

        Args:
            state: State containing the Ewald cache.
            accept: Per-system acceptance mask.

        Returns:
            State with accepted structure factors and their compensation updated.
        """
        mask = accept[self.system_idx]
        delta = self.structure_factor_delta

        def select(new: Array, old: Array) -> Array:
            return where_broadcast_last(mask, new, old)

        return self.lens.focus(lambda cache: cache.structure_factor).apply(
            state,
            lambda old_sf: jax.tree.map(select, old_sf + delta, old_sf),
        )


type EwaldShortRangeInput = GraphPotentialInput[
    IsEwaldScreening, IsEwaldPointData, HasCell[AnyPeriodicity], Literal[2]
]

type EwaldSelfInput = GraphPotentialInput[
    IsEwaldScreening, IsEwaldPointData, HasCell[Periodic3D], Literal[0]
]


@dataclass
class EwaldLongRangeInput[State]:
    """Current particles and optional changed rows for a cached update.

    Attributes:
        point_cloud: Current particles and periodic cells.
        parameters: Ewald screening, cutoffs and reciprocal shifts.
        cache: Cached structure factors and prefactors; required with
            ``changes_from_prev``.
        cache_lens: Lens to the cache in the state; without it the energy
            returns an identity patch.
        changes_from_prev: Previous and current values of the changed rows;
            energy-only evaluation reads only these, derivatives ``point_cloud``.
    """

    point_cloud: PointCloud[IsEwaldPointData, HasCell[Periodic3D]]
    parameters: EwaldParameters
    cache: EwaldCache[Any, Any] | None = None
    cache_lens: Lens[State, EwaldCache[Any, Any]] | None = None
    changes_from_prev: (
        WithIndices[ParticleId, tuple[IsEwaldPointData, IsEwaldPointData]] | None
    ) = None

    @property
    def volume(self) -> units.Volume:
        """Cell volumes, shaped ``(n_systems,)``."""
        return self.point_cloud.systems.data.cell.volume

    @property
    def kvecs(self) -> units.Wavenumber:
        """Convert the stored integer shifts to Cartesian reciprocal vectors.

        The result is shaped ``(n_systems, n_kvecs, 3)``.
        """
        sys_idx = self.point_cloud.systems.index
        inverse = self.point_cloud.systems.data.cell.inverse_vectors
        return units.einsum(
            "...ij,...j->...i",
            inverse[:, None] * 2 * jnp.pi,
            self.parameters.reciprocal_lattice_shifts[sys_idx],
        )


def _self_energy(
    charge_squares: ChargeSquared, alpha: units.Wavenumber
) -> units.Energy:
    """Self energy shared by particle sums and molecular coefficients."""
    return -units.constants.k_e * charge_squares * alpha / jnp.sqrt(jnp.pi)


def ewald_self_interaction_energy(
    inp: EwaldSelfInput,
) -> WithPatch[Table[SystemId, units.Energy], IdPatch[Any]]:
    """Subtract each charge's interaction with its own Gaussian screening cloud.

    Args:
        inp: Particle graph and per-system screening parameters.

    Returns:
        Per-system self-interaction energies, in the dtype of the positions, and
        an identity patch.
    """
    sys_idx = inp.graph.systems.index
    particles = inp.graph.particles.data
    energies = _self_energy(
        particles.system.sum_over(particles.charges**2)[sys_idx],
        inp.parameters.alpha[sys_idx],
    ).astype(particles.positions.dtype)
    return WithPatch(Table.arange(energies, label=SystemId), IdPatch[Any]())


def ewald_short_range_pair_kernel(
    parameters: IsEwaldScreening,
    charges_i: units.Charge,
    charges_j: units.Charge,
    rij: units.Length,
    r2: units.Area,
    system: Index[SystemId],
    /,
) -> units.Energy:
    """Screened Coulomb pair kernel shared by graph and fused evaluation.

    Callers apply the cutoff; pair inputs broadcast to a common shape.

    Args:
        parameters: Per-system screening parameters.
        charges_i: Left-particle charges.
        charges_j: Right-particle charges.
        rij: Pair displacement vectors; unused by this radial kernel.
        r2: Squared pair distances.
        system: Left-particle system indices.

    Returns:
        Pair energies ``k_e q_i q_j erfc(alpha r) / r``.
    """
    del rij
    dists = units.sqrt(r2)
    alpha = parameters.alpha
    alpha_values = alpha.data[0] if alpha.size == 1 else alpha[system]
    argument = alpha_values * dists
    if jax.default_backend() != "cpu":
        # Direct erfc crashes the GPU fused kernel compiler.
        screened = (1.0 - jax.lax.erf(argument)) / dists
    elif argument.dtype == jnp.float64:
        screened = units.apply(erfc_over, argument, dists, dim=units.WAVENUMBER)
    else:
        screened = jax.lax.erfc(argument) / dists
    k_e = units.constants.k_e.astype(screened.dtype)
    return k_e * charges_i * charges_j * screened


ewald_short_range_pair = PairEnergy[IsEwaldScreening, IsEwaldPointData, units.Charge](
    kernel=ewald_short_range_pair_kernel,
    features=lambda p: p.charges,
    cutoffs=lambda p: p.cutoff,
    inclusion=False,
    exclusion=False,
)


ewald_short_range_energy = GraphPairEnergy(ewald_short_range_pair)
"""Ewald short-range graph evaluator derived from the shared pair term."""


def long_range(
    inp: EwaldLongRangeInput[Any], structure_factor: units.Charge
) -> units.Energy:
    """Compute the reciprocal energy ``k_e sum_k P(k) |S(k)|²``.

    Args:
        inp: System cells, reciprocal-space parameters and, for incremental
            inputs, the cached prefactor.
        structure_factor: Real/imaginary structure factors, shaped ``(n_systems, n_kvecs, 2)``.

    Returns:
        Per-system reciprocal energies, excluding the neutralizing-background
        correction.
    """
    if inp.changes_from_prev is None:
        weights = prefactor(inp)
    else:
        assert inp.cache is not None, "Cache required for structure factor update"
        weights = _cached_prefactor(inp.cache.prefactor, *_prefactor_args(inp))
    reciprocal = units.sum(weights * units.sum(structure_factor**2, axis=-1), axis=-1)
    return units.constants.k_e * reciprocal


def prefactor(inp: EwaldLongRangeInput[Any]) -> units.Wavenumber:
    """Weights ``2π/V exp(-k²/(4α²))/k²``, zero outside the reciprocal cutoff.

    Double contributions with nonzero first lattice coefficient for the omitted
    half-space; the zero plane already contains both signs.

    Args:
        inp: System cells, screening parameters and reciprocal cutoffs.

    Returns:
        Weights shaped ``(n_systems, n_kvecs)``; zero for k=0 and masked vectors.
    """
    return _prefactor(*_prefactor_args(inp))


type _PrefactorArgs = tuple[
    units.Wavenumber, units.Wavenumber, units.Wavenumber, units.Volume, Array
]


def _prefactor_args(inp: EwaldLongRangeInput[Any]) -> _PrefactorArgs:
    sys_idx = inp.point_cloud.systems.index
    params = inp.parameters
    return (
        inp.kvecs,
        params.alpha[sys_idx],
        params.k_max[sys_idx],
        inp.volume,
        params.reciprocal_lattice_shifts[sys_idx][..., 0] == 0,
    )


def _prefactor(
    kvecs: units.Wavenumber,
    alpha: units.Wavenumber,
    k_max: units.Wavenumber,
    volume: units.Volume,
    leading_zero: Array,
) -> units.Wavenumber:
    k_squared = units.sum(kvecs**2, axis=-1)
    inside = k_squared <= k_max[:, None] ** 2
    result = (2 - leading_zero) * _influence(k_squared, alpha[:, None], volume[:, None])
    return units.where(inside, result, units.zeros_like(result))


def _influence(
    k_squared: WavenumberSquared, alpha: units.Wavenumber, volume: units.Volume
) -> units.Wavenumber:
    """``2π/V exp(-k²/(4α²))/k²``, zero at ``k = 0``."""
    nonzero = k_squared.value > 0
    # A unit k² at k = 0 keeps the masked gradient finite.
    k_squared = units.where(nonzero, k_squared, units.ones_like(k_squared))
    result = (2 * jnp.pi) / volume * jnp.exp(-k_squared / (4 * alpha**2)) / k_squared
    return units.where(nonzero, result, units.zeros_like(result))


def _is_zero_tangent(tangent: object) -> bool:
    """Whether a ``symbolic_zeros`` tangent carries no perturbation.

    A quantity is a pytree node, so its unperturbed tangent arrives as a
    quantity whose magnitudes are the ``SymbolicZero``.

    Args:
        tangent: A tangent handed to a ``custom_jvp`` rule.

    Returns:
        Whether the tangent is symbolically zero.
    """
    inner = tangent.v if units.is_quantity(tangent) else tangent
    return isinstance(inner, jax.custom_derivatives.SymbolicZero)


@jax.custom_jvp
def _cached_prefactor(
    cached: units.Wavenumber, *args: *_PrefactorArgs
) -> units.Wavenumber:
    """Cached ``prefactor`` weights; the tangent is that of ``_prefactor(*args)``."""
    return cached


@_cached_prefactor.defjvp
def _cached_prefactor_jvp(
    primals: tuple[units.Wavenumber, *_PrefactorArgs],
    tangents: tuple[units.Wavenumber, *_PrefactorArgs],
) -> tuple[units.Wavenumber, units.Wavenumber]:
    return primals[0], jax.jvp(_prefactor, primals[1:], tangents[1:])[1]


def _changed_particle_rows(
    batch_mask: Index[SystemId],
    changes: WithIndices[ParticleId, tuple[IsEwaldPointData, IsEwaldPointData]],
) -> tuple[units.Length, units.Charge, Index[SystemId]]:
    """Pair changed current rows with negated previous charges; drop invalid probes."""
    previous, current = changes.data
    system = Index.concatenate(current.system, previous.system)
    system = system.apply_mask(jnp.tile(changes.indices.valid_mask, 2))
    return (
        units.concatenate((current.positions, previous.positions)),
        units.concatenate((current.charges, -previous.charges)),
        system.update_labels(batch_mask.keys, allow_missing=True),
    )


# Differentiable structure-factor inputs: positions, charges, k-vectors, inverse cells.
type _StructureFactorPrimals = tuple[
    units.Length, units.Charge, units.Wavenumber, units.Wavenumber
]


@functools.partial(
    jax.custom_jvp,
    nondiff_argnames=(
        "batch_mask",
        "bound",
        "particle_chunk_size",
        "k_chunk_size",
        "grid_index",
    ),
)
def _structure_factor(
    positions: units.Length,
    charges: units.Charge,
    kvecs: units.Wavenumber,
    inverse_vectors: units.Wavenumber,
    batch_mask: Index[SystemId],
    bound: ReciprocalGridBound,
    particle_chunk_size: int,
    k_chunk_size: int,
    grid_index: Array | np.ndarray | None,
) -> units.Charge:
    """Evaluate S(k) from all current particles."""
    return _structure_factor_full(
        positions,
        charges,
        kvecs,
        inverse_vectors,
        batch_mask=batch_mask,
        bound=bound,
        particle_chunk_size=particle_chunk_size,
        k_chunk_size=k_chunk_size,
        grid_index=grid_index,
    )


@functools.partial(
    jax.custom_jvp,
    nondiff_argnames=(
        "batch_mask",
        "bound",
        "particle_chunk_size",
        "k_chunk_size",
        "grid_index",
        "changes",
    ),
)
def _structure_factor_delta(
    positions: units.Length,
    charges: units.Charge,
    kvecs: units.Wavenumber,
    inverse_vectors: units.Wavenumber,
    batch_mask: Index[SystemId],
    bound: ReciprocalGridBound,
    particle_chunk_size: int,
    k_chunk_size: int,
    grid_index: Array | np.ndarray | None,
    changes: WithIndices[ParticleId, tuple[IsEwaldPointData, IsEwaldPointData]],
) -> units.Charge:
    """Signed new-minus-old S(k) contribution of the changed particles.

    ``changes`` holds the previous and current values of the changed rows.

    Changes to cells or reciprocal parameters require a full evaluation. The
    tangent is that of the full structure factor, since the cache is constant.
    """
    positions, charges, batch_mask = _changed_particle_rows(batch_mask, changes)
    return _structure_factor_full(
        positions,
        charges,
        kvecs,
        inverse_vectors,
        batch_mask=batch_mask,
        bound=bound,
        particle_chunk_size=particle_chunk_size,
        k_chunk_size=k_chunk_size,
        grid_index=grid_index,
    )


def _full_structure_factor_jvp(
    batch_mask: Index[SystemId],
    bound: ReciprocalGridBound,
    particle_chunk_size: int,
    k_chunk_size: int,
    grid_index: Array | np.ndarray | None,
    primals: _StructureFactorPrimals,
    tangents: _StructureFactorPrimals,
) -> tuple[units.Charge, units.Charge]:
    """Differentiate all current particles, even when values use an incremental cache.

    Each kernel uses either k-vectors or inverse cells, counting cell dependence
    once.
    """
    full = functools.partial(
        _structure_factor_full,
        batch_mask=batch_mask,
        bound=bound,
        particle_chunk_size=particle_chunk_size,
        k_chunk_size=k_chunk_size,
        tiled=not _use_grid_response(bound),
        grid_index=grid_index,
    )
    # Absent tangents must not trigger charge or cell derivative work.
    active = tuple(i for i, t in enumerate(tangents) if not _is_zero_tangent(t))

    def active_full(*args: object) -> units.Charge:
        inputs: list[Any] = list(primals)
        for i, value in zip(active, args, strict=True):
            inputs[i] = value
        return full(*inputs)

    return jax.jvp(
        active_full,
        tuple(primals[i] for i in active),
        tuple(tangents[i] for i in active),
    )


@functools.partial(_structure_factor.defjvp, symbolic_zeros=True)
def _structure_factor_jvp(
    batch_mask: Index[SystemId],
    bound: ReciprocalGridBound,
    particle_chunk_size: int,
    k_chunk_size: int,
    grid_index: Array | np.ndarray | None,
    primals: _StructureFactorPrimals,
    tangents: _StructureFactorPrimals,
) -> tuple[units.Charge, units.Charge]:
    value, tangent = _full_structure_factor_jvp(
        batch_mask,
        bound,
        particle_chunk_size,
        k_chunk_size,
        grid_index,
        primals,
        tangents,
    )
    if not _use_grid_response(bound):
        value = _structure_factor(
            *primals, batch_mask, bound, particle_chunk_size, k_chunk_size, grid_index
        )
    return value, tangent


@functools.partial(_structure_factor_delta.defjvp, symbolic_zeros=True)
def _structure_factor_delta_jvp(
    batch_mask: Index[SystemId],
    bound: ReciprocalGridBound,
    particle_chunk_size: int,
    k_chunk_size: int,
    grid_index: Array | np.ndarray | None,
    changes: WithIndices[ParticleId, tuple[IsEwaldPointData, IsEwaldPointData]],
    primals: _StructureFactorPrimals,
    tangents: _StructureFactorPrimals,
) -> tuple[units.Charge, units.Charge]:
    _, tangent = _full_structure_factor_jvp(
        batch_mask,
        bound,
        particle_chunk_size,
        k_chunk_size,
        grid_index,
        primals,
        tangents,
    )
    value = _structure_factor_delta(
        *primals,
        batch_mask,
        bound,
        particle_chunk_size,
        k_chunk_size,
        grid_index,
        changes,
    )
    return value, tangent


class _StructureFactorStatic(NamedTuple):
    """Non-differentiable arguments of the structure-factor kernels."""

    batch_mask: Index[SystemId]
    bound: ReciprocalGridBound
    particle_chunk_size: int
    k_chunk_size: int
    grid_index: Array | np.ndarray | None


def _structure_factor_args(
    inp: EwaldLongRangeInput[Any],
) -> tuple[_StructureFactorPrimals, _StructureFactorStatic]:
    # Structure factors and their k-vectors are evaluated in reciprocal_dtype.
    inp = bind(inp, lambda x: x.point_cloud).apply(
        lambda cloud: astype_floating(cloud, inp.parameters.reciprocal_dtype)
    )
    particles = inp.point_cloud.particles.data
    params = inp.parameters
    bound = params.reciprocal_shift_bound
    grid_index = None
    if _use_grid_response(bound):
        shifts = params.reciprocal_lattice_shifts
        systems = inp.point_cloud.systems
        # Matching system keys skip the gather, so concrete shifts stay concrete.
        rows = shifts.data if shifts.keys == systems.keys else shifts[systems.index]
        grid_index = reciprocal_grid_index(rows, bound)
    primals = (
        particles.positions,
        particles.charges,
        inp.kvecs,
        inp.point_cloud.systems.data.cell.inverse_vectors,
    )
    static = _StructureFactorStatic(
        particles.system,
        bound,
        params.reciprocal_particle_chunk_size,
        params.reciprocal_k_chunk_size,
        grid_index,
    )
    return primals, static


def structure_factor_delta(inp: EwaldLongRangeInput[Any]) -> units.Charge:
    """Signed structure-factor change from the input's previous particle values.

    Args:
        inp: Current particles with ``changes_from_prev`` set.

    Returns:
        New-minus-old contributions shaped ``(n_systems, n_kvecs, 2)``.
    """
    changes = inp.changes_from_prev
    assert changes is not None, "Changed rows required for a delta"
    changes = WithIndices(
        changes.indices.update_labels(inp.point_cloud.particles.keys),
        astype_floating(changes.data, inp.parameters.reciprocal_dtype),
    )
    primals, static = _structure_factor_args(inp)
    return _structure_factor_delta(*primals, *static, changes)


def _cache_patch[State](
    inp: EwaldLongRangeInput[State], update: KahanSummand[units.Charge] | units.Charge
) -> Patch[State]:
    """Patch storing a full S(k) or adding a delta; identity without a cache lens."""
    if inp.cache_lens is None:
        return IdPatch[State]()
    systems = inp.point_cloud.systems.index
    if isinstance(update, KahanSummand):
        return EwaldCachePatch(update, prefactor(inp), systems, inp.cache_lens)
    return EwaldCacheDeltaPatch(update, systems, inp.cache_lens)


def structure_factor[State](
    inp: EwaldLongRangeInput[State],
) -> tuple[KahanSummand[units.Charge], Patch[State]]:
    """Return the full or incrementally updated structure factor and cache patch.

    Args:
        inp: Current particles and optional cache and previous particle values.

    Returns:
        Compensated structure factors shaped ``(n_systems, n_kvecs, 2)`` and
        an acceptance patch, or an identity patch when no cache lens is supplied.
    """
    if inp.changes_from_prev is None:
        primals, static = _structure_factor_args(inp)
        sk = KahanSummand.init(_structure_factor(*primals, *static))
        return sk, _cache_patch(inp, sk)
    assert inp.cache is not None, "Cache required for structure factor update"
    delta = structure_factor_delta(inp)
    return inp.cache.structure_factor + delta, _cache_patch(inp, delta)


def _net_charge_scale(
    alpha: units.Wavenumber, volume: units.Volume
) -> EnergyPerChargeSquared:
    """Background energy per squared net charge, ``-k_e π / (2 V α²)``."""
    return -units.constants.k_e * jnp.pi / (2 * volume * alpha**2)


def ewald_net_charge_energy(
    inp: EwaldSelfInput,
) -> WithPatch[Table[SystemId, units.Energy], IdPatch[Any]]:
    """Uniform neutralizing-background correction ``-k_e π Q² / (2 V α²)`` per system.

    Args:
        inp: Particle graph and per-system screening parameters.

    Returns:
        Per-system neutralizing-background energies, in the dtype of the
        positions, and an identity patch.
    """
    sys_idx = inp.graph.systems.index
    particles = inp.graph.particles.data
    net_charge = particles.system.sum_over(particles.charges)[sys_idx]
    energies = (
        _net_charge_scale(
            inp.parameters.alpha[sys_idx], inp.graph.systems.data.cell.volume
        )
        * net_charge**2
    ).astype(particles.positions.dtype)
    return WithPatch(Table.arange(energies, label=SystemId), IdPatch[Any]())


def ewald_long_range_energy[State](
    inp: EwaldLongRangeInput[State],
) -> WithPatch[Table[SystemId, units.Energy], Patch[State]]:
    """Reciprocal energy with an acceptance cache patch.

    Args:
        inp: Current particles, reciprocal parameters and optional incremental cache.

    Returns:
        Per-system energies, in the dtype of the positions, with the
        structure-factor acceptance patch.
    """
    if inp.changes_from_prev is not None and inp.cache is not None:
        delta = structure_factor_delta(inp)
        new_total = inp.cache.structure_factor.total + delta
        patch = _cache_patch(inp, delta)
    else:
        structure_out, patch = structure_factor(inp)
        new_total = structure_out.total
    energy = long_range(inp, new_total)
    assert energy.shape == (inp.point_cloud.batch_size,), (
        f"Expected energy shape {(inp.point_cloud.batch_size,)} but got {energy.shape}."
    )
    dtype = inp.point_cloud.particles.data.positions.dtype
    return WithPatch(Table.arange(energy.astype(dtype), label=SystemId), patch)


@dataclass
class EwaldLongRangeComposer[
    State,
    Ptch: Patch[Any],
]:
    """Build current particles and retain previous values for incremental updates.

    Attributes:
        particles: View of the particle table with charges and positions.
        systems: View of the system table with periodic cells.
        probe: Returns the particle rows a patch changes; ``None`` disables
            incremental updates.
        parameters: View of the Ewald parameters.
        cache: Lens to the structure-factor cache; ``None`` disables caching.
    """

    particles: View[State, Table[ParticleId, IsEwaldPointData]] = field(static=True)
    systems: View[State, Table[SystemId, HasCell[Periodic3D]]] = field(static=True)
    probe: Probe[State, Ptch, WithIndices[ParticleId, IsEwaldPointData]] | None = field(
        static=True
    )
    parameters: View[State, EwaldParameters] = field(static=True)
    cache: Lens[State, EwaldCache[Any, Any]] | None = field(static=True)

    def __call__(
        self, state: State, patch: Ptch | None
    ) -> Sum[EwaldLongRangeInput[State]]:
        """Compose the reciprocal-energy input for a full evaluation or proposal.

        Args:
            state: State providing particles, systems, parameters and optional cache.
            patch: Optional proposed state patch to inspect with the particle probe.

        Returns:
            A single-summand input with current particles and any probed previous values.
        """
        particles = self.particles(state)
        changes = None
        if patch is not None and self.probe is not None:
            updates = self.probe(state, patch)
            changes = WithIndices(
                updates.indices, (particles[updates.indices], updates.data)
            )
            # Only derivatives read the patched particles; energy-only
            # evaluation leaves the update to dead-code elimination.
            particles = particles.update(updates.indices, updates.data)
        inp = EwaldLongRangeInput(
            PointCloud(particles, self.systems(state)),
            self.parameters(state),
            self.cache.get(state) if self.cache else None,
            self.cache,
            changes,
        )
        return Sum(Summand(inp))


@dataclass
class EwaldPotential[State, Gradients, Hessians, P: Patch[Any]](
    SummedPotential[State, Gradients, Hessians, P]
):
    """Complete Ewald potential with named access to each component term."""

    @property
    def short_range(self) -> Potential[State, Gradients, Hessians, P]:
        """Real-space screened Coulomb potential."""
        return self.potentials[0]

    @property
    def long_range(self) -> Potential[State, Gradients, Hessians, P]:
        """Reciprocal-space potential."""
        return self.potentials[1]

    @property
    def self_interaction(self) -> Potential[State, Gradients, Hessians, P]:
        """Subtract each charge's interaction with its screening cloud."""
        return self.potentials[2]

    @property
    def net_charge(self) -> Potential[State, Gradients, Hessians, P]:
        """Neutralizing-background correction for net-charged systems."""
        return self.potentials[3]

    @property
    def exclusion_correction(self) -> Potential[State, Gradients, Hessians, P]:
        """Subtract excluded pair interactions; requires exclusions enabled."""
        return self.potentials[4]


def make_ewald_short_range_potential[
    State,
    Ptch: Patch[Any],
    Gradients,
    Hessians,
](
    particles_view: View[State, Table[ParticleId, IsEwaldPointData]],
    systems_view: View[State, Table[SystemId, HasCell[Periodic3D]]],
    neighborlist_view: View[State, NeighborList[Literal[2]]],
    parameter_view: View[State, IsEwaldScreening],
    probe: Probe[State, Ptch, IsParticleProbe[IsEwaldPointData]] | None,
    gradient_lens: Lens[PointCloud[IsEwaldPointData, HasCell[Periodic3D]], Gradients],
    hessian_lens: Lens[Gradients, Hessians],
    hessian_idx_view: View[State, Hessians],
    patch_idx_view: View[State, PotentialOut[Gradients, Hessians]] | None = None,
    cache_lens: Lens[State, KahanSummand[PotentialOut[Gradients, Hessians]]]
    | None = None,
) -> Potential[State, Gradients, Hessians, Ptch]:
    """Create the Ewald real-space (short-range) potential.

    Args:
        particles_view: View of the particle table.
        systems_view: View of the system table and periodic cells.
        neighborlist_view: View of the real-space pair neighbor list.
        parameter_view: View of Ewald parameters.
        probe: Optional probe returning changed particles.
        gradient_lens: Lens selecting point-cloud variables to differentiate.
        hessian_lens: Lens selecting gradient entries to differentiate again.
        hessian_idx_view: View supplying Hessian row and column indices.
        patch_idx_view: Optional view supplying indices for output-cache updates.
        cache_lens: Optional lens to the compensated short-range output cache.

    Returns:
        Real-space potential using the pair-graph evaluator.
    """

    return PotentialFromEnergy(
        energy_fn=ewald_short_range_energy,
        composer=LocalSumComposer(
            GraphInputConstructor(
                graph_constructor=GraphConstructor(
                    particles=particles_view,
                    systems=systems_view,
                    neighborlist=neighborlist_view,
                    probe=probe,
                ),
                parameter_view=parameter_view,
            )
        ),
        gradient_lens=lens(lambda x: x.graph, cls=GraphPotentialInput).nest(
            gradient_lens
        ),
        hessian_lens=hessian_lens,
        cache_lens=cache_lens,
        hessian_idx_view=hessian_idx_view,
        patch_idx_view=patch_idx_view,
    )


def make_ewald_long_range_potential[
    State,
    Ptch: Patch[Any],
    Gradients,
    Hessians,
](
    particles_view: View[State, Table[ParticleId, IsEwaldPointData]],
    systems_view: View[State, Table[SystemId, HasCell[Periodic3D]]],
    parameter_lens: View[State, EwaldParameters],
    cache_lens: Lens[State, EwaldCache[Gradients, Hessians]] | None,
    probe: Probe[State, Ptch, WithIndices[ParticleId, IsEwaldPointData]] | None = None,
    gradient_lens: Lens[
        PointCloud[IsEwaldPointData, HasCell[Periodic3D]], Gradients
    ] = EMPTY_LENS,
    hessian_lens: Lens[Gradients, Hessians] = EMPTY_LENS,
    hessian_idx_view: View[State, Hessians] = EMPTY_LENS,
    patch_idx_view: View[State, PotentialOut[Gradients, Hessians]] | None = None,
) -> Potential[State, Gradients, Hessians, Ptch]:
    """Create the Ewald reciprocal-space (long-range) potential.

    Args:
        particles_view: View of the particle table.
        systems_view: View of the system table and periodic cells.
        parameter_lens: View of Ewald parameters.
        cache_lens: Optional lens to structure-factor and component-output caches.
        probe: Optional probe returning proposed particle updates.
        gradient_lens: Lens selecting point-cloud variables to differentiate.
        hessian_lens: Lens selecting gradient entries to differentiate again.
        hessian_idx_view: View supplying Hessian row and column indices.
        patch_idx_view: Optional view supplying indices for output-cache updates.

    Returns:
        Reciprocal potential with optional incremental structure-factor updates.
    """
    return PotentialFromEnergy(
        energy_fn=ewald_long_range_energy,
        composer=EwaldLongRangeComposer(
            particles=particles_view,
            systems=systems_view,
            probe=probe,
            parameters=parameter_lens,
            cache=cache_lens,
        ),
        gradient_lens=lens(lambda x: x.point_cloud, cls=EwaldLongRangeInput).nest(
            gradient_lens
        ),
        hessian_lens=hessian_lens,
        cache_lens=cache_lens.focus(lambda x: x.long_range) if cache_lens else None,
        hessian_idx_view=hessian_idx_view,
        patch_idx_view=patch_idx_view,
    )


def make_ewald_self_interaction_potential[
    State,
    Ptch: Patch[Any],
    Gradients,
    Hessians,
](
    particles_view: View[State, Table[ParticleId, IsEwaldPointData]],
    systems_view: View[State, Table[SystemId, HasCell[Periodic3D]]],
    parameter_view: View[State, IsEwaldScreening],
    gradient_lens: Lens[
        PointCloud[IsEwaldPointData, HasCell[Periodic3D]], Gradients
    ] = EMPTY_LENS,
    hessian_lens: Lens[Gradients, Hessians] = EMPTY_LENS,
    hessian_idx_view: View[State, Hessians] = EMPTY_LENS,
    patch_idx_view: View[State, PotentialOut[Gradients, Hessians]] | None = None,
    cache_lens: Lens[State, KahanSummand[PotentialOut[Gradients, Hessians]]]
    | None = None,
    *,
    composition: RigidBodyComposition[State, HasCharges] | None = None,
) -> Potential[State, Gradients, Hessians, Ptch]:
    """Recompute the inexpensive charge-only sum to avoid drift from cached deltas.

    Args:
        particles_view: View of the particle table.
        systems_view: View of the system table and periodic cells.
        parameter_view: View of Ewald parameters.
        gradient_lens: Lens selecting point-cloud variables to differentiate.
        hessian_lens: Lens selecting gradient entries to differentiate again.
        hessian_idx_view: View supplying Hessian row and column indices.
        patch_idx_view: Optional view supplying indices for output-cache updates.
        cache_lens: Optional lens to the compensated self-interaction output cache.
        composition: Optional rigid-body input for an energy-only count sum.

    Returns:
        Self-interaction potential recomputed from all current charges.
    """
    if composition is not None:
        initial = composition.initial_state
        particles, systems = particles_view(initial), systems_view(initial)
        charge_squares = composition.sum_particles(
            particles.data.charges**2, composition.templates.charges**2
        )
        alpha = parameter_view(initial).alpha[systems.index]
        return composition.potential(
            _self_energy(charge_squares, alpha[:, None]),
            gradient_lens(PointCloud(particles, systems)),
            hessian_lens,
            cache_lens,
            patch_idx_view,
        )
    return PotentialFromEnergy(
        energy_fn=ewald_self_interaction_energy,
        composer=FullSumComposer(
            GraphInputConstructor(
                graph_constructor=GraphConstructor(
                    particles=particles_view,
                    systems=systems_view,
                    neighborlist=lambda _: EmptyNeighborList[Literal[0]](),
                    probe=None,
                ),
                parameter_view=parameter_view,
            )
        ),
        gradient_lens=lens(lambda x: x.graph, cls=GraphPotentialInput).nest(
            gradient_lens
        ),
        hessian_lens=hessian_lens,
        cache_lens=cache_lens,
        hessian_idx_view=hessian_idx_view,
        patch_idx_view=patch_idx_view,
    )


def make_ewald_net_charge_potential[
    State,
    Ptch: Patch[Any],
    Gradients,
    Hessians,
](
    particles_view: View[State, Table[ParticleId, IsEwaldPointData]],
    systems_view: View[State, Table[SystemId, HasCell[Periodic3D]]],
    parameter_view: View[State, IsEwaldScreening],
    gradient_lens: Lens[
        PointCloud[IsEwaldPointData, HasCell[Periodic3D]], Gradients
    ] = EMPTY_LENS,
    hessian_lens: Lens[Gradients, Hessians] = EMPTY_LENS,
    hessian_idx_view: View[State, Hessians] = EMPTY_LENS,
    patch_idx_view: View[State, PotentialOut[Gradients, Hessians]] | None = None,
    cache_lens: Lens[State, KahanSummand[PotentialOut[Gradients, Hessians]]]
    | None = None,
    *,
    composition: RigidBodyComposition[State, HasCharges] | None = None,
) -> Potential[State, Gradients, Hessians, Ptch]:
    """Neutralizing-background energy of each system's net charge.

    Args:
        particles_view: View of the particle table.
        systems_view: View of the system table and periodic cells.
        parameter_view: View of Ewald parameters.
        gradient_lens: Lens selecting point-cloud variables to differentiate.
        hessian_lens: Lens selecting gradient entries to differentiate again.
        hessian_idx_view: View supplying Hessian row and column indices.
        patch_idx_view: Optional view supplying indices for output-cache updates.
        cache_lens: Optional lens to the compensated net-charge output cache.
        composition: Optional rigid-body input for an energy-only count sum.

    Returns:
        Net-charge potential recomputed from all current charges.
    """
    if composition is not None:
        initial = composition.initial_state
        particles, systems = particles_view(initial), systems_view(initial)
        # Net charges are linear in the counts, so the energy is quadratic.
        charges = composition.sum_particles(
            particles.data.charges, composition.templates.charges
        )
        scale = _net_charge_scale(
            parameter_view(initial).alpha[systems.index], systems.data.cell.volume
        )
        return composition.potential(
            scale[:, None, None] * charges[:, :, None] * charges[:, None, :],
            gradient_lens(PointCloud(particles, systems)),
            hessian_lens,
            cache_lens,
            patch_idx_view,
        )
    return PotentialFromEnergy(
        energy_fn=ewald_net_charge_energy,
        composer=FullSumComposer(
            GraphInputConstructor(
                graph_constructor=GraphConstructor(
                    particles=particles_view,
                    systems=systems_view,
                    neighborlist=lambda _: EmptyNeighborList[Literal[0]](),
                    probe=None,
                ),
                parameter_view=parameter_view,
            )
        ),
        gradient_lens=lens(lambda x: x.graph, cls=GraphPotentialInput).nest(
            gradient_lens
        ),
        hessian_lens=hessian_lens,
        cache_lens=cache_lens,
        hessian_idx_view=hessian_idx_view,
        patch_idx_view=patch_idx_view,
    )


@dataclass
class _EwaldAtomicParticles:
    """Particle view with inclusion groups and per-particle self-exclusion."""

    positions: units.Length
    charges: units.Charge
    system: Index[SystemId]
    inclusion: Index[InclusionId]
    exclusion: Index[ExclusionId]


def _ewald_particle_data(
    data: IsEwaldPointData,
    exclusion: Index[ExclusionId],
    *,
    excluded_pairs: bool = False,
) -> _EwaldAtomicParticles:
    inclusion = data.exclusion if excluded_pairs else data.system
    return _EwaldAtomicParticles(
        data.positions,
        data.charges,
        data.system,
        inclusion.to_cls(InclusionId),
        exclusion,
    )


def _ewald_particle_table(
    indexed: Table[ParticleId, IsEwaldPointData], *, excluded_pairs: bool = False
) -> Table[ParticleId, _EwaldAtomicParticles]:
    return indexed.set_data(
        _ewald_particle_data(
            indexed.data,
            Index.arange(len(indexed), label=ExclusionId),
            excluded_pairs=excluded_pairs,
        )
    )


@dataclass
class _EwaldProbeResult:
    particles: WithIndices[ParticleId, _EwaldAtomicParticles]


def _ewald_probe[State, Ptch](
    probe: Probe[State, Ptch, IsParticleProbe[IsEwaldPointData]] | None,
    *,
    excluded_pairs: bool = False,
) -> Probe[State, Ptch, _EwaldProbeResult] | None:
    """Apply the same inclusion and self-exclusion rules to proposed particles."""
    if probe is None:
        return None

    def converted(state: State, patch: Ptch) -> _EwaldProbeResult:
        result = probe(state, patch)
        particles = result.particles
        data = _ewald_particle_data(
            particles.data,
            bind(particles.indices, lambda idx: idx.max_count)
            .set(None)
            .to_cls(ExclusionId),
            excluded_pairs=excluded_pairs,
        )
        return _EwaldProbeResult(WithIndices(particles.indices, data))

    return converted


class IsChargedTemplate(HasPositions, HasCharges, Protocol):
    """Properties needed to prepare intramolecular Coulomb energies."""


@jit
def _exclusion_coefficients[State](
    composition: RigidBodyComposition[State, IsChargedTemplate],
    particles: IsEwaldPointData,
    systems: Table[SystemId, HasCell[Periodic3D]],
) -> tuple[units.Energy, Array]:
    """Template energies per system and motif, and whether rigid moves keep them.

    They are usable when every template fits within half the narrowest cell
    height (minimum-image distances are preserved) and no fixed particle
    carries exclusions.
    """
    templates, motif = composition.templates, composition.template_motif
    distance = units.norm(
        templates.positions[:, None] - templates.positions[None, :], axis=-1
    )
    same_motif = jnp.equal(*Index.match(motif[:, None], motif[None, :]))

    def largest_in_motif(d: Array) -> Array:
        return jnp.where(same_motif, d, 0).max(initial=0)

    diameter = units.apply(largest_in_motif, distance)
    fixed_exclusions = (
        composition.fixed_system.valid_mask & particles.exclusion.valid_mask
    ).any()
    half_height = systems.data.cell.perpendicular_lengths.min() / 2
    usable = (diameter < half_height) & ~fixed_exclusions
    mask = same_motif & ~jnp.eye(len(distance), dtype=bool)
    pair_energy = coulomb_pair_energy(
        templates.charges[:, None],
        templates.charges,
        units.where(mask, distance, units.ones_like(distance)),
    )
    pair_energy = units.where(mask, pair_energy, units.zeros_like(pair_energy))
    per_motif = motif.sum_over(pair_energy.sum(axis=1)).data / 2
    coefficients = units.zeros_like(
        per_motif, shape=(len(systems), 1 + motif.num_labels)
    )
    return coefficients.at[:, 1:].set(per_motif), usable


def _molecular_exclusion_coefficients[State](
    composition: RigidBodyComposition[State, IsChargedTemplate],
    particles: IsEwaldPointData,
    systems: Table[SystemId, HasCell[Periodic3D]],
) -> units.Energy | None:
    """Prepare template energies when rigid moves preserve minimum-image distances."""
    coefficients, usable = _exclusion_coefficients(composition, particles, systems)
    return coefficients if bool(usable) else None


def make_ewald_exclusion_correction_potential[
    State,
    Ptch: Patch[Any],
    Gradients,
    Hessians,
](
    particles_view: View[State, Table[ParticleId, IsEwaldPointData]],
    systems_view: View[State, Table[SystemId, HasCell[Periodic3D]]],
    probe: Probe[State, Ptch, IsParticleProbe[IsEwaldPointData]] | None,
    gradient_lens: Lens[PointCloud[IsEwaldPointData, HasCell[Periodic3D]], Gradients],
    hessian_lens: Lens[Gradients, Hessians],
    hessian_idx_view: View[State, Hessians],
    patch_idx_view: View[State, PotentialOut[Gradients, Hessians]] | None = None,
    cache_lens: Lens[State, KahanSummand[PotentialOut[Gradients, Hessians]]]
    | None = None,
    *,
    composition: RigidBodyComposition[State, IsChargedTemplate] | None = None,
) -> Potential[State, Gradients, Hessians, Ptch]:
    """Subtract intramolecular Coulomb interactions, with optional rigid templates.

    The graph and template paths share the Coulomb pair kernel. Template energies
    are linear in molecular counts. Large templates and excluded fixed particles
    retain geometric evaluation to preserve minimum-image distances and topology.
    The cache stores the unscaled Coulomb sum, as in the other Ewald components.
    """
    if composition is not None:
        initial = composition.initial_state
        particles, systems = particles_view(initial), systems_view(initial)
        gradients = gradient_lens(PointCloud(particles, systems))
        if jax.tree.leaves(gradients):
            raise ValueError("Rigid-body composition requires energy-only evaluation")
        coefficients = _molecular_exclusion_coefficients(
            composition, particles.data, systems
        )
        if coefficients is not None:
            prepared = composition.potential(
                coefficients,
                gradients,
                hessian_lens,
                cache_lens,
                patch_idx_view,
            )
            return ScaledPotential(prepared, -1)
    excl_view = pipe(
        particles_view, functools.partial(_ewald_particle_table, excluded_pairs=True)
    )
    excl_probe = _ewald_probe(probe, excluded_pairs=True)
    excl_rg = GraphConstructor(
        particles=excl_view,
        systems=systems_view,
        neighborlist=lambda _: all_connected_neighborlist,
        probe=excl_probe,
    )
    exclusion_correction = PotentialFromEnergy(
        energy_fn=pairwise_coulomb_energy,
        composer=LocalSumComposer(GraphInputConstructor(excl_rg, lambda x: None)),
        gradient_lens=lens(lambda x: x.graph, cls=GraphPotentialInput).nest(
            gradient_lens
        ),
        hessian_lens=hessian_lens,
        cache_lens=cache_lens,
        hessian_idx_view=hessian_idx_view,
        patch_idx_view=patch_idx_view,
    )
    return ScaledPotential(exclusion_correction, -1)


def make_ewald_potential[
    State,
    Ptch: Patch[Any],
    Gradients,
    Hessians,
](
    particles_view: View[State, Table[ParticleId, IsEwaldPointData]],
    systems_view: View[State, Table[SystemId, HasCell[Periodic3D]]],
    neighborlist_view: View[State, NeighborList[Literal[2]]],
    parameter_lens: Lens[State, EwaldParameters],
    cache_lens: Lens[State, EwaldCache[Gradients, Hessians]] | None,
    probe: Probe[State, Ptch, IsParticleProbe[IsEwaldPointData]] | None,
    gradient_lens: Lens[PointCloud[IsEwaldPointData, HasCell[Periodic3D]], Gradients],
    hessian_lens: Lens[Gradients, Hessians],
    hessian_idx_view: View[State, Hessians],
    patch_idx_view: View[State, PotentialOut[Gradients, Hessians]] | None = None,
    include_exclusion_mask: bool = False,
    *,
    composition: RigidBodyComposition[State, IsChargedTemplate] | None = None,
) -> EwaldPotential[State, Gradients, Hessians, Ptch]:
    """Combine real-space, reciprocal-space and self-interaction energies.

    Compute all same-system interactions before subtracting optional molecular
    exclusions.

    Args:
        particles_view: View of particles with charges and inclusion/exclusion groups.
        systems_view: View of the system table and periodic cells.
        neighborlist_view: View of the real-space pair neighbor list.
        parameter_lens: Lens to Ewald parameters.
        cache_lens: Optional lens to structure-factor and component-output caches.
        probe: Optional probe returning changed particles.
        gradient_lens: Lens selecting point-cloud variables to differentiate.
        hessian_lens: Lens selecting gradient entries to differentiate again.
        hessian_idx_view: View supplying Hessian row and column indices.
        patch_idx_view: Optional view supplying indices for output-cache updates.
        include_exclusion_mask: Whether to subtract molecular-exclusion pair energies.
        composition: Optional rigid-body input fixing cells and parameters for
            energy-only evaluation. Large templates retain geometric exclusions.

    Returns:
        Combined Ewald potential with four components, or five with exclusions.
    """
    atomic_view = pipe(particles_view, _ewald_particle_table)
    atomic_probe = _ewald_probe(probe)
    atomic_particles_probe: (
        Probe[State, Ptch, WithIndices[ParticleId, _EwaldAtomicParticles]] | None
    ) = (
        (lambda state, patch: atomic_probe(state, patch).particles)
        if atomic_probe is not None
        else None
    )
    lr_systems = systems_view
    lr_parameters: View[State, EwaldParameters] = parameter_lens
    if composition is not None:
        initial = composition.initial_state
        # State buffers may be donated before this potential is traced again.
        lr_systems = constant(jax.tree.map(jnp.copy, systems_view(initial)))
        lr_parameters = constant(jax.tree.map(jnp.copy, parameter_lens(initial)))
    lr_potential = make_ewald_long_range_potential(
        particles_view=atomic_view,
        systems_view=lr_systems,
        parameter_lens=lr_parameters,
        cache_lens=cache_lens,
        probe=atomic_particles_probe,
        gradient_lens=gradient_lens,
        hessian_lens=hessian_lens,
        hessian_idx_view=hessian_idx_view,
        patch_idx_view=patch_idx_view,
    )
    return _assemble_ewald_potential(
        lr_potential,
        particles_view=particles_view,
        systems_view=systems_view,
        neighborlist_view=neighborlist_view,
        parameter_view=parameter_lens,
        cache_lens=cache_lens,
        probe=probe,
        gradient_lens=gradient_lens,
        hessian_lens=hessian_lens,
        hessian_idx_view=hessian_idx_view,
        patch_idx_view=patch_idx_view,
        include_exclusion_mask=include_exclusion_mask,
        composition=composition,
    )


def _assemble_ewald_potential[
    State,
    Ptch: Patch[Any],
    Gradients,
    Hessians,
](
    long_range: Potential[State, Gradients, Hessians, Ptch],
    *,
    particles_view: View[State, Table[ParticleId, IsEwaldPointData]],
    systems_view: View[State, Table[SystemId, HasCell[Periodic3D]]],
    neighborlist_view: View[State, NeighborList[Literal[2]]],
    parameter_view: View[State, IsEwaldScreening],
    cache_lens: Lens[State, EwaldCache[Gradients, Hessians]] | None,
    probe: Probe[State, Ptch, IsParticleProbe[IsEwaldPointData]] | None,
    gradient_lens: Lens[PointCloud[IsEwaldPointData, HasCell[Periodic3D]], Gradients],
    hessian_lens: Lens[Gradients, Hessians],
    hessian_idx_view: View[State, Hessians],
    patch_idx_view: View[State, PotentialOut[Gradients, Hessians]] | None,
    include_exclusion_mask: bool,
    composition: RigidBodyComposition[State, IsChargedTemplate] | None,
) -> EwaldPotential[State, Gradients, Hessians, Ptch]:
    """Add the real-space, self and background terms to a reciprocal potential.

    The terms of the direct sum and of the particle mesh differ only in
    ``long_range``.

    Args:
        long_range: Reciprocal-space potential for the same screening.
        particles_view: View of particles with charges and inclusion/exclusion groups.
        systems_view: View of the system table and periodic cells.
        neighborlist_view: View of the real-space pair neighbor list.
        parameter_view: View of the screening and the real-space cutoff.
        cache_lens: Optional lens to component-output caches.
        probe: Optional probe returning changed particles.
        gradient_lens: Lens selecting point-cloud variables to differentiate.
        hessian_lens: Lens selecting gradient entries to differentiate again.
        hessian_idx_view: View supplying Hessian row and column indices.
        patch_idx_view: Optional view supplying indices for output-cache updates.
        include_exclusion_mask: Whether to subtract molecular-exclusion pair energies.
        composition: Optional rigid-body input for energy-only evaluation.

    Returns:
        Potential with four components, or five with exclusions.
    """
    atomic_view = pipe(particles_view, _ewald_particle_table)
    sr_potential = make_ewald_short_range_potential(
        particles_view=atomic_view,
        systems_view=systems_view,
        neighborlist_view=neighborlist_view,
        parameter_view=parameter_view,
        probe=_ewald_probe(probe),
        gradient_lens=gradient_lens,
        hessian_lens=hessian_lens,
        hessian_idx_view=hessian_idx_view,
        patch_idx_view=patch_idx_view,
        cache_lens=cache_lens.focus(lambda x: x.short_range) if cache_lens else None,
    )
    self_potential = make_ewald_self_interaction_potential(
        particles_view=atomic_view,
        systems_view=systems_view,
        parameter_view=parameter_view,
        gradient_lens=gradient_lens,
        hessian_lens=hessian_lens,
        hessian_idx_view=hessian_idx_view,
        patch_idx_view=patch_idx_view,
        cache_lens=cache_lens.focus(lambda x: x.self_interaction)
        if cache_lens
        else None,
        composition=composition,
    )

    net_charge_potential = make_ewald_net_charge_potential(
        particles_view=atomic_view,
        systems_view=systems_view,
        parameter_view=parameter_view,
        gradient_lens=gradient_lens,
        hessian_lens=hessian_lens,
        hessian_idx_view=hessian_idx_view,
        patch_idx_view=patch_idx_view,
        cache_lens=cache_lens.focus(lambda x: x.net_charge) if cache_lens else None,
        composition=composition,
    )
    components = (sr_potential, long_range, self_potential, net_charge_potential)
    if not include_exclusion_mask:
        return EwaldPotential(components)

    exclusion_correction = make_ewald_exclusion_correction_potential(
        particles_view=particles_view,
        systems_view=systems_view,
        probe=probe,
        gradient_lens=gradient_lens,
        hessian_lens=hessian_lens,
        hessian_idx_view=hessian_idx_view,
        patch_idx_view=patch_idx_view,
        cache_lens=cache_lens.focus(lambda x: x.exclusion) if cache_lens else None,
        composition=composition,
    )
    return EwaldPotential((*components, exclusion_correction))


if TYPE_CHECKING:
    _lr: EnergyFunction[Any, EwaldLongRangeInput[Any]] = ewald_long_range_energy
    _si: EnergyFunction[Any, EwaldSelfInput] = ewald_self_interaction_energy
    _nc: EnergyFunction[Any, EwaldSelfInput] = ewald_net_charge_energy
    _sr: EnergyFunction[Any, EwaldShortRangeInput] = ewald_short_range_energy

    def _check_composer(c: EwaldLongRangeComposer[Any, Any]) -> None:
        _: SumComposer[Any, Any, Any] = c
