# Copyright 2024-2026 Cusp AI
# SPDX-License-Identifier: Apache-2.0

import dataclasses
import functools
from typing import Any, Callable, Literal

import jax
import jax.numpy as jnp
import numpy as np
import numpy.testing as npt
import pytest
from jax import Array, random
from scipy.special import erfc

from kups.core import units
from kups.core.capacity import FixedCapacity
from kups.core.cell import (
    Cell,
    DeformedFrame,
    MatrixLogFrame,
    Periodic3D,
    PeriodicCell,
    TriclinicFrame,
    make_supercell,
)
from kups.core.data.index import Index
from kups.core.data.table import Table
from kups.core.data.wrappers import WithIndices
from kups.core.lens import bind, lens
from kups.core.neighborlist import AllDenseNearestNeighborList, Edges
from kups.core.result import as_result_function
from kups.core.typing import ExclusionId, InclusionId, ParticleId, SystemId
from kups.core.units import testing
from kups.core.utils.jax import astype_floating, dataclass
from kups.core.utils.kahan import KahanSummand
from kups.potential.classical.coulomb import coulomb_vacuum_energy
from kups.potential.classical.ewald import (
    EwaldCache,
    EwaldLongRangeInput,
    EwaldParameters,
    estimate_ewald_parameters,
    ewald_long_range_energy,
    ewald_net_charge_energy,
    ewald_self_interaction_energy,
    ewald_short_range_energy,
    ewald_short_range_pair_kernel,
    kvecs_from_kmax,
    prefactor,
    reciprocal_grid_bound,
    reciprocal_grid_index,
    reciprocal_grid_shifts,
    structure_factor,
)
from kups.potential.classical.ewald.potential import _is_zero_tangent
from kups.potential.classical.ewald.reciprocal import (
    _integer_phase_powers,
    _structure_factor_full,
)
from kups.potential.common.graph import GraphPotentialInput, HyperGraph, PointCloud
from test.units import CHARGE, EV, FORCE, A, as_length, as_unit

EPS = 1e-8 * CHARGE**2 / A


@dataclass
class PointCloudParticles:
    """Simple point cloud particles with positions, charges, and system index."""

    positions: units.Length
    charges: units.Charge
    system: Index[SystemId]
    inclusion: Index[InclusionId]
    exclusion: Index[ExclusionId]


@dataclass
class SystemData:
    """System data with cell and cutoff."""

    cell: Cell[Periodic3D]
    cutoff: units.Length


# The Madelung constant for a simple cubic lattice
# with alternating Na and Cl ions
# https://en.wikipedia.org/wiki/Madelung_constant
MADELUNG_CONSTANT = -1.7475646


def _make_particle_data(
    positions: Array | units.Length,
    charges: Array | units.Charge,
    n_systems: int = 1,
    *,
    system_ids: Array | None = None,
    inclusion_ids: Array | None = None,
    exclusion_ids: Array | None = None,
    inclusion_max_count: int | None = None,
    exclusion_max_count: int | None = None,
) -> PointCloudParticles:
    """Helper to build PointCloudParticles with Index fields."""
    n = len(positions)
    if system_ids is None:
        system_ids = jnp.zeros(n, dtype=int)
    if inclusion_ids is None:
        inclusion_ids = system_ids
    if exclusion_ids is None:
        exclusion_ids = jnp.arange(n, dtype=int)

    system_keys = tuple(SystemId(i) for i in range(n_systems))
    incl_keys = tuple(InclusionId(i) for i in range(int(inclusion_ids.max()) + 1))
    excl_keys = tuple(ExclusionId(i) for i in range(int(exclusion_ids.max()) + 1))

    return PointCloudParticles(
        positions=as_length(positions),
        charges=as_unit(charges, CHARGE),
        system=Index(system_keys, system_ids, inclusion_max_count, _cls=SystemId),
        inclusion=Index(
            incl_keys, inclusion_ids, inclusion_max_count, _cls=InclusionId
        ),
        exclusion=Index(
            excl_keys, exclusion_ids, exclusion_max_count, _cls=ExclusionId
        ),
    )


def _make_systems(
    cell: Cell[Periodic3D], cutoff: Array | units.Length
) -> Table[SystemId, SystemData]:
    """Build a Table[SystemId, SystemData] from a batched Cell and cutoff."""
    n_sys = cell.volume.shape[0]
    keys = tuple(SystemId(i) for i in range(n_sys))
    return Table(keys, SystemData(cell=cell, cutoff=as_length(cutoff)))


def _build_neighborlist(particles, systems, n_particles):
    """Build neighbor list with sufficient initial capacity.

    Args:
        particles: Particle table.
        systems: System table.
        n_particles: Number of particles (used as avg edges per particle).
            Total capacity = n_particles * n_particles (dense O(N^2)).
    """
    cutoffs = systems.map_data(lambda d: d.cutoff)

    @jax.jit
    @as_result_function
    def nn_search(neighborlist: AllDenseNearestNeighborList):
        return neighborlist(particles, systems)

    # avg_edges is per-particle; total = avg_edges * n_particles.
    # Using n_particles gives total = n_particles^2, sufficient for dense lists.
    statics = AllDenseNearestNeighborList(
        avg_edges=FixedCapacity(n_particles),
        avg_image_candidates=FixedCapacity(n_particles),
        cutoffs=cutoffs,
    )
    while (edge_result := nn_search(statics)).failed_assertions:
        statics = edge_result.fix_or_raise(statics)
    edge_result.raise_assertion()
    return edge_result.value


def _parameters(cell, alpha, cutoff, k_max):
    """One system's parameters; plain magnitudes are read in Å and 1/Å."""
    dtype = cell.vectors.dtype

    def column(value, unit):
        return units.stack([as_unit(value, unit)]).astype(dtype)

    systems = _make_systems(cell[None], column(cutoff, A))
    return EwaldParameters.from_cutoffs(
        systems,
        systems.set_data(column(alpha, 1 / A)),
        systems.set_data(column(cutoff, A)),
        systems.set_data(column(k_max, 1 / A)),
        reciprocal_dtype=dtype,
    )


@jax.jit
def _total_energy(
    params: EwaldParameters,
    graph: HyperGraph[PointCloudParticles, SystemData, Any],
) -> units.Energy:
    """Total Ewald energy of the first system."""
    sr_inp = GraphPotentialInput(params, graph)
    lr_inp = EwaldLongRangeInput(PointCloud(graph.particles, graph.systems), params)
    return (
        ewald_short_range_energy(sr_inp).data.data[0]
        + ewald_long_range_energy(lr_inp).data.data[0]
        + ewald_self_interaction_energy(sr_inp).data.data[0]
        + ewald_net_charge_energy(sr_inp).data.data[0]
    )


class TestEwald:
    """Tests for Ewald summation and exclusion correction.

    Grouped into a single class to share JIT caches across tests.
    """

    @pytest.mark.parametrize("singleton_alpha", [False, True])
    # CPU float64 folds the erfc divisions; float32 and other backends do not.
    @pytest.mark.parametrize(
        "backend, dtype",
        [("cpu", jnp.float64), ("cpu", jnp.float32), ("gpu", jnp.float64)],
    )
    def test_short_range_kernel_values_and_radial_derivative(
        self, monkeypatch, singleton_alpha: bool, backend: str, dtype
    ) -> None:
        monkeypatch.setattr(jax, "default_backend", lambda: backend)
        parameters = TestReciprocalReduction()._input().parameters
        alpha = jnp.array([0.2] if singleton_alpha else [0.2, 0.3, 0.5, 0.4], dtype)
        parameters = bind(parameters, lambda p: p.alpha).set(
            Table.arange(alpha / A, label=SystemId)
        )
        system = Index.integer(jnp.array([[0], [2]]), n=4, label=SystemId)
        distance = jnp.array([[0.02, 0.9, 2.3, 6.1], [0.1, 1.1, 3.3, 5.5]], dtype)
        left = jnp.array([[0.4], [-0.6]], dtype)
        right = jnp.array([-0.2, 0.7, 0.0, 0.3], dtype)

        def energy(r2: Array) -> Array:
            """Pair energies in eV of squared distances in Å²."""
            return ewald_short_range_pair_kernel(
                parameters,
                left * CHARGE,
                right * CHARGE,
                jnp.zeros((*r2.shape, 3), dtype) * A,
                r2 * A**2,
                system,
            ).to(EV)

        a = np.asarray(alpha[0] if singleton_alpha else alpha[jnp.array([0, 2]), None])
        r = np.asarray(distance)
        k_e = float(units.constants.k_e.to(EV * A / CHARGE**2))
        qq = k_e * np.asarray(left * right)
        screened = erfc(a * r)
        expected = qq * screened / r
        derivative = (
            -qq
            * (screened / r**2 + 2 * a / np.sqrt(np.pi) * np.exp(-((a * r) ** 2)) / r)
            / (2 * r)
        )
        rtol = 2e-11 if dtype == jnp.float64 else 2e-5
        npt.assert_allclose(
            jax.jit(energy)(distance**2), expected, rtol=rtol, atol=1e-13
        )
        actual_derivative = jax.jit(jax.grad(lambda r2: energy(r2).sum()))(distance**2)
        npt.assert_allclose(actual_derivative, derivative, rtol=rtol, atol=1e-13)

    def test_exclusion_correction_connects_bonded_pairs(self):
        """Exclusion correction: negative vacuum Coulomb over exactly the bonded pairs.

        Setup: 4 particles in one system; (0,1) bonded at distance 1, (2,3) bonded
        at distance 1. Charges alternate +1/-1 so q_i*q_j = -1 for each bonded pair.
        """
        positions = jnp.array(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [10.0, 0.0, 0.0], [11.0, 0.0, 0.0]]
        )
        charges = jnp.array([1.0, -1.0, 1.0, -1.0])

        pdata = _make_particle_data(
            positions,
            charges,
            n_systems=1,
            inclusion_ids=jnp.array([0, 0, 1, 1]),
            inclusion_max_count=2,
        )
        particles = Table.arange(pdata, label=ParticleId)

        cell = PeriodicCell(TriclinicFrame.from_matrix((jnp.eye(3)[None] * 100.0) * A))
        systems = _make_systems(cell, jnp.array([50.0]) * A)

        # Manually build bonded-pair edges: (0,1), (1,0), (2,3), (3,2)
        edge_idx = jnp.array([[0, 1], [1, 0], [2, 3], [3, 2]])
        edge_shifts = jnp.zeros((4, 1, 3), dtype=float)
        edges = Edges(
            indices=Index(particles.keys, edge_idx),
            shifts=edge_shifts,
        )

        graph = HyperGraph(particles=particles, systems=systems, edges=edges)
        result = coulomb_vacuum_energy(GraphPotentialInput(None, graph))

        testing.assert_allclose(
            result.data.data[0],
            -2.0 * CHARGE**2 / A * units.constants.k_e,
            EV,
            rtol=1e-5,
        )

    def test_exclusion_correction_pbc_cross_boundary_bond(self):
        """Exclusion correction uses minimum-image distance for a bond across the boundary."""
        positions = jnp.array([[1.0, 0.0, 0.0], [19.0, 0.0, 0.0]])
        charges = jnp.array([1.0, -1.0])

        pdata = _make_particle_data(
            positions,
            charges,
            n_systems=1,
            inclusion_ids=jnp.array([0, 0]),
            inclusion_max_count=2,
        )
        particles = Table.arange(pdata, label=ParticleId)

        cell = PeriodicCell(TriclinicFrame.from_matrix((jnp.eye(3)[None] * 20.0) * A))
        systems = _make_systems(cell, jnp.array([50.0]) * A)

        # Manually build edges for the cross-boundary bond: (0,1), (1,0)
        # Particle 0 at x=1, particle 1 at x=19, box=20.
        # diff_vec = pos[j] - pos[i] + shift * lattice_vectors
        # Edge (0,1): 19 - 1 + shift*20 = 18 + shift*20; shift=-1 gives -2, distance=2
        # Edge (1,0): 1 - 19 + shift*20 = -18 + shift*20; shift=+1 gives +2, distance=2
        edge_idx = jnp.array([[0, 1], [1, 0]])
        edge_shifts = jnp.array([[[-1, 0, 0]], [[1, 0, 0]]])
        edges = Edges(
            indices=Index(particles.keys, edge_idx),
            shifts=edge_shifts,
        )

        graph = HyperGraph(particles=particles, systems=systems, edges=edges)
        result = coulomb_vacuum_energy(GraphPotentialInput(None, graph))

        testing.assert_allclose(
            result.data.data[0],
            -0.5 * CHARGE**2 / A * units.constants.k_e,
            EV,
            rtol=1e-5,
        )

    def test_ewald_potential_excludes_bonded_pairs(self):
        """Ewald(all pairs) - vacuum Coulomb(excluded pairs) gives exclusion-corrected energy.

        Verifies the exclusion correction identity by computing each component:
            E_with_exclusions = E_ewald_atomic - E_vacuum_coulomb_excluded
        """
        positions = jnp.array(
            [[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [10.0, 0.0, 0.0], [11.5, 0.0, 0.0]]
        )
        charges = jnp.array([1.0, -1.0, 1.0, -1.0])
        cell = PeriodicCell(
            TriclinicFrame.from_matrix((jnp.eye(3, dtype=float) * 20.0) * A)
        )

        # The exclusion-correction identity is independent of Ewald precision
        # (e_excl is checked analytically), so a coarse k-space suffices here.
        estimates = estimate_ewald_parameters(
            as_unit(charges, CHARGE), cell, epsilon_total=1e-3 * CHARGE**2 / A
        )
        params = _parameters(
            cell, estimates.alpha, estimates.real_cutoff, estimates.k_max
        )

        # 1. Atomic Ewald: no bonded exclusions
        pdata = _make_particle_data(positions, charges, n_systems=1)
        all_particles = Table.arange(pdata, label=ParticleId)
        systems = _make_systems(cell[None], params.cutoff.data)

        edges = _build_neighborlist(all_particles, systems, len(charges))

        graph = HyperGraph(particles=all_particles, systems=systems, edges=edges)
        e_atomic = _total_energy(params, graph)

        # 2. Vacuum Coulomb of the excluded (bonded) pairs via manual edges
        # Bonds: (0,1) and (2,3), all within the same image (no PBC shift needed)
        excl_edge_idx = jnp.array([[0, 1], [1, 0], [2, 3], [3, 2]])
        excl_edge_shifts = jnp.zeros((4, 1, 3), dtype=float)
        excl_edges = Edges(
            indices=Index(all_particles.keys, excl_edge_idx),
            shifts=excl_edge_shifts,
        )
        excl_graph = HyperGraph(
            particles=all_particles, systems=systems, edges=excl_edges
        )
        e_excl = coulomb_vacuum_energy(GraphPotentialInput(None, excl_graph)).data.data[
            0
        ]

        # 3. Verify the identity: E_with_exclusions = E_atomic - E_excluded
        e_with_excl = e_atomic - e_excl

        # Cross-check: analytic vacuum Coulomb for the two bonds
        q = as_unit(charges, CHARGE)
        e_excl_analytic = (
            q[0] * q[1] / (1.5 * A) + q[2] * q[3] / (1.5 * A)
        ) * units.constants.k_e
        testing.assert_allclose(e_excl, e_excl_analytic, EV, rtol=1e-5)

        # Verify the corrected energy is consistent
        testing.assert_allclose(e_with_excl, e_atomic - e_excl_analytic, EV, rtol=1e-4)

    def test_ewald_summation(self):
        eps = 5e-6
        positions = jnp.array(
            [
                [0.0, 0.0, 0.0],  # Na
                [1.0, 1.0, 0.0],  # Na
                [1.0, 0.0, 1.0],  # Na
                [0.0, 1.0, 1.0],  # Na
                [1.0, 1.0, 1.0],  # Cl
                [1.0, 0.0, 0.0],  # Cl
                [0.0, 1.0, 0.0],  # Cl
                [0.0, 0.0, 1.0],  # Cl
            ],
            dtype=float,
        )
        charges = jnp.array([-1.0, -1.0, -1.0, -1.0, 1.0, 1.0, 1.0, 1.0], dtype=float)
        cell = PeriodicCell(
            TriclinicFrame.from_matrix((jnp.eye(3, dtype=float) * 2) * A)
        )

        with npt.assert_raises(ValueError):
            estimate_ewald_parameters(
                as_unit(charges, CHARGE), cell, epsilon_total=eps * CHARGE**2 / A
            )

        # The cell needs to be at least as large as the cutoff
        REPEATS = 5
        cell, (positions, charges) = make_supercell(
            cell, REPEATS, (as_length(positions), charges), lens(lambda x: x[0])
        )
        estimates = estimate_ewald_parameters(
            as_unit(charges, CHARGE), cell, epsilon_total=eps * CHARGE**2 / A
        )
        assert estimates.error_real < eps * CHARGE**2 / A, (
            f"Real space target accuracy cannot be reached. {estimates.error_real}"
        )
        params = _parameters(
            cell, estimates.alpha, estimates.real_cutoff, estimates.k_max
        )

        pdata = _make_particle_data(positions, charges, n_systems=1)
        particles = Table.arange(pdata, label=ParticleId)
        systems = _make_systems(cell[None], params.cutoff.data)

        edges = _build_neighborlist(particles, systems, len(charges))

        graph = HyperGraph(
            particles=particles,
            systems=systems,
            edges=edges,
        )
        # The Madelung constant is the energy in units of k_e q^2 / a, with the
        # lattice constant a = 1 Angstrom for this cell.
        npt.assert_allclose(
            MADELUNG_CONSTANT * (REPEATS**3) * 4,
            _total_energy(params, graph) * A / (units.constants.k_e * CHARGE**2),
            rtol=5e-5,
        )

    def test_net_charge_energy_closed_form(self):
        """E_net matches -(pi / (2 V alpha^2)) * Q^2 in standard units."""
        L = 10.0
        positions = jnp.array([[0.0, 0.0, 0.0], [3.0, 3.0, 3.0], [6.0, 6.0, 6.0]])
        charges = jnp.array([1.0, 1.0, 0.5])  # Q = 2.5
        cell = PeriodicCell(
            TriclinicFrame.from_matrix((jnp.eye(3, dtype=float) * L) * A)
        )
        alpha = 0.4
        params = _parameters(cell, alpha, 5.0, 0.0)
        pdata = _make_particle_data(positions, charges, n_systems=1)
        particles = Table.arange(pdata, label=ParticleId)
        systems = _make_systems(cell[None], jnp.array([5.0]) * A)
        edges = _build_neighborlist(particles, systems, len(charges))
        graph = HyperGraph(particles=particles, systems=systems, edges=edges)

        e_net = ewald_net_charge_energy(GraphPotentialInput(params, graph)).data.data[0]
        Q, V = 2.5 * CHARGE, (L * A) ** 3
        expected = -jnp.pi / (2 * V * (alpha / A) ** 2) * Q**2 * units.constants.k_e
        testing.assert_allclose(e_net, expected, EV, rtol=1e-6)

    def test_terms_keep_the_dtype_of_float32_positions(self):
        """With float64 parameters, every term of float32 inputs is float32."""
        positions = jnp.array([[0.0, 0.0, 0.0], [3.0, 3.0, 3.0], [6.0, 6.0, 6.0]])
        charges = jnp.array([1.0, 1.0, 0.5])
        cell = PeriodicCell(TriclinicFrame.from_matrix(jnp.eye(3) * 10.0 * A))
        params = _parameters(cell, 0.4, 5.0, 1.5)
        particles = Table.arange(_make_particle_data(positions, charges))
        systems = _make_systems(cell[None], jnp.array([5.0]) * A)
        edges = _build_neighborlist(particles, systems, len(charges))
        graph = astype_floating(HyperGraph(particles, systems, edges), jnp.float32)
        short_range = GraphPotentialInput(params, graph)
        cloud = PointCloud(graph.particles, graph.systems)
        energies = {
            "short range": ewald_short_range_energy(short_range),
            "long range": ewald_long_range_energy(EwaldLongRangeInput(cloud, params)),
            "self": ewald_self_interaction_energy(short_range),
            "net charge": ewald_net_charge_energy(short_range),
        }
        dtypes = {name: energy.data.data.dtype for name, energy in energies.items()}
        assert dtypes == dict.fromkeys(energies, jnp.float32)

    def test_zero_kvector_excluded(self):
        """The k=0 reciprocal mode is excluded (prefactor 0); net charge replaces it."""
        L = 10.0
        cell = PeriodicCell(
            TriclinicFrame.from_matrix((jnp.eye(3, dtype=float) * L) * A)
        )
        params = _parameters(cell, 0.4, 5.0, 1.0)
        pdata = _make_particle_data(jnp.zeros((1, 3)), jnp.array([1.0]), n_systems=1)
        particles = Table.arange(pdata, label=ParticleId)
        systems = _make_systems(cell[None], jnp.array([5.0]) * A)
        inp = EwaldLongRangeInput(PointCloud(particles, systems), params, None)

        pref = prefactor(inp)
        zero = np.all(np.asarray(inp.kvecs[0].to(1 / A)) == 0, axis=-1)
        assert zero.any() and not zero.all()
        npt.assert_array_equal(pref[0, zero].to(1 / A), 0.0)
        assert bool(jnp.all(pref[0, ~zero].to(1 / A) > 0))

    def test_kvecs_are_reciprocal_to_a_general_frame(self):
        """Each k-vector satisfies k . a_i = 2 pi n_i for every lattice vector a_i."""
        vecs = jnp.array([[8.0, 1.0, 0.5], [0.3, 9.0, 1.2], [0.2, 0.7, 10.0]])
        cell = PeriodicCell(MatrixLogFrame.from_matrix(vecs * A))
        params = _parameters(cell, 0.4, 4.0, 1.0)
        pdata = _make_particle_data(jnp.zeros((1, 3)), jnp.array([1.0]), n_systems=1)
        particles = Table.arange(pdata, label=ParticleId)
        systems = _make_systems(cell[None], jnp.array([4.0]) * A)
        inp = EwaldLongRangeInput(PointCloud(particles, systems), params, None)

        shifts = params.reciprocal_lattice_shifts.data[0]
        npt.assert_allclose(
            inp.kvecs[0].to(1 / A) @ cell.vectors.to(A).T,
            2 * jnp.pi * shifts,
            rtol=0,
            atol=1e-10,
        )

    def test_net_charge_total_energy_alpha_stable(self):
        """For Q != 0 the total energy is finite and ~independent of alpha.

        The neutralizing-background correction restores alpha-independence of the
        total Ewald energy; doubling alpha leaves the (converged) total unchanged.
        """
        L = 12.0
        positions = jnp.array([[0.0, 0.0, 0.0], [6.0, 6.0, 6.0]])
        charges = jnp.array([1.0, 1.0])  # Q = 2, non-neutral
        cell = PeriodicCell(
            TriclinicFrame.from_matrix((jnp.eye(3, dtype=float) * L) * A)
        )

        rc = 5.0
        pdata = _make_particle_data(positions, charges, n_systems=1)
        particles = Table.arange(pdata, label=ParticleId)
        systems = _make_systems(cell[None], jnp.array([rc]) * A)
        edges = _build_neighborlist(particles, systems, len(charges))
        graph = HyperGraph(particles=particles, systems=systems, edges=edges)

        e_lo = _total_energy(_parameters(cell, 0.5, rc, 6.0), graph)
        e_hi = _total_energy(_parameters(cell, 1.0, rc, 6.0), graph)  # alpha doubled
        assert bool(jnp.isfinite(e_lo.to(EV))) and bool(jnp.isfinite(e_hi.to(EV)))
        testing.assert_allclose(e_lo, e_hi, EV, atol=5e-3, rtol=1e-3)


class TestEwaldParametersMake:
    """Tests for EwaldParameters.make with Table inputs."""

    @pytest.mark.parametrize("backend,expected", [("cpu", 1024), ("gpu", 8192)])
    def test_backend_tile_defaults_preserve_explicit_limits(
        self, monkeypatch, backend, expected
    ):
        monkeypatch.setattr(jax, "default_backend", lambda: backend)
        particles = Table.arange(
            _make_particle_data(
                jnp.array([[0.0, 0.0, 0.0], [5.0, 5.0, 5.0]]),
                jnp.array([1.0, -1.0]),
            ),
            label=ParticleId,
        )
        systems = Table.arange(
            SystemData(
                cell=PeriodicCell(
                    TriclinicFrame.from_matrix(jnp.eye(3)[None] * 10 * A)
                ),
                cutoff=jnp.array([4.0]) * A,
            ),
            label=SystemId,
        )
        params = EwaldParameters.make(particles, systems, EPS, real_cutoff=4.0 * A)
        assert params.reciprocal_particle_chunk_size == expected
        direct = EwaldParameters(
            params.alpha, params.cutoff, params.reciprocal_lattice_shifts, params.k_max
        )
        assert direct.reciprocal_particle_chunk_size == expected
        explicit = EwaldParameters.from_cutoffs(
            systems,
            params.alpha,
            params.cutoff,
            params.k_max,
            reciprocal_particle_chunk_size=17,
        )
        assert explicit.reciprocal_particle_chunk_size == 17

    def test_single_system(self):
        """Single NaCl system produces valid parameters."""
        L = 10.0
        positions = jnp.array([[0.0, 0.0, 0.0], [L / 2, L / 2, L / 2]])
        charges = jnp.array([1.0, -1.0])
        particles = Table.arange(
            _make_particle_data(positions, charges), label=ParticleId
        )
        cell = PeriodicCell(TriclinicFrame.from_matrix((jnp.eye(3)[None] * L) * A))
        systems = Table.arange(
            SystemData(cell=cell, cutoff=jnp.array([4.0]) * A),
            label=SystemId,
        )
        params = EwaldParameters.make(particles, systems, EPS, real_cutoff=4.0 * A)
        assert params.alpha.data.shape == (1,)
        assert float(params.alpha.data[0]) > 0
        assert len(params.cutoff.keys) == 1
        assert float(params.cutoff.data[0]) > 0
        assert params.k_max.data.shape == (1,)
        assert params.reciprocal_lattice_shifts.data.shape[1] > 0
        assert params.reciprocal_lattice_shifts.data.shape[::2] == (1, 3)

    def test_two_systems(self):
        """Two systems with different sizes produce correct shapes."""
        positions = jnp.array(
            [
                [0.0, 0.0, 0.0],
                [2.5, 2.5, 2.5],  # system 0
                [0.0, 0.0, 0.0],
                [5.0, 5.0, 5.0],  # system 1
            ]
        )
        charges = jnp.array([1.0, -1.0, 2.0, -2.0])
        sys_ids = jnp.array([0, 0, 1, 1])
        particles = Table.arange(
            _make_particle_data(positions, charges, n_systems=2, system_ids=sys_ids),
            label=ParticleId,
        )
        systems = Table(
            (SystemId(0), SystemId(1)),
            SystemData(
                cell=PeriodicCell(
                    TriclinicFrame.from_matrix(
                        jnp.stack([jnp.eye(3) * 10.0, jnp.eye(3) * 20.0]) * A
                    )
                ),
                cutoff=jnp.array([4.0, 4.0]) * A,
            ),
        )
        params = EwaldParameters.make(particles, systems, EPS, real_cutoff=4.0 * A)
        assert params.alpha.data.shape == (2,)
        assert len(params.cutoff.keys) == 2
        assert params.k_max.data.shape == (2,)
        inp = EwaldLongRangeInput(PointCloud(particles, systems), params)
        assert inp.kvecs.shape == params.reciprocal_lattice_shifts.data.shape

    def test_deformed_cells(self):
        """Relaxation cells, whose frame parameters differ in shape, give the
        parameters of their triclinic cells."""
        ids = jnp.repeat(jnp.arange(2), 8)
        matrices = jnp.array(
            [
                [[20.0, 0.0, 0.0], [2.0, 19.0, 0.0], [-1.0, 1.5, 21.0]],
                [[18.0, 0.0, 0.0], [-1.5, 17.5, 0.0], [1.0, -2.0, 19.0]],
            ]
        )
        fractional = random.uniform(random.key(0), (16, 3))
        particles = Table.arange(
            _make_particle_data(
                jnp.einsum("ni,nij->nj", fractional, matrices[ids]),
                jnp.tile(jnp.array([1.0, -1.0]), 8),
                2,
                system_ids=ids,
            ),
            label=ParticleId,
        )
        systems = _make_systems(
            PeriodicCell(TriclinicFrame.from_matrix(matrices * A)), jnp.full(2, 4.0)
        )
        deformed = bind(systems, lambda s: s.data.cell.frame).apply(
            lambda f: DeformedFrame.from_frame(
                f, cell_factor=jnp.full(2, 8.0), deformation=MatrixLogFrame
            )
        )
        expected, actual = (
            EwaldParameters.make(particles, s, EPS) for s in (systems, deformed)
        )
        for a, b in zip(
            jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True
        ):
            npt.assert_allclose(a, b, rtol=1e-12)

    def test_interleaved_systems_ignore_buffered_rows(self, monkeypatch):
        import kups.potential.classical.ewald.parameters as parameters_module

        estimated = []
        original = parameters_module.estimate_ewald_parameters

        def recorded(charges, cell, **kwargs):
            estimated.append(np.asarray(charges.to(CHARGE)).tolist())
            return original(charges, cell, **kwargs)

        monkeypatch.setattr(parameters_module, "estimate_ewald_parameters", recorded)
        charges = jnp.array([1.0, 2.0, -1.0, -2.0, 5.0, 0.5, -0.5])
        sys_ids = jnp.array([0, 1, 0, 1, 2, 0, 0])
        particles = Table.arange(
            _make_particle_data(
                jnp.zeros((7, 3)), charges, n_systems=2, system_ids=sys_ids
            ),
            label=ParticleId,
        )
        cell = PeriodicCell(
            TriclinicFrame.from_matrix(
                jnp.stack([jnp.eye(3) * 10.0, jnp.eye(3) * 8.0]) * A
            )
        )
        params = EwaldParameters.make(
            particles,
            _make_systems(cell, jnp.array([4.0, 4.0])),
            EPS,
            real_cutoff=4.0 * A,
        )
        assert estimated == [[1.0, -1.0, 0.5, -0.5], [2.0, -2.0]]
        assert params.alpha.data.shape == (2,)

    def test_custom_cutoff(self):
        """Explicit real_cutoff is respected."""
        positions = jnp.array([[0.0, 0.0, 0.0], [2.5, 2.5, 2.5]])
        charges = jnp.array([1.0, -1.0])
        particles = Table.arange(
            _make_particle_data(positions, charges), label=ParticleId
        )
        cell = PeriodicCell(TriclinicFrame.from_matrix((jnp.eye(3)[None] * 5.0) * A))
        systems = Table.arange(
            SystemData(cell=cell, cutoff=jnp.array([2.0]) * A),
            label=SystemId,
        )
        params = EwaldParameters.make(particles, systems, EPS, real_cutoff=2.0 * A)
        testing.assert_allclose(params.cutoff.data[0], 2.0, A)


def _direct_ewald_forces(
    positions: np.ndarray,
    charges: np.ndarray,
    length: float,
    alpha: float,
    cutoff: float,
    k_max: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Real and reciprocal Ewald forces over ``k_e`` by direct sums in a cubic box."""
    delta = positions[:, None] - positions[None]
    delta -= length * np.round(delta / length)
    r = np.linalg.norm(delta, axis=-1)
    r[r == 0] = np.inf
    gauss = 2 * alpha / np.sqrt(np.pi) * np.exp(-((alpha * r) ** 2))
    pair = np.where(r < cutoff, erfc(alpha * r) / r**3 + gauss / r**2, 0.0)
    real = charges[:, None] * np.einsum("ij,ijx->ix", charges * pair, delta)
    n = int(k_max * length / (2 * np.pi))
    m = np.stack(np.meshgrid(*[np.arange(-n, n + 1)] * 3, indexing="ij"), -1)
    # The first half of the cube holds one vector of every pair (k, -k).
    k = 2 * np.pi / length * m.reshape(-1, 3)[: m.size // 6]
    k2 = np.sum(k**2, axis=-1)
    k, k2 = k[k2 <= k_max**2], k2[k2 <= k_max**2]
    phase = positions @ k.T
    cos, sin = np.cos(phase), np.sin(phase)
    weight = 8 * np.pi / length**3 * np.exp(-k2 / (4 * alpha**2)) / k2
    structure = sin * (charges @ cos) - cos * (charges @ sin)
    return real, charges[:, None] * ((weight * structure) @ k)


def _rms(forces: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.sum(forces**2, axis=-1))))


class TestEstimatedForceError:
    """The estimated cutoffs split the target and have the same RMS force error."""

    @pytest.mark.parametrize("eps", [1e-4, 1e-6])
    @pytest.mark.parametrize("ordered", [False, True])
    @pytest.mark.parametrize("fixed_cutoff", [8.0, None])
    def test_reciprocal_error_matches_real_space_error(
        self, eps, ordered, fixed_cutoff
    ):
        # 216 ions on a rattled rock-salt lattice, as a crystal or with shuffled charges.
        rng = np.random.default_rng(4)
        length = 16.92
        sites = np.stack(np.meshgrid(*[np.arange(6)] * 3, indexing="ij"), -1)
        sites = sites.reshape(-1, 3)
        charges = np.where(sites.sum(-1) % 2 == 0, 1.0, -1.0)
        if not ordered:
            charges = rng.permutation(charges)
        positions = sites * length / 6 + rng.normal(0, 0.1, sites.shape)
        cell = PeriodicCell(TriclinicFrame.from_matrix(jnp.eye(3) * length * A))
        estimates = estimate_ewald_parameters(
            as_unit(jnp.asarray(charges), CHARGE),
            cell,
            real_cutoff=None if fixed_cutoff is None else fixed_cutoff * A,
            epsilon_total=eps * CHARGE**2 / A,
        )
        alpha = float(estimates.alpha.to(1 / A))
        cutoff = float(estimates.real_cutoff.to(A))
        k_max = float(estimates.k_max.to(1 / A))
        if fixed_cutoff is not None:
            assert cutoff == fixed_cutoff
        error_unit = CHARGE**2 / A
        npt.assert_allclose(
            float(estimates.error_real.to(error_unit)),
            erfc(alpha * cutoff) / cutoff,
            rtol=1e-6,
        )
        npt.assert_allclose(
            float((estimates.error_real + estimates.error_recip).to(error_unit)),
            eps,
            rtol=1e-6,
        )

        def forces(alpha, cutoff, k_max):
            return _direct_ewald_forces(
                positions, charges, length, alpha, cutoff, k_max
            )

        # Converged sums: the minimum-image sphere with erfc(5.5) and exp(-32) tails.
        wide = 5.5 / (length / 2)
        reference = np.add(*forces(wide, length / 2, 2 * wide * np.sqrt(32)))
        real, reciprocal = forces(alpha, cutoff, k_max)
        converged = forces(alpha, cutoff, 2 * alpha * np.sqrt(32))[1]
        real_error = _rms(real + converged - reference)
        reciprocal_error = _rms(reciprocal - converged)
        # Kolafa and Perram's estimate of the real-space error.
        n, volume = len(charges), length**3
        estimate = 2 * np.sqrt(n / (cutoff * volume)) * np.exp(-((alpha * cutoff) ** 2))
        assert 0.5 * estimate < real_error < 2 * estimate
        # Neither sum dominates the error nor is converged far beyond the other.
        assert 0.1 * real_error < reciprocal_error < 2 * real_error
        assert _rms(real + reciprocal - reference) < 2 * estimate


class TestStructureFactorCache:
    """Tests for the compensated structure factor cache used by incremental MC."""

    REPEATS = 4
    L = 8.0
    N_STEPS = 1000
    # (2, 2, 2) is the charge-ordering wavevector of the lattice below, where the
    # structure factor peaks at |S| = N and accumulation error is largest.
    # Single precision keeps the accumulation error well above the float64
    # reference; the test suite otherwise runs with x64 enabled.
    DTYPE = jnp.float32

    def _setup(
        self,
    ) -> tuple[
        Table[ParticleId, PointCloudParticles],
        Callable[..., EwaldLongRangeInput[Any]],
    ]:
        """Build a charge-ordered cubic lattice and a builder for its Ewald input.

        Returns:
            Tuple of the particle table and a function mapping positions (plus an
            optional cache and previous-particle data) to an Ewald input.
        """
        grid = jnp.stack(
            jnp.meshgrid(*(3 * [jnp.arange(self.REPEATS)]), indexing="ij"), axis=-1
        ).reshape(-1, 3)
        positions = (grid * (self.L / self.REPEATS)).astype(self.DTYPE) * A
        charges = ((-1.0) ** grid.sum(-1)).astype(self.DTYPE)
        cell = PeriodicCell(
            TriclinicFrame.from_matrix((jnp.eye(3, dtype=self.DTYPE) * self.L) * A)
        )
        params = _parameters(cell, 0.35, 3.0, 3.0)
        systems = _make_systems(cell[None], params.cutoff.data)
        # Indices are built once outside any trace; only positions vary.
        particles = Table.arange(
            _make_particle_data(positions, charges), label=ParticleId
        )

        def make_input(
            pos: units.Length,
            cache: EwaldCache[Any, Any] | None = None,
            changes: WithIndices[ParticleId, PointCloudParticles] | None = None,
        ) -> EwaldLongRangeInput[Any]:
            patched = bind(particles).focus(lambda p: p.data.positions).set(pos)
            rows = (
                None
                if changes is None
                else WithIndices(
                    changes.indices, (changes.data, patched[changes.indices])
                )
            )
            return EwaldLongRangeInput(
                PointCloud(patched, systems), params, cache, None, rows
            )

        return particles, make_input

    def _cache(self, summand: KahanSummand[units.Charge]) -> EwaldCache[Any, Any]:
        """Wrap a structure factor accumulator in an otherwise-zero cache."""
        return bind(
            EwaldCache.make(1, summand.value.shape[1]), lambda c: c.structure_factor
        ).set(summand)

    def _walk(self, compensated: bool) -> tuple[units.Charge, units.Length]:
        """Run a chain of single-particle moves, returning final S(k) and positions.

        Args:
            compensated: Keep the Kahan compensation between updates; if ``False``
                it is dropped each step, leaving the plain running sum.

        Returns:
            Tuple of the S(k) the energy would consume and the final positions.
        """
        particles, make_input = self._setup()
        n = len(particles)
        moved = random.randint(random.key(2), (self.N_STEPS,), 0, n)
        deltas = random.normal(random.key(1), (self.N_STEPS, 3), self.DTYPE) * 1e-4

        def step(
            carry: tuple[KahanSummand[units.Charge], units.Length],
            move: tuple[Array, Array],
        ) -> tuple[tuple[KahanSummand[units.Charge], units.Length], None]:
            sk, pos = carry
            idx, delta = move
            previous = WithIndices(
                Index.integer(idx[None], n=n, label=ParticleId),
                jax.tree.map(lambda x: x[idx][None], particles.data),
            )
            previous = (
                bind(previous).focus(lambda p: p.data.positions).set(pos[idx][None])
            )
            if not compensated:
                sk = KahanSummand.init(sk.value)
            new_pos = pos.at[idx].add(delta * A)
            sk, _ = structure_factor(make_input(new_pos, self._cache(sk), previous))
            return (sk, new_pos), None

        # WORKAROUND: https://github.com/jax-ml/jax/issues/42758
        # XLA miscompiles the moves as one lax.scan, so they loop on the host.
        jit_step = jax.jit(step)
        pos = particles.data.positions
        sk, _ = structure_factor(make_input(pos))
        for move in zip(np.asarray(moved), np.asarray(deltas), strict=True):
            (sk, pos), _ = jit_step((sk, pos), move)
        # Without compensation only the running sum survives, as before this change.
        return (sk.total if compensated else sk.value), pos

    def _reference(self, positions: units.Length) -> np.ndarray:
        """Structure factor in e of `positions` in float64, shape ``(n_kvecs, 2)``."""
        particles, make_input = self._setup()
        kvecs = np.asarray(make_input(positions).kvecs[0].to(1 / A), dtype=np.float64)
        phase = np.asarray(positions.to(A), dtype=np.float64) @ kvecs.T
        q = np.asarray(particles.data.charges.to(CHARGE), dtype=np.float64)[:, None]
        return np.stack(
            [(q * np.cos(phase)).sum(0), (q * np.sin(phase)).sum(0)], axis=-1
        )

    def test_compensation_reduces_drift(self):
        """Carrying the compensation shrinks drift over a chain of moves."""
        walks = {compensated: self._walk(compensated) for compensated in (True, False)}
        reference = self._reference(walks[True][1])
        errors = {
            compensated: float(np.abs(np.asarray(sk[0].to(CHARGE)) - reference).max())
            for compensated, (sk, _) in walks.items()
        }
        assert errors[True] < errors[False] / 4, errors


class TestReciprocalReduction:
    """Uneven batches, bounded tiles, and the full-energy derivative of a cache."""

    @pytest.mark.parametrize("grid", [False, True])
    @pytest.mark.parametrize("previous_systems", ["original", "relabelled"])
    def test_incremental_probe_with_subset_vocabulary(
        self, grid: bool, previous_systems: Literal["original", "relabelled"]
    ):
        proposal = self._proposal(self._input(grid=grid))
        previous = proposal.changes_from_prev
        assert previous is not None
        keys = proposal.point_cloud.particles.keys
        subset = Index(
            tuple(keys[i] for i in (0, 2, 3, 5, 18)),
            jnp.array([0, 1, 2, 3, 4, 5, 5]),
        )
        old, _ = previous.data
        if previous_systems != "original":
            # Preserve inactive rows while changing the system vocabulary.
            system = old.system.update_labels((SystemId(-1), *old.system.keys))
            old = bind(old, lambda p: p.system).set(system)
        proposal = bind(proposal, lambda p: p.changes_from_prev).set(
            WithIndices(subset, (old, proposal.point_cloud.particles[subset]))
        )
        actual, _ = structure_factor(proposal)
        expected, _ = structure_factor(
            bind(proposal, lambda p: (p.cache, p.cache_lens, p.changes_from_prev)).set(
                (None, None, None)
            )
        )
        testing.assert_allclose(
            actual.total, expected.total, CHARGE, rtol=1e-12, atol=1e-12
        )

    def _input(
        self,
        grid=False,
        dtype=jnp.float64,
        chunks=(7, 11),
        *,
        batch=4,
        k_max=(0.85, 0.8, 0.75, 0.8),
    ):
        n = 19  # System 3 (when present) is empty; the last two slots are inactive.
        positions = random.uniform(random.key(81), (n, 3), dtype) * 7
        charges = (
            random.normal(random.key(82), (n,), dtype).at[jnp.array([3, 4])].set(0)
        )
        ids = jnp.array([2, 0, 1, 0, 2, 1, 2, 1, 0, 2, 0, 1, 0, 2, 1, 0, 2, 4, 4])
        if batch == 1:
            ids = jnp.where(ids < 4, 0, batch)
        positions = positions.at[-2:].set(jnp.nan)
        charges = charges.at[-2:].set(jnp.nan)
        particles = Table.arange(
            _make_particle_data(positions, charges, batch, system_ids=ids),
            label=ParticleId,
        )
        matrix = jnp.array(
            [[5.0, 0.0, 0.0], [1.0, 10.0, 0.0], [-0.5, 1.5, 20.0]], dtype
        )
        cells = PeriodicCell(
            TriclinicFrame.from_matrix(
                matrix[None]
                * jnp.linspace(1.0, 1.3, batch, dtype=dtype)[:, None, None]
                * A
            )
        )
        systems = _make_systems(cells, jnp.full(batch, 3.0, dtype))
        params = EwaldParameters.from_cutoffs(
            systems,
            systems.set_data(jnp.full(batch, 0.35, dtype) / A),
            systems.set_data(jnp.full(batch, 3.0, dtype) * A),
            systems.set_data(jnp.asarray(k_max[:batch], dtype) / A),
            reciprocal_particle_chunk_size=chunks[0],
            reciprocal_k_chunk_size=chunks[1],
            reciprocal_dtype=dtype,
        )
        if not grid:
            params = dataclasses.replace(params, reciprocal_shift_bound=(0, 0, 0))
        return EwaldLongRangeInput(PointCloud(particles, systems), params)

    def _reference(self, inp):
        """Structure factors in e from float64 trigonometry, per system."""
        p = inp.point_cloud.particles.data
        kv = np.asarray(inp.kvecs.to(1 / A), dtype=np.float64)
        result = np.zeros((*kv.shape[:2], 2))
        for s in range(len(kv)):
            mask = np.asarray(p.system.isin(Index(p.system.keys, jnp.array([s]))))
            phase = np.asarray(p.positions.to(A), dtype=np.float64)[mask] @ kv[s].T
            q = np.asarray(p.charges.to(CHARGE), dtype=np.float64)[mask, None]
            result[s] = np.stack(
                ((q * np.cos(phase)).sum(0), (q * np.sin(phase)).sum(0)), axis=-1
            )
        return result

    def _proposal(self, inp):
        p = inp.point_cloud.particles
        idx = Index.integer(
            jnp.array([0, 2, 3, 5, 18, 19, 19]), n=len(p), label=ParticleId
        )
        # The two out-of-bounds probe rows deliberately carry real old data:
        # neither may subtract a particle.
        old = jax.tree.map(lambda a: a[jnp.array([0, 2, 3, 5, 18, 0, 0])], p.data)
        dtype = p.data.positions.dtype

        def value(x, unit):
            return jnp.asarray(x, dtype) * unit

        new = bind(p.data, lambda x: (x.positions, x.charges, x.system)).set(
            (
                p.data.positions.at[jnp.array([0, 2, 3, 5])]
                .add(value(0.05, A))
                .at[18]
                .set(value(1.0, A)),
                p.data.charges.at[3]
                .set(value(0.7, CHARGE))
                .at[18]
                .set(value(-0.6, CHARGE)),
                bind(p.data.system)
                .at(jnp.array([0, 2, 18]))
                .set(
                    Index(
                        p.data.system.keys,
                        jnp.array([1, 4, 2]),
                        p.data.system.max_count,
                    )
                ),
            )
        )
        sk, _ = jax.jit(structure_factor)(inp)
        cache = bind(
            EwaldCache.make(len(inp.point_cloud.systems), sk.value.shape[1]),
            lambda x: (x.structure_factor, x.prefactor),
        ).set((sk, prefactor(inp)))
        return bind(
            inp,
            lambda x: (
                x.point_cloud,
                x.cache,
                x.cache_lens,
                x.changes_from_prev,
            ),
        ).set(
            (
                bind(inp.point_cloud, lambda x: x.particles).set(p.set_data(new)),
                cache,
                lens(lambda c: c),
                WithIndices(idx, (old, p.set_data(new)[idx])),
            )
        )

    @pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
    @pytest.mark.parametrize("batch", [1, 4])
    # Chunk sizes select explicit particle and k tiles but only change the tile
    # count of phase grids, so the grid case keeps one chunk setting.
    @pytest.mark.parametrize(
        "grid,chunks", [(False, (1024, 128)), (False, (2, 11)), (True, (2, 11))]
    )
    def test_full_and_incremental(self, grid, dtype, chunks, batch):
        inp = self._input(grid, dtype, chunks, batch=batch)
        actual, _ = jax.jit(structure_factor)(inp)
        # Grid/direct phase evaluation rounds differently in float32.
        tol = 5e-6 if dtype == jnp.float32 else 2e-13
        testing.assert_allclose(
            actual.total, self._reference(inp), CHARGE, atol=tol, rtol=tol
        )

        proposal = self._proposal(inp)
        updated, patch = jax.jit(structure_factor)(proposal)
        testing.assert_allclose(
            updated.total, self._reference(proposal), CHARGE, atol=tol, rtol=tol
        )
        accept = inp.point_cloud.systems.set_data(
            jnp.array([True, False, True, False][:batch])
        )
        accepted = jax.jit(lambda c: patch(c, accept))(proposal.cache)
        for name in ("value", "compensate"):
            npt.assert_array_equal(
                getattr(accepted.structure_factor, name).to(CHARGE),
                units.where(
                    accept.data[:, None, None],
                    getattr(updated, name),
                    getattr(proposal.cache.structure_factor, name),
                ).to(CHARGE),
            )

    def test_float32_structure_factors_of_float64_inputs(self):
        inp = self._input()
        inp = bind(inp, lambda x: x.parameters).apply(
            lambda p: dataclasses.replace(p, reciprocal_dtype=jnp.float32)
        )
        full, _ = jax.jit(structure_factor)(inp)
        testing.assert_allclose(
            full.total, self._reference(inp), CHARGE, atol=5e-6, rtol=5e-6
        )
        proposal = self._proposal(inp)
        updated, _ = jax.jit(structure_factor)(proposal)
        testing.assert_allclose(
            updated.total, self._reference(proposal), CHARGE, atol=5e-6, rtol=5e-6
        )

    @pytest.mark.parametrize("batch", [1, 4])
    def test_constant_grid_matches_traced(self, batch):
        """Concrete shifts select a cropped phase grid for one system."""
        inp = self._input(True, batch=batch)
        assert inp.parameters.reciprocal_shift_bound != (0, 0, 0)
        inputs = [inp, self._proposal(inp)]
        if batch > 1:
            # Parameters for every system, a point cloud holding only system 2.
            p = inp.point_cloud.particles.data
            rows = np.flatnonzero(p.system.isin(Index.new([SystemId(2)])))
            p = jax.tree.map(lambda a: a[rows], p)
            system = Index((SystemId(2),), jnp.zeros(len(rows), int))
            p = bind(p, lambda x: x.system).set(system)
            systems = inp.point_cloud.systems
            systems = Table(
                (SystemId(2),), jax.tree.map(lambda a: a[2:3], systems.data)
            )
            inputs.append(
                bind(inp, lambda x: x.point_cloud).set(
                    PointCloud(Table.arange(p, label=ParticleId), systems)
                )
            )

        def evaluate(
            x: EwaldLongRangeInput[Any],
        ) -> tuple[units.Charge, units.Energy]:
            return structure_factor(x)[0].total, ewald_long_range_energy(x).data.data

        for x in inputs:
            # Closing over the input keeps its shifts concrete under jit.
            constant, energy = jax.jit(functools.partial(evaluate, x))()
            traced, traced_energy = jax.jit(evaluate)(x)
            testing.assert_allclose(constant, self._reference(x), CHARGE, atol=2e-13)
            testing.assert_allclose(constant, traced, CHARGE, atol=2e-13)
            testing.assert_allclose(energy, traced_energy, EV, rtol=1e-12)

        def total(x, positions):
            x = bind(x, lambda y: y.point_cloud.particles.data.positions).set(positions)
            return ewald_long_range_energy(x).data.data.sum()

        # Closing over the input keeps the shifts concrete under jit; the
        # proposal differentiates the incremental delta's JVP.
        x = inputs[1]
        pos = units.apply(jnp.nan_to_num, x.point_cloud.particles.data.positions)
        testing.assert_allclose(
            jax.jit(units.grad(functools.partial(total, x)))(pos),
            jax.jit(units.grad(total, 1))(x, pos),
            FORCE,
            rtol=1e-12,
            atol=1e-12,
        )

    @pytest.mark.parametrize(
        # Without tiles, the batch size does not change the explicit k-vector sum.
        "grid,chunks,batch",
        [
            (False, (1024, 128), 4),
            (False, (2, 11), 1),
            (False, (2, 11), 4),
            (True, (2, 11), 1),
            (True, (2, 11), 4),
        ],
    )
    def test_cached_derivatives_match_full_energy(self, grid, batch, chunks):
        proposal = self._proposal(self._input(grid, chunks=chunks, batch=batch))
        p = proposal.point_cloud.particles.data
        # Differentiate magnitudes in Å and e, finite in inactive particle slots.
        pos = jnp.nan_to_num(p.positions.to(A))
        q = jnp.nan_to_num(p.charges.to(CHARGE))
        cells = proposal.point_cloud.systems.data.cell

        def energy(pos, q, scale, incremental):
            """Long-range energy in eV."""
            particles = proposal.point_cloud.particles.set_data(
                bind(p, lambda x: (x.positions, x.charges)).set((pos * A, q * CHARGE))
            )
            systems = proposal.point_cloud.systems.map_data(
                lambda s: bind(s, lambda x: x.cell).set(
                    PeriodicCell(TriclinicFrame.from_matrix(cells.vectors * scale))
                )
            )
            inp = bind(proposal, lambda x: x.point_cloud).set(
                PointCloud(particles, systems)
            )
            if not incremental:
                inp = bind(inp, lambda x: x.changes_from_prev).set(None)
            return ewald_long_range_energy(inp).data.data.sum().to(EV)

        # Cell derivatives are taken at the cached cell, as in the virial path;
        # an actual cell move must rebuild the structure factors.
        args = (pos, q, jnp.array(1.0))
        cached = jax.jit(jax.value_and_grad(lambda *xs: energy(*xs, True), (0, 1, 2)))
        full = jax.jit(jax.value_and_grad(lambda *xs: energy(*xs, False), (0, 1, 2)))
        full_result = full(*args)
        for actual, expected in zip(
            jax.tree.leaves(cached(*args)), jax.tree.leaves(full_result)
        ):
            npt.assert_allclose(actual, expected, atol=2e-11, rtol=2e-11)

        # Full and cached evaluation share their JVP. Check that rule against
        # finite differences of values, independently for positions, charges
        # (including zero charges), and cell scale.
        value = jax.jit(lambda *xs: energy(*xs, False))
        step = 2e-5
        for i, gradient in enumerate(full_result[1]):
            direction = jnp.cos(jnp.arange(args[i].size)).reshape(args[i].shape)
            plus, minus = list(args), list(args)
            plus[i] = args[i] + step * direction
            minus[i] = args[i] - step * direction
            numerical = (value(*plus) - value(*minus)) / (2 * step)
            npt.assert_allclose(
                jnp.sum(gradient * direction), numerical, atol=2e-7, rtol=2e-7
            )

        # Mixed charge/position derivatives exercise the custom JVP twice,
        # including a zero charge on an unchanged particle.
        second_derivatives = []
        for incremental in (False, True):
            grad_pq = jax.grad(lambda x, y: energy(x, y, args[2], incremental), (0, 1))
            _, tangent = jax.jit(jax.jvp, static_argnums=0)(
                grad_pq, (pos, q), (jnp.ones_like(pos) * 0.03, jnp.ones_like(q) * 0.02)
            )
            second_derivatives.append(tangent)
        for actual, expected in zip(*second_derivatives):
            npt.assert_allclose(actual, expected, atol=2e-11, rtol=2e-11)

    def test_incremental_update_requires_cache(self):
        proposal = bind(self._proposal(self._input()), lambda x: x.cache).set(None)
        for evaluate in (structure_factor, ewald_long_range_energy):
            with pytest.raises(AssertionError):
                evaluate(proposal)

    def test_incremental_energy_reads_only_changed_rows(self):
        """Energy-only evaluation takes changed rows from ``changes_from_prev``."""
        inp = self._input()
        proposal = self._proposal(inp)
        stale = bind(proposal, lambda x: x.point_cloud).set(inp.point_cloud)
        energy = jax.jit(lambda x: ewald_long_range_energy(x).data.data)
        testing.assert_allclose(energy(stale), energy(proposal), EV, rtol=1e-12)

    @pytest.mark.parametrize("batch", [1, 4])
    def test_net_charge_energy_per_system(self, batch):
        """Interleaved, inactive and empty systems sum only their own charges."""
        inp = self._input(batch=batch)
        particles, systems = inp.point_cloud.particles, inp.point_cloud.systems
        edges = Edges(
            Index(particles.keys, jnp.zeros((0, 0), int)), jnp.zeros((0, 0, 3), int)
        )
        graph = HyperGraph(particles, systems, edges)
        energy = jax.jit(ewald_net_charge_energy)(
            GraphPotentialInput(inp.parameters, graph)
        ).data.data
        p = particles.data
        net_charge = np.array(
            [
                np.where(p.system.isin(Index.new([key])), p.charges.to(CHARGE), 0).sum()
                for key in systems.keys
            ]
        )
        alpha, volume = inp.parameters.alpha.data, systems.data.cell.volume
        expected = (
            -np.pi
            / (2 * volume * alpha**2)
            * (net_charge * CHARGE) ** 2
            * units.constants.k_e
        )
        testing.assert_allclose(energy, expected, EV, rtol=1e-12)
        assert np.all((energy.to(EV) != 0) == (net_charge != 0))

    @pytest.mark.parametrize("empty", ["particles", "kvecs", "changes"])
    def test_empty_inputs(self, empty):
        inp = self._input()
        if empty == "particles":
            inp = bind(inp, lambda x: x.point_cloud).set(
                bind(inp.point_cloud, lambda x: x.particles).set(
                    Table(
                        (),
                        jax.tree.map(lambda a: a[:0], inp.point_cloud.particles.data),
                        _cls=ParticleId,
                    )
                )
            )
        elif empty == "kvecs":
            inp = bind(
                inp, lambda x: x.parameters.reciprocal_lattice_shifts.data
            ).apply(lambda shifts: shifts[:, :0])
        else:
            inp = self._proposal(inp)
            inp = bind(inp, lambda x: x.changes_from_prev).set(
                WithIndices(
                    Index.integer(jnp.zeros(0, dtype=int), n=19, label=ParticleId),
                    jax.tree.map(lambda a: a[:0], inp.changes_from_prev.data),
                )
            )
        sk, _ = jax.jit(structure_factor)(inp)
        expected = (
            inp.cache.structure_factor.total
            if empty == "changes"
            else self._reference(inp)
        )
        testing.assert_allclose(sk.total, expected, CHARGE, atol=2e-13)

    def test_invalid_chunk_size(self):
        inp = self._input()
        p = inp.point_cloud.particles.data
        for sizes in ({"particle_chunk_size": 0}, {"k_chunk_size": -1}):
            with pytest.raises(ValueError, match="chunk sizes must be positive"):
                _structure_factor_full(
                    p.positions, p.charges, inp.kvecs, batch_mask=p.system, **sizes
                )


class TestReciprocalShifts:
    def test_grid_encloses_retained_vectors_with_tight_axis_bounds(self):
        inp = TestReciprocalReduction()._input(grid=True)
        bounds = inp.parameters.reciprocal_shift_bound
        assert len(set(bounds)) > 1  # Anisotropic, skew cells need distinct bounds.
        shifts = np.asarray(inp.parameters.reciprocal_lattice_shifts.data)
        npt.assert_array_equal(bounds, np.max(np.abs(shifts), axis=(0, 1)))
        assert shifts.shape[1] < (bounds[0] + 1) * (2 * bounds[1] + 1) * (
            2 * bounds[2] + 1
        )

    def test_grid_shifts_cover_the_half_space_x_major(self):
        shifts = reciprocal_grid_shifts((1, 2, 0))
        assert isinstance(shifts, np.ndarray)
        assert shifts.shape == (2 * 5 * 1, 3)
        npt.assert_array_equal(shifts[[0, 4, -1]], [[0, -2, 0], [0, 2, 0], [1, 2, 0]])
        npt.assert_array_equal(reciprocal_grid_shifts(0), [[0, 0, 0]])

    @pytest.mark.parametrize("kmax", [0.0, 1.0, 2.5])
    def test_kvecs_from_kmax_match_brute_force_sphere(self, kmax):
        matrix = jnp.array([[6.0, 0.0, 0.0], [1.5, 7.0, 0.0], [-1.0, 2.0, 9.0]])
        cell = PeriodicCell(TriclinicFrame.from_matrix(matrix * A))
        bound = reciprocal_grid_bound(cell, kmax / A)
        assert isinstance(bound, int)
        actual = kvecs_from_kmax(cell, kmax / A)
        assert isinstance(actual, np.ndarray)
        grid = np.stack(
            np.meshgrid(
                np.arange(9), np.arange(-8, 9), np.arange(-8, 9), indexing="ij"
            ),
            axis=-1,
        ).reshape(-1, 3)
        squared = ((grid @ (2 * np.pi * np.linalg.inv(matrix).T)) ** 2).sum(-1)
        expected = grid[squared <= kmax**2]
        assert np.abs(expected).max() <= bound
        npt.assert_array_equal(actual, expected)

    @pytest.mark.parametrize("grid", [False, True])
    # Different k-grids per system, one holding only k = 0.
    @pytest.mark.parametrize("k_max", [(0.85, 0.8, 0.75, 0.8), (0.0, 1.1, 0.75, 0.4)])
    def test_vectors_and_energy_against_independent_sphere(self, grid, k_max):
        inp = TestReciprocalReduction()._input(grid, k_max=k_max)
        bound = inp.parameters.reciprocal_shift_bound
        assert isinstance(bound, tuple) and len(bound) == 3
        if not grid:
            assert bound == (0, 0, 0)
        actual = np.asarray(jax.jit(lambda x: x.kvecs)(inp).to(1 / A))
        cells = np.asarray(inp.point_cloud.systems.data.cell.vectors.to(A))
        shifts = np.stack(
            np.meshgrid(
                np.arange(9), np.arange(-8, 9), np.arange(-8, 9), indexing="ij"
            ),
            axis=-1,
        ).reshape(-1, 3)
        reference_energy = []
        k_e = float(units.constants.k_e.to(EV * A / CHARGE**2))
        p = inp.point_cloud.particles.data
        for s, cell in enumerate(cells):
            vectors = shifts @ (2 * np.pi * np.linalg.inv(cell).T)
            squared = (vectors**2).sum(-1)
            inside = squared <= float(inp.parameters.k_max.data[s].to(1 / A)) ** 2
            expected = vectors[inside]
            selected = actual[s]
            # Compaction pads with k=0, whose weight is zero.
            npt.assert_allclose(
                selected[np.any(selected != 0, axis=-1)],
                expected[np.any(expected != 0, axis=-1)],
                atol=2e-15,
            )
            active = inside & (squared > 0)
            mask = np.asarray(p.system.isin(Index.new([SystemId(s)])))
            q = np.asarray(p.charges.to(CHARGE))[mask]
            pos = np.asarray(p.positions.to(A))[mask]
            sf = (q[:, None] * np.exp(1j * (pos @ vectors[active].T))).sum(0)
            k2 = squared[active]
            weights = (2 - (shifts[active, 0] == 0)) * 2 * np.pi / np.linalg.det(cell)
            alpha = float(inp.parameters.alpha.data[s].to(1 / A))
            weights *= np.exp(-k2 / (4 * alpha**2)) / k2
            reference_energy.append(np.sum(weights * np.abs(sf) ** 2) * k_e)
        energy = jax.jit(ewald_long_range_energy)(inp).data.data
        testing.assert_allclose(
            energy, np.array(reference_energy), EV, atol=2e-13, rtol=2e-13
        )

    def test_zero_cutoff_has_no_reciprocal_energy(self):
        inp = TestReciprocalReduction()._input()
        parameters = EwaldParameters.from_cutoffs(
            inp.point_cloud.systems,
            inp.parameters.alpha,
            inp.parameters.cutoff,
            inp.parameters.k_max.map_data(units.zeros_like),
        )
        assert parameters.reciprocal_shift_bound == (0, 0, 0)
        inp = bind(inp, lambda x: x.parameters).set(parameters)
        npt.assert_array_equal(jax.jit(prefactor)(inp).to(1 / A), 0)
        testing.assert_allclose(
            jax.jit(ewald_long_range_energy)(inp).data.data, 0.0, EV, atol=2e-13
        )

    @pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
    def test_cutoff_boundary_and_padding(self, dtype):
        inp = TestReciprocalReduction()._input(dtype=dtype)
        cells = PeriodicCell(
            TriclinicFrame.from_matrix(
                jnp.broadcast_to(jnp.eye(3, dtype=dtype) * 10, (4, 3, 3)) * A
            )
        )
        inp = bind(inp, lambda x: x.point_cloud.systems.data.cell).set(cells)
        systems = inp.point_cloud.systems
        params = EwaldParameters.from_cutoffs(
            systems,
            inp.parameters.alpha,
            inp.parameters.cutoff,
            systems.set_data(jnp.full(4, 2 * jnp.pi / 10, dtype) / A),
        )
        inp = bind(inp, lambda x: x.parameters).set(params)
        result = jax.jit(as_result_function(lambda x: x.kvecs))(inp)
        result.raise_assertion()
        assert np.isfinite(np.asarray(result.value.to(1 / A))).all()
        n_kvecs = params.reciprocal_lattice_shifts.data.shape[1]
        padded = bind(inp, lambda x: x.parameters.reciprocal_lattice_shifts.data).apply(
            lambda shifts: jnp.pad(shifts, ((0, 0), (0, 5), (0, 0)))
        )
        padded_vectors = jax.jit(lambda x: x.kvecs)(padded)
        testing.assert_allclose(padded_vectors[:, :n_kvecs], result.value, 1 / A)
        npt.assert_array_equal(padded_vectors[:, n_kvecs:].to(1 / A), 0)

    def test_grid_index_locates_grid_shifts(self):
        bound = (1, 2, 3)
        grid = reciprocal_grid_shifts(bound)
        expected = np.array([[5, 0, 17], [len(grid) - 1, 9, 9]])
        index = reciprocal_grid_index(grid[expected], bound)
        # Concrete shifts give NumPy indices, traced ones JAX indices.
        assert isinstance(index, np.ndarray)
        npt.assert_array_equal(index, expected)
        traced = jax.jit(reciprocal_grid_index, static_argnums=1)(grid[expected], bound)
        npt.assert_array_equal(traced, expected)

    @pytest.mark.parametrize("grid", [False, True])
    def test_k_max_is_retained_and_masks_stored_shifts(self, grid):
        inp = TestReciprocalReduction()._input(grid=grid)
        assert inp.parameters.k_max is not None
        shifts = inp.parameters.reciprocal_lattice_shifts.data
        assert jnp.issubdtype(shifts.dtype, jnp.integer)
        inp = bind(inp, lambda x: x.parameters.k_max.data).apply(
            lambda cutoff: cutoff / 2
        )
        weights = jax.jit(prefactor)(inp)
        outside = (
            units.sum(inp.kvecs**2, axis=-1) > inp.parameters.k_max.data[:, None] ** 2
        )
        assert bool(outside.any())
        npt.assert_array_equal(weights[outside].to(1 / A), 0)
        npt.assert_array_equal(inp.parameters.reciprocal_lattice_shifts.data, shifts)


@pytest.mark.parametrize("n", [[0], [0, 1, 2, 3, 5, 8, 13, 14], [16, 31, 64]])
def test_integer_phase_powers_match_trigonometry(n):
    phi = random.uniform(random.key(3), (50,), minval=-40.0, maxval=40.0)
    n = np.array(n)
    actual = _integer_phase_powers(jnp.cos(phi), jnp.sin(phi), n)
    angles = np.asarray(phi)[:, None] * n
    expected = np.stack((np.cos(angles), np.sin(angles)), axis=-1)
    npt.assert_allclose(actual, expected, atol=1e-12)


def test_zero_tangent_inside_a_quantity():
    """An unperturbed quantity tangent holds a SymbolicZero and counts as absent."""
    zero = jax.custom_derivatives.SymbolicZero(jax.core.ShapedArray((3,), jnp.float64))
    assert _is_zero_tangent(zero)
    assert _is_zero_tangent(units.Quantity(zero, units.dim_of(CHARGE), units.ATOMISTIC))
    assert not _is_zero_tangent(jnp.ones(3) * CHARGE)
    assert not _is_zero_tangent(jnp.ones(3))
