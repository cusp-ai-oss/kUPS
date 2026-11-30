# Copyright 2024-2026 Cusp AI
# SPDX-License-Identifier: Apache-2.0

import dataclasses
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import numpy.testing as npt
import pytest
from pydantic import ValidationError

from kups.application.mcmc import (
    MCMCGroup,
    MCMCParticles,
    MCMCSystems,
)
from kups.application.mcmc.data import (
    BlockingSphereConfig,
    MotifParticles,
    RunConfig,
)
from kups.application.mcmc.logging import make_mcmc_logged_data
from kups.application.mcmc.rigid_body_composition import make_rigid_body_composition
from kups.application.potential.classical.blocking import (
    make_blocking_spheres_from_state,
)
from kups.application.potential.classical.ewald import make_ewald_from_state
from kups.application.potential.classical.lennard_jones import (
    make_lennard_jones_from_state,
    make_lennard_jones_tail_correction_from_state,
)
from kups.application.simulations.mcmc_rigid import (
    Config,
    MCMCState,
    MCMCStateUpdate,
    _make_potential,
    _probe,
    init_cell_tables,
    init_state,
    make_guest_stress,
    make_propagator,
)
from kups.core import units
from kups.core.cell import AnyPeriodicity, PeriodicCell, TriclinicFrame
from kups.core.data import Table, WithCache, WithIndices
from kups.core.data.buffered import Buffered
from kups.core.data.index import Index
from kups.core.lens import bind, identity_lens
from kups.core.neighborlist import Edges, UniversalNeighborlistParameters
from kups.core.neighborlist.cell_list_cache import near_blocks
from kups.core.parameter_scheduler import (
    AcceptanceHistory,
    Correlation,
    ParameterSchedulerState,
)
from kups.core.potential import (
    EMPTY,
    PotentialAsPropagator,
    PotentialOut,
    ScaledPotential,
    sum_potentials,
)
from kups.core.typing import (
    GroupId,
    HasCell,
    HasPositionsAndSystemIndex,
    Label,
    MotifId,
    MotifParticleId,
    ParticleId,
    SystemId,
)
from kups.core.units import catalog as u
from kups.core.units import testing
from kups.core.utils.kahan import KahanSummand
from kups.mcmc.moves import (
    ExchangeChanges,
    ExchangeGroupData,
    ExchangeParticleData,
    ParticlePositionChanges,
    delete_random_motif,
    exchange_changes_from_position_changes,
    insert_random_motif,
    propose_group_rotation,
    propose_group_translation,
    propose_reinsertion,
)
from kups.potential.classical.blocking import BlockingSpheresParameters
from kups.potential.classical.ewald import (
    EwaldCache,
    EwaldParameters,
    make_ewald_net_charge_potential,
)
from kups.potential.classical.lennard_jones import (
    GlobalTailCorrectedLennardJonesParameters,
)
from kups.potential.common.graph import POINTCLOUD_GEOMETRY, PointCloud
from test.units import AMU, EV, PRESSURE, A, allclose, as_length

from ._rigid_configs import (
    BOX,
    EMPTY_CIF,
    batched_co2_config,
    co2,
    co2_config,
    tmp_file,
)

L = 15.0  # box side (Ang)
N_MAX = 3  # max molecules (2 real + 1 empty slot for exchange)
PI = tuple(ParticleId(i) for i in range(N_MAX))  # particle index labels


def _build_state() -> MCMCState:
    positions = jnp.array(
        [
            [2.0, 2.0, 2.0],  # molecule 0
            [9.0, 9.0, 9.0],  # molecule 1
            [0.0, 0.0, 0.0],  # empty slot
        ]
    )
    sys_ids = jnp.zeros((N_MAX,), dtype=int)
    grp_ids = jnp.arange(N_MAX, dtype=int)

    particles = Buffered.arange(
        MCMCParticles(
            positions=as_length(positions),
            masses=jnp.full((N_MAX,), 40.0) * u.amu,
            atomic_numbers=jnp.full((N_MAX,), 18),
            charges=units.zeros((N_MAX,), u.e),
            labels=Index.new([Label("Ar")] * N_MAX),
            system=Index.integer(sys_ids, label=SystemId, max_count=N_MAX),
            group=Index.integer(grp_ids, label=GroupId, max_count=1),
            motif=Index.integer(jnp.zeros((N_MAX,), dtype=int), label=MotifParticleId),
        ),
        label=ParticleId,
    )
    groups = Buffered.arange(
        MCMCGroup(
            system=Index.integer(sys_ids, label=SystemId, max_count=N_MAX),
            motif=Index.integer(jnp.zeros((N_MAX,), dtype=int), label=MotifId),
        ),
        label=GroupId,
    )
    motifs = Table.arange(
        MotifParticles(
            positions=units.zeros((1, 3), A),
            masses=jnp.ones(1) * u.amu,
            atomic_numbers=jnp.array([18]),
            charges=units.zeros(1, u.e),
            labels=Index.new([Label("Ar")]),
            motif=Index.integer(jnp.zeros(1, dtype=int), label=MotifId, max_count=1),
        ),
        label=MotifParticleId,
    )
    systems = Table.arange(
        MCMCSystems(
            cell=PeriodicCell(TriclinicFrame.from_matrix((jnp.eye(3)[None] * L) * A)),
            temperature=jnp.array([300.0]) * u.K,
            potential_energy=KahanSummand.init(jnp.array([0.0]) * EV),
            # (n_sys, n_motifs)
            log_fugacity=units.Log(jnp.array([[0.0]]), PRESSURE),
        ),
        label=SystemId,
    )
    lj_params = WithCache(
        GlobalTailCorrectedLennardJonesParameters(
            labels=(Label("Ar"),),
            sigma=jnp.array([[3.4]]) * A,
            epsilon=jnp.array([[1.0]]) * EV,
            cutoff=Table((SystemId(0),), jnp.array([8.0]) * A),
            tail_corrected=jnp.array([[True]]),
        ),
        KahanSummand.init(
            PotentialOut(
                Table.arange(units.zeros((1,), EV), label=SystemId), EMPTY, EMPTY
            )
        ),
    )
    ewald_params = WithCache(
        EwaldParameters(
            alpha=Table((SystemId(0),), jnp.array([0.0]) / A),
            cutoff=Table((SystemId(0),), jnp.array([0.0]) * A),  # disabled
            k_max=Table((SystemId(0),), jnp.zeros(1) / A),
            reciprocal_lattice_shifts=Table(
                (SystemId(0),), jnp.zeros((1, 1, 3), dtype=int)
            ),
        ),
        EwaldCache(
            structure_factor=KahanSummand.init(units.zeros((1, 1, 2), u.e)),
            prefactor=jnp.zeros((1, 1)) / A,
            short_range=KahanSummand.init(
                PotentialOut(
                    Table.arange(units.zeros((1,), EV), label=SystemId), EMPTY, EMPTY
                )
            ),
            long_range=KahanSummand.init(
                PotentialOut(
                    Table.arange(units.zeros((1,), EV), label=SystemId), EMPTY, EMPTY
                )
            ),
            self_interaction=KahanSummand.init(
                PotentialOut(
                    Table.arange(units.zeros((1,), EV), label=SystemId), EMPTY, EMPTY
                )
            ),
            net_charge=KahanSummand.init(
                PotentialOut(
                    Table.arange(units.zeros((1,), EV), label=SystemId), EMPTY, EMPTY
                )
            ),
            exclusion=KahanSummand.init(
                PotentialOut(
                    Table.arange(units.zeros((1,), EV), label=SystemId), EMPTY, EMPTY
                )
            ),
        ),
    )
    move_params = ParameterSchedulerState(
        value=jnp.array([1.0]) * A,
        multiplicity=jnp.array([1.1]),
        target=jnp.array([0.5]),
        tolerance=jnp.array([0.05]),
        correlation=Correlation.NEGATIVE,
        bounds=(units.zeros((1,), A), jnp.array([L / 2]) * A),
        history=AcceptanceHistory(
            values=jnp.zeros((1, 10)),
            index=jnp.zeros((1,), dtype=int),
        ),
    )
    plain_params = ParameterSchedulerState(
        value=jnp.array([1.0]),
        multiplicity=move_params.multiplicity,
        target=move_params.target,
        tolerance=move_params.tolerance,
        correlation=Correlation.NEGATIVE,
        bounds=(jnp.zeros(1), jnp.array([L / 2])),
        history=move_params.history,
    )
    cell_tables = init_cell_tables(
        particles, motifs, systems, lj_params.data, ewald_params.data
    )
    return MCMCState(
        particles=particles,
        groups=groups,
        motifs=motifs,
        systems=systems,
        neighborlist_params=UniversalNeighborlistParameters(
            avg_edges=N_MAX**2,
            avg_candidates=N_MAX**2,
            avg_image_candidates=N_MAX**2,
            cells=N_MAX**2,
        ),
        lj_parameters=lj_params,
        ewald_parameters=ewald_params,
        blocking_spheres_parameters=BlockingSpheresParameters(
            radii=jnp.zeros((0,)) * A,
            positions=jnp.zeros((0, 3)) * A,
            system=Index.arange(0, label=SystemId),
            motif=Index.arange(0, label=MotifId),
        ),
        blocking_spheres_neighborlist_params=UniversalNeighborlistParameters(
            avg_edges=0,
            avg_candidates=0,
            avg_image_candidates=0,
            cells=0,
        ),
        translation_params=Table.arange(move_params, label=SystemId),
        rotation_params=Table.arange(plain_params, label=SystemId),
        reinsertion_params=Table.arange(plain_params, label=SystemId),
        exchange_params=Table.arange(plain_params, label=SystemId),
        cell_tables=cell_tables,
    )


@pytest.fixture(scope="module")
def state() -> MCMCState:
    return _build_state()


def _movement_patch(key, state, changes):
    """Convert position changes to exchange format and build update."""
    proposal = exchange_changes_from_position_changes(
        changes,
        state.particles,
        state.groups,
    )
    return MCMCStateUpdate.from_changes(key, state, proposal)


@pytest.fixture(scope="module")
def movement_update_pid0(state):
    """Cached _movement_patch result for particle 0 (reused by many tests)."""
    return _movement_patch(
        jax.random.key(0),
        state,
        ParticlePositionChanges(
            particle_ids=Index(PI, jnp.array([0])),
            new_positions=jnp.array([[3.0, 3.0, 3.0]]) * A,
        ),
    )


@pytest.fixture(scope="module")
def movement_update_newpos(state):
    """Cached _movement_patch result with new_pos=[3,4,5] for particle 0."""
    new_pos = jnp.array([[3.0, 4.0, 5.0]]) * A
    update = _movement_patch(
        jax.random.key(0),
        state,
        ParticlePositionChanges(
            particle_ids=Index(PI, jnp.array([0])), new_positions=new_pos
        ),
    )
    return update, new_pos


def _make_exchange_proposal(particle_ids, new_positions, group_ids):
    n = particle_ids.shape[0]
    gi = tuple(GroupId(i) for i in range(N_MAX))
    particle_data = ExchangeParticleData(
        new_positions=as_length(new_positions),
        group=Index.integer(group_ids, n=N_MAX, label=GroupId, max_count=1),
        system=Index.integer(
            jnp.zeros_like(group_ids), label=SystemId, max_count=N_MAX
        ),
        motif=Index.integer(jnp.zeros((n,), dtype=int), label=MotifParticleId),
    )
    group_data = ExchangeGroupData(
        motif=Index.integer(jnp.zeros((n,), dtype=int), label=MotifId),
        system=Index.integer(
            jnp.zeros((n,), dtype=int), label=SystemId, max_count=N_MAX
        ),
    )
    p_idx = Index(PI, particle_ids)
    g_idx = Index(gi, group_ids)
    return ExchangeChanges(
        particles=WithIndices(p_idx, Buffered.arange(particle_data, label=ParticleId)),
        groups=WithIndices(g_idx, Buffered.arange(group_data, label=GroupId)),
    )


@pytest.fixture(scope="module")
def exchange_update_default(state):
    """Cached _exchange_patch result for particle 2, group 2, pos=[5,5,5]."""
    proposal = _make_exchange_proposal(
        jnp.array([2]), jnp.array([[5.0, 5.0, 5.0]]), jnp.array([2])
    )
    return MCMCStateUpdate.from_changes(jax.random.key(0), state, proposal)


class TestProbe:
    def test_probe_is_identity(self, state, movement_update_pid0):
        result = _probe(state, movement_update_pid0)
        assert result is movement_update_pid0


class TestPatchFn:
    def test_new_positions_stored(self, movement_update_newpos):
        update, new_pos = movement_update_newpos
        testing.assert_allclose(update._particles.data.data.positions, new_pos, A)

    def test_indices_stored(self, state):
        ids = Index(PI, jnp.array([1]))
        update = _movement_patch(
            jax.random.key(0),
            state,
            ParticlePositionChanges(
                particle_ids=ids, new_positions=jnp.array([[5.0, 5.0, 5.0]]) * A
            ),
        )
        npt.assert_array_equal(update._particles.indices.value, [1])

    def test_non_particle_fields_from_motif(self, movement_update_pid0):
        npt.assert_array_equal(
            np.asarray(movement_update_pid0._particles.data.data.labels), [Label("Ar")]
        )
        # Masses now come from motif data (1.0), not original particles (40.0)
        testing.assert_allclose(
            movement_update_pid0._particles.data.data.masses, jnp.array([1.0]), AMU
        )

    def test_group_changes_single(self, movement_update_pid0):
        assert movement_update_pid0.groups.indices.shape == (1,)


class TestExchPatchFn:
    def test_new_positions_stored(self, state):
        new_pos = jnp.array([[5.0, 6.0, 7.0]])
        proposal = _make_exchange_proposal(jnp.array([2]), new_pos, jnp.array([2]))
        update = MCMCStateUpdate.from_changes(jax.random.key(0), state, proposal)
        testing.assert_allclose(update._particles.data.data.positions, new_pos, A)

    def test_motif_properties_used(self, exchange_update_default):
        npt.assert_array_equal(
            np.asarray(exchange_update_default._particles.data.data.labels),
            [Label("Ar")],
        )
        # Mass comes from motifs (1.0), not from the particle fixture (40.0)
        testing.assert_allclose(
            exchange_update_default._particles.data.data.masses, jnp.array([1.0]), AMU
        )

    def test_group_indices_stored(self, exchange_update_default):
        npt.assert_array_equal(exchange_update_default.groups.indices.value, [2])

    def test_returns_mcmc_state_update(self, exchange_update_default):
        assert isinstance(exchange_update_default, MCMCStateUpdate)


class TestMCMCStateUpdate:
    def test_accept_updates_position(self, state, movement_update_newpos):
        update, new_pos = movement_update_newpos
        new_state = update(
            state, state.systems.set_data(jnp.ones(len(state.systems), dtype=bool))
        )
        testing.assert_allclose(new_state.particles.data.positions[0], new_pos[0], A)

    def test_accept_leaves_other_particles(self, state, movement_update_newpos):
        update, _ = movement_update_newpos
        new_state = update(
            state, state.systems.set_data(jnp.ones(len(state.systems), dtype=bool))
        )
        testing.assert_allclose(
            new_state.particles.data.positions[1], state.particles.data.positions[1], A
        )

    def test_reject_leaves_all_positions(self, state, movement_update_newpos):
        update, _ = movement_update_newpos
        new_state = update(
            state, state.systems.set_data(jnp.zeros(len(state.systems), dtype=bool))
        )
        testing.assert_allclose(
            new_state.particles.data.positions, state.particles.data.positions, A
        )

    @pytest.mark.parametrize("accept", [True, False])
    def test_positions_only_matches_full_update_positions(
        self, state, movement_update_newpos, accept
    ):
        update, _ = movement_update_newpos
        positions_only = dataclasses.replace(update, positions_only=True)
        acc = state.systems.set_data(jnp.full(len(state.systems), accept))
        full, partial = update(state, acc), positions_only(state, acc)
        testing.assert_allclose(
            partial.particles.data.positions, full.particles.data.positions, A
        )
        testing.assert_allclose(
            partial.particles.data.masses, state.particles.data.masses, AMU
        )
        npt.assert_array_equal(
            *Index.match(partial.groups.data.system, state.groups.data.system)
        )


class TestMakePropagator:
    def test_creates_propagator(self, state):
        config = RunConfig(
            out_file="/tmp/test.h5",
            num_cycles=1,
            num_warmup_cycles=0,
            min_cycle_length=10,
        )
        potential, propagator = make_propagator(state, config)
        assert callable(propagator)
        assert callable(potential)


class TestMakeGuestStress:
    def test_evaluates_through_cache_lens(self, state: MCMCState):
        """Guest stress applies its cache patch and yields a physical tensor."""
        # Applying the patch writes back through the cache lens, which only
        # resolves if every leaf of its focus function is a settable path.
        stress = make_guest_stress(state)(jax.random.key(0), state).data.potential
        assert jnp.isfinite(stress.to(PRESSURE)).all()
        assert units.absolute(stress).to(PRESSURE).max() > 0
        testing.assert_allclose(stress, stress.swapaxes(-1, -2), PRESSURE, atol=1e-12)

    @pytest.mark.parametrize("n_hosts", [1, 2])
    def test_charged_guests_with_free_slots_match_the_per_edge_gather(
        self, n_hosts: int, monkeypatch: pytest.MonkeyPatch
    ):
        """Free slots sit on one point; their NaN pair cotangents stay off the cell."""

        def gathered_per_edge(
            self: Edges[int],
            particles: Table[ParticleId, HasPositionsAndSystemIndex],
            systems: Table[SystemId, HasCell[AnyPeriodicity]],
        ) -> units.Length:
            lattice = systems.map_data(lambda x: x.cell.materialize())
            cells = lattice[particles[self.indices[:, 0]].system][:, None]
            return cells.frame.to_real(self.shifts)

        state = init_state(jax.random.key(3), batched_co2_config(n_hosts, (2,)))
        assert len(state.particles) > int(state.particles.occupation.sum())
        stress = make_guest_stress(state)(jax.random.key(0), state).data.potential
        monkeypatch.setattr(Edges, "absolute_shifts", gathered_per_edge)
        expected = make_guest_stress(state)(jax.random.key(0), state).data.potential
        assert jnp.isfinite(stress.to(PRESSURE)).all()
        testing.assert_allclose(stress, expected, PRESSURE, rtol=1e-10)

    def test_tail_correction_stays_out_of_configurational_stress(
        self, state: MCMCState
    ):
        """The analytical tail reaches the stress only via ``tail_correction``.

        ``U_tail`` depends on the cell through the volume, so differentiating it
        would add ``(U_tail / V) * I`` to the configurational term on top of the
        closed-form correction that ``analyze_mcmc`` already sums in.
        """

        def stress(tail_corrected: bool):
            toggled = bind(state, lambda x: x.lj_parameters.data.tail_corrected).set(
                jnp.full((1, 1), tail_corrected, dtype=bool)
            )
            return make_guest_stress(toggled)(jax.random.key(0), toggled).data

        on, off = stress(True), stress(False)
        testing.assert_array_equal(on.potential, off.potential, PRESSURE)
        # Guard: without this the test would also pass if the tail vanished.
        diagonal = on.tail_correction[0].diagonal()
        assert jnp.all(diagonal.to(PRESSURE) < 0)
        testing.assert_allclose(
            off.tail_correction, units.zeros_like(off.tail_correction), PRESSURE
        )


class TestRequiredLJTypes:
    def test_keeps_empty_guest_templates_and_drops_unused_types(self):
        config = co2_config(exchange_prob=0.5, init_adsorbates=(0,))
        config = config.model_copy(
            update={
                "lj": config.lj.model_copy(
                    update={
                        "parameters": {
                            **config.lj.parameters,
                            "unused": (100.0 * A, 200.0 * EV),
                        }
                    }
                )
            }
        )
        state = init_state(jax.random.key(91), config)
        parameters = state.lj_parameters.data
        assert set(parameters.labels) == {"X1", "C_co2", "O_co2"}
        assert int(state.groups.num_occupied) == 0
        reference = GlobalTailCorrectedLennardJonesParameters.from_dict(
            config.lj.cutoff, config.lj.parameters, config.lj.mixing_rule
        )
        indices = jnp.array(
            [reference.labels.index(label) for label in parameters.labels]
        )
        for actual, full in (
            (parameters.sigma, reference.sigma),
            (parameters.epsilon, reference.epsilon),
        ):
            testing.assert_array_equal(
                actual, full[indices[:, None], indices], actual.unit
            )

    def test_missing_guest_parameters_fail_at_initialization(self):
        config = co2_config(exchange_prob=0.5, init_adsorbates=(0,))
        config = config.model_copy(
            update={
                "lj": config.lj.model_copy(
                    update={
                        "parameters": {
                            label: value
                            for label, value in config.lj.parameters.items()
                            if label != "O_co2"
                        }
                    }
                )
            }
        )
        with pytest.raises(ValueError, match="Missing Lennard-Jones parameters.*O_co2"):
            init_state(jax.random.key(92), config)


type _Corrections = tuple[
    tuple[jax.stages.Wrapped, ...], tuple[jax.stages.Wrapped, ...]
]


class TestRigidCorrections:
    @pytest.fixture(scope="class")
    def mixture(self) -> MCMCState:
        config = batched_co2_config(2, (1, 2))
        second = co2().model_copy(
            update={
                "symbols": ("C_alt", "O_alt", "O_alt"),
                "charges": jnp.array([0.5, -0.2, -0.2]) * u.e,
            }
        )
        config = config.model_copy(
            update={
                "adsorbates": (co2(), second),
                "hosts": tuple(
                    host.model_copy(
                        update={
                            "adsorbate_composition": (0.5, 0.5),
                            "adsorbate_interaction": ((0.0, 0.0), (0.0, 0.0)),
                            "blocking_spheres": ((), ()),
                        }
                    )
                    for host in config.hosts
                ),
                "lj": config.lj.model_copy(
                    update={
                        "parameters": {
                            **config.lj.parameters,
                            "X1": (2.0 * A, 0.01 * EV),
                            "C_alt": (3.0 * A, 0.004 * EV),
                            "O_alt": (2.5 * A, 0.008 * EV),
                        }
                    }
                ),
            }
        )
        state = init_state(jax.random.key(93), config)
        state = bind(state, lambda s: s.systems.data.cell).set(
            PeriodicCell(
                TriclinicFrame.from_matrix(
                    state.systems.data.cell.vectors.at[1].multiply(1.2)
                )
            )
        )
        # A charged, interacting fixed host tests the constant and cross terms.
        host = ~state.particles.data.group.valid_mask & state.particles.occupation
        return bind(state, lambda s: s.particles.data.charges).apply(
            lambda q: units.where(host, 0.3 * u.e, q)
        )

    @pytest.fixture(scope="class")
    def potentials(self, mixture: MCMCState) -> _Corrections:
        """Jitted rigid-prepared corrections and their generic references."""
        sl = identity_lens(MCMCState)
        composition = make_rigid_body_composition(
            mixture,
            PointCloud(mixture.particles, mixture.systems),
            mixture.motifs,
            sl.focus(lambda s: s.groups),
        )
        prepared_ewald = make_ewald_from_state(
            sl, _probe, include_exclusion_mask=True, composition=composition
        )
        actual = (
            make_lennard_jones_tail_correction_from_state(sl, composition=composition),
            prepared_ewald.self_interaction,
            ScaledPotential(prepared_ewald.exclusion_correction, -1),
            prepared_ewald.net_charge,
        )
        ewald = make_ewald_from_state(sl, include_exclusion_mask=True)
        reference = (
            make_lennard_jones_tail_correction_from_state(sl),
            ewald.self_interaction,
            ScaledPotential(ewald.exclusion_correction, -1),
            ewald.net_charge,
        )
        return tuple(map(jax.jit, actual)), tuple(map(jax.jit, reference))

    @pytest.mark.parametrize("term", ["tail", "ewald"])
    def test_composition_rejects_derivatives(self, mixture: MCMCState, term: str):
        """Fixed coefficients must never silently replace forces or cell derivatives."""
        from kups.application.potential.filter import POSITIONS_AND_CELL

        sl = identity_lens(MCMCState)
        composition = make_rigid_body_composition(
            mixture,
            PointCloud(mixture.particles, mixture.systems),
            mixture.motifs,
            sl.focus(lambda s: s.groups),
        )
        factory = (
            make_lennard_jones_tail_correction_from_state
            if term == "tail"
            else make_ewald_from_state
        )
        with pytest.raises(ValueError, match="energy-only"):
            factory(sl, gradient=POSITIONS_AND_CELL, composition=composition)

    def test_net_charge_composition_requires_energy_only(self, mixture: MCMCState):
        from kups.application.potential.filter import POSITIONS_AND_CELL

        sl = identity_lens(MCMCState)
        composition = make_rigid_body_composition(
            mixture,
            PointCloud(mixture.particles, mixture.systems),
            mixture.motifs,
            sl.focus(lambda s: s.groups),
        )
        with pytest.raises(ValueError, match="energy-only"):
            make_ewald_net_charge_potential(
                sl.focus(lambda s: s.particles),
                sl.focus(lambda s: s.systems),
                sl.focus(lambda s: s.ewald_parameters.data),
                POINTCLOUD_GEOMETRY.nest(POSITIONS_AND_CELL),
                composition=composition,
            )

    def test_logged_long_range_energy_includes_net_charge(self, mixture: MCMCState):
        ewald = make_ewald_from_state(identity_lens(MCMCState), _probe)
        state = mixture
        for term in (ewald.long_range, ewald.net_charge):
            state = PotentialAsPropagator(jax.jit(term))(jax.random.key(97), state)
        logged = make_mcmc_logged_data(state).per_step.view(state).systems.data
        long_range, net_charge = (
            jax.jit(term)(state).data.total_energies.data
            for term in (ewald.long_range, ewald.net_charge)
        )
        assert jnp.all(net_charge.to(EV) != 0)
        testing.assert_allclose(
            logged.ewald_long_range_energy, long_range + net_charge, EV, rtol=1e-12
        )

    def test_fixed_excluded_molecules_retain_their_energy(self, mixture: MCMCState):
        """A fixed molecule with exclusions needs the ordinary geometric term."""
        sl = identity_lens(MCMCState)
        composition = make_rigid_body_composition(
            mixture,
            PointCloud(mixture.particles, mixture.systems),
            mixture.motifs,
            sl.focus(lambda s: s.groups),
        )

        def fixed_counts(state, patch, old_input=False):
            values = jnp.zeros(
                (len(state.systems), 1 + state.motifs.data.motif.num_labels)
            )
            return state.systems.set_data(values.at[:, 0].set(1))

        composition = bind(composition, lambda c: (c.fixed_system, c.counts)).set(
            (mixture.particles.data.system, fixed_counts)
        )
        actual = (
            make_ewald_from_state(
                sl, include_exclusion_mask=True, composition=composition
            )
            .exclusion_correction(mixture)
            .data.total_energies.data
        )
        expected = (
            make_ewald_from_state(sl, include_exclusion_mask=True)
            .exclusion_correction(mixture)
            .data.total_energies.data
        )
        assert jnp.any(jnp.abs(expected.to(EV)) > 0)
        testing.assert_allclose(actual, expected, EV, rtol=1e-12, atol=1e-12)

    @pytest.mark.parametrize("move", ["translation", "rotation", "reinsertion"])
    def test_rigid_moves_leave_corrections_unchanged(
        self, mixture: MCMCState, potentials: _Corrections, move: str
    ):
        actual, reference = potentials
        args = (jax.random.key(94), mixture.particles, mixture.groups, mixture.systems)
        if move == "reinsertion":
            changes = propose_reinsertion(*args, mixture.move_capacity)
        else:
            propose = (
                propose_group_translation
                if move == "translation"
                else propose_group_rotation
            )
            widths = jnp.ones(2) * A if move == "translation" else jnp.ones(2)
            changes = propose(
                *args, mixture.systems.set_data(widths), mixture.move_capacity
            )
        update = _movement_patch(jax.random.key(95), mixture, changes)
        moved = update(mixture, mixture.systems.set_data(jnp.array([True, True])))
        for candidate, full in zip(actual, reference, strict=True):
            old = candidate(mixture).data.total_energies.data
            proposed = candidate(mixture, update).data.total_energies.data
            testing.assert_array_equal(proposed, old, EV)
            testing.assert_allclose(
                proposed,
                full(moved).data.total_energies.data,
                EV,
                rtol=1e-12,
                atol=1e-12,
            )

    def test_exchange_and_rejection_match_full_recomputation(
        self, mixture: MCMCState, potentials: _Corrections
    ):
        actual, reference = potentials
        state = mixture
        for candidate in actual:
            state = PotentialAsPropagator(candidate)(jax.random.key(96), state)
        for i in range(10):
            key = jax.random.key(100 + i)
            args = (key, state.motifs, state.particles, state.groups)
            proposal = (
                insert_random_motif(
                    *args, state.systems.map_data(lambda s: s.cell), state.move_capacity
                )
                if i < 3
                else delete_random_motif(*args, state.move_capacity)
            )
            update = MCMCStateUpdate.from_changes(key, state, proposal)
            proposed = update(state, state.systems.set_data(jnp.array([True, True])))
            accept = state.systems.set_data(jnp.array([True, i % 2 == 0]))
            outputs = [candidate(state, update) for candidate in actual]
            for out, full in zip(outputs, reference, strict=True):
                testing.assert_allclose(
                    out.data.total_energies.data,
                    full(proposed).data.total_energies.data,
                    EV,
                    rtol=1e-12,
                    atol=1e-12,
                )
            state = update(state, accept)
            for out in outputs:
                state = out.patch(state, accept)
            testing.assert_allclose(
                state.ewald_parameters.cache.self_interaction.total.total_energies.data,
                reference[1](state).data.total_energies.data,
                EV,
                atol=1e-12,
            )
            testing.assert_allclose(
                state.ewald_parameters.cache.exclusion.total.total_energies.data,
                reference[2](state).data.total_energies.data,
                EV,
                atol=1e-12,
            )
            testing.assert_allclose(
                state.ewald_parameters.cache.net_charge.total.total_energies.data,
                reference[3](state).data.total_energies.data,
                EV,
                atol=1e-12,
            )
        assert int(state.groups.data.system.counts.data[0]) == 0

    @pytest.mark.parametrize("rescale", (False, True))
    def test_prepared_reciprocal_exchange_and_rejection(
        self, mixture: MCMCState, rescale: bool
    ) -> None:
        sl = identity_lens(MCMCState)
        reference = jax.jit(make_ewald_from_state(sl).long_range)
        initial_energy = reference(mixture).data.total_energies.data
        if rescale:
            # The generic potential must read changing cells and parameters;
            # rigid preparation uses their values when the potential is built.
            mixture = bind(mixture, lambda s: s.systems.data.cell).set(
                PeriodicCell(
                    TriclinicFrame.from_matrix(mixture.systems.data.cell.vectors * 1.1)
                )
            )
            mixture = bind(mixture, lambda s: s.ewald_parameters.data.alpha).apply(
                lambda alpha: alpha * 0.9
            )
            assert not allclose(
                reference(mixture).data.total_energies.data, initial_energy, EV
            )
        composition = make_rigid_body_composition(
            mixture,
            PointCloud(mixture.particles, mixture.systems),
            mixture.motifs,
            sl.focus(lambda s: s.groups),
        )
        candidate = jax.jit(
            make_ewald_from_state(sl, _probe, composition=composition).long_range
        )
        state = PotentialAsPropagator(candidate)(jax.random.key(301), mixture)
        for i in range(6):
            key = jax.random.key(302 + i)
            args = (key, state.motifs, state.particles, state.groups)
            proposal = (
                insert_random_motif(
                    *args, state.systems.map_data(lambda s: s.cell), state.move_capacity
                )
                if i < 3
                else delete_random_motif(*args, state.move_capacity)
            )
            update = MCMCStateUpdate.from_changes(key, state, proposal)
            proposed = update(state, state.systems.set_data(jnp.array([True, True])))
            result = candidate(state, update)
            testing.assert_allclose(
                result.data.total_energies.data,
                reference(proposed).data.total_energies.data,
                EV,
                rtol=1e-12,
                atol=1e-12,
            )
            accept = state.systems.set_data(jnp.array([True, i % 2 == 0]))
            state = result.patch(update(state, accept), accept)
            testing.assert_allclose(
                state.ewald_parameters.cache.long_range.total.total_energies.data,
                reference(state).data.total_energies.data,
                EV,
                rtol=1e-12,
                atol=1e-12,
            )

    def test_prepared_reciprocal_recompiles_after_donation(
        self, mixture: MCMCState
    ) -> None:
        state = jax.tree.map(jnp.copy, mixture)
        sl = identity_lens(MCMCState)
        composition = make_rigid_body_composition(
            state,
            PointCloud(state.particles, state.systems),
            state.motifs,
            sl.focus(lambda s: s.groups),
        )
        propagate = PotentialAsPropagator(
            make_ewald_from_state(sl, _probe, composition=composition)
        )

        def evaluate(keys: jax.Array, current: MCMCState) -> MCMCState:
            return propagate(keys[0], current)

        compiled = jax.jit(evaluate, donate_argnums=(1,))
        for size in (8, 3):
            state = compiled(jax.random.split(jax.random.key(1), size), state)
            jax.block_until_ready(state)
        testing.assert_allclose(
            state.ewald_parameters.cache.long_range.total.total_energies.data,
            make_ewald_from_state(sl).long_range(state).data.total_energies.data,
            EV,
            rtol=1e-12,
            atol=1e-12,
        )

    def test_large_template_retains_geometric_periodic_exclusions(self) -> None:
        config = co2_config(exchange_prob=0.5, init_adsorbates=(1,))
        template = co2().model_copy(
            update={
                "positions": as_length(
                    [[0.0, 0.0, 0.0], [-5.0, 0.0, 0.0], [5.0, 0.0, 0.0]]
                )
            }
        )
        config = config.model_copy(update={"adsorbates": (template,)})
        state = init_state(jax.random.key(120), config)
        rows = jnp.flatnonzero(
            state.particles.data.group.valid_mask & state.particles.occupation
        )
        positions = template.positions + 7.0 * A
        state = (
            bind(state, lambda s: s.particles.data.positions).at(rows).set(positions)
        )
        sl = identity_lens(MCMCState)
        ewald = make_ewald_from_state(sl, include_exclusion_mask=True)
        reference = jax.jit(
            sum_potentials(
                make_lennard_jones_from_state(sl),
                make_lennard_jones_tail_correction_from_state(sl),
                ewald,
            )
        )
        candidate = jax.jit(_make_potential(state))
        rotation = (
            jnp.array([[1.0, -1.0, 0.0], [1.0, 1.0, 0.0], [0.0, 0.0, 2.0**0.5]])
            / 2.0**0.5
        )
        rotated = (
            bind(state, lambda s: s.particles.data.positions)
            .at(rows)
            .set((positions - 7.0 * A) @ rotation + 7.0 * A)
        )
        exclusion = jax.jit(ewald.exclusion_correction)
        old_exclusion = exclusion(state).data.total_energies.data
        new_exclusion = exclusion(rotated).data.total_energies.data
        assert float(units.absolute(new_exclusion - old_exclusion).max().to(EV)) > 0.1
        for configuration in (state, rotated):
            testing.assert_allclose(
                candidate(configuration).data.total_energies.data,
                reference(configuration).data.total_energies.data,
                EV,
                rtol=1e-12,
                atol=1e-12,
            )


def test_blocking_sphere_center_is_one_point():
    """A center of any shape but (3,) is refused at validation."""
    for center in ({"angstrom": [0.0, 0.0]}, {"angstrom": [[0.0, 0.0, 0.0]]}):
        with pytest.raises(ValidationError, match="expected \\(3,\\)"):
            BlockingSphereConfig(center=center, radius="2 angstrom")


class TestInitStateBlockingSpheres:
    """Sizing the blocking-sphere neighbor list must cover sphere-free systems too."""

    @staticmethod
    def _mixed_batch() -> Config:
        """Two-host config where only the first host defines a blocking sphere."""
        base = batched_co2_config(2, init_adsorbates=(1,))
        blocked = base.hosts[0].model_copy(
            update={
                "blocking_spheres": (
                    (
                        BlockingSphereConfig(
                            center={"angstrom": [0.0, 0.0, 0.0]}, radius="2 angstrom"
                        ),
                    ),
                )
            }
        )
        return base.model_copy(update={"hosts": (blocked, base.hosts[1])})

    def test_spheres_on_one_host_of_a_batch(self):
        state = init_state(jax.random.key(0), self._mixed_batch())
        assert state.has_blocking_spheres
        assert state.blocking_spheres_parameters.radii.shape == (1,)
        # Capacities are estimated from the batch-wide max radius, so they are populated
        # for every system rather than only the one owning the sphere.
        params = state.blocking_spheres_neighborlist_params
        assert params.avg_candidates > 0 and params.cells > 0

    def test_no_spheres_leaves_capacities_empty(self):
        state = init_state(
            jax.random.key(0), batched_co2_config(2, init_adsorbates=(1,))
        )
        assert not state.has_blocking_spheres
        assert state.blocking_spheres_neighborlist_params == (
            UniversalNeighborlistParameters(0, 0, 0, 0)
        )


class TestExchangeEnergyConsistency:
    """Incremental GCMC exchange energy must equal a full recomputation.

    The propagator accepts/rejects moves with an incrementally updated energy,
    which must match a full evaluation of the resulting configuration. On an
    insertion/deletion the molecule's intramolecular real-space (short-range)
    Ewald energy must be added/removed, not only its intermolecular pairs.
    Checked here for a deletion on a batched (multi-system) charged system.
    """

    @pytest.fixture(scope="class")
    def primed(self) -> tuple[MCMCState, jax.stages.Wrapped]:
        """A batched charged state with caches populated by a full evaluation."""
        sl = identity_lens(MCMCState)
        pot = jax.jit(
            sum_potentials(
                make_lennard_jones_from_state(sl, _probe),
                make_lennard_jones_tail_correction_from_state(sl),
                make_ewald_from_state(sl, _probe, include_exclusion_mask=True),
            )
        )
        state = init_state(
            jax.random.key(0), batched_co2_config(4, init_adsorbates=(2,))
        )
        return jax.jit(PotentialAsPropagator(pot))(jax.random.key(1), state), pot

    @staticmethod
    def _apply(
        state: MCMCState, pot: jax.stages.Wrapped, proposal: ExchangeChanges
    ) -> tuple[MCMCState, jax.Array]:
        """Accept ``proposal`` everywhere; return the new state and its incremental energy."""
        update = jax.jit(MCMCStateUpdate.from_changes)(
            jax.random.key(3), state, proposal
        )
        out = pot(state, patch=update)
        accept = Table(state.systems.keys, jnp.ones(len(state.systems), dtype=bool))
        return out.patch(update(state, accept), accept), out.data.total_energies.data

    def test_batched_deletion_matches_full(self, primed):
        state, pot = primed
        proposal = jax.jit(delete_random_motif)(
            jax.random.key(2),
            state.motifs,
            state.particles,
            state.groups,
            state.move_capacity,
        )
        new_state, e_incr = self._apply(state, pot, proposal)
        n_after = new_state.groups.data.system.counts.data
        assert int(n_after.max()) < 2, "deletion did not reduce molecule count"
        testing.assert_allclose(
            e_incr, pot(new_state).data.total_energies.data, EV, atol=1e-3
        )

    def test_batched_insertion_matches_full(self, primed):
        state, pot = primed
        proposal = jax.jit(insert_random_motif)(
            jax.random.key(2),
            state.motifs,
            state.particles,
            state.groups,
            state.systems.map_data(lambda s: s.cell),
            state.move_capacity,
        )
        new_state, e_incr = self._apply(state, pot, proposal)
        n_after = new_state.groups.data.system.counts.data
        assert int(n_after.max()) > 2, "insertion did not add a molecule"
        testing.assert_allclose(
            e_incr, pot(new_state).data.total_energies.data, EV, rtol=1e-5, atol=1e-3
        )


def test_reinsertion_onto_colliding_particle_matches_full(state: MCMCState):
    """Reinsertion must include newly formed close-contact pairs.

    Molecule 1 (isolated at ``[9, 9, 9]``) is reinserted next to
    particle 0 (at ``[2, 2, 2]``); dropping that close-contact pair would
    make the incremental delta disagree with a full evaluation.
    """
    pot = make_lennard_jones_from_state(identity_lens(MCMCState), _probe)
    state = PotentialAsPropagator(pot)(jax.random.key(0), state)

    proposal = _make_exchange_proposal(
        jnp.array([1]), jnp.array([[4.0, 2.0, 2.0]]), jnp.array([1])
    )
    update = MCMCStateUpdate.from_changes(jax.random.key(1), state, proposal)

    out = pot(state, patch=update)
    accept = Table(state.systems.keys, jnp.ones(len(state.systems), dtype=bool))
    new_state = out.patch(update(state, accept), accept)
    e_full = pot(new_state).data.total_energies.data
    assert float(e_full[0].to(EV)) > 1.0, "reinserted molecule must contact particle 0"
    testing.assert_allclose(
        out.data.total_energies.data, e_full, EV, rtol=1e-6, atol=1e-6
    )


class TestBlockingSpheresPatch:
    """A proposed move must be evaluated against the blocking spheres.

    ``movement_update_pid0`` moves particle 0 from ``[2, 2, 2]`` onto the sphere
    centre, so the patched configuration is blocked while the current one is not.
    """

    @staticmethod
    def _with_sphere(state: MCMCState) -> MCMCState:
        return bind(state, lambda x: x.blocking_spheres_parameters).set(
            BlockingSpheresParameters(
                radii=jnp.array([1.0]) * A,
                positions=jnp.array([[3.0, 3.0, 3.0]]) * A,
                system=Index.new([SystemId(0)]).populate_max_count(),
                motif=Index.new([MotifId(0)]).populate_max_count(),
            )
        )

    def test_probed_move_into_sphere_is_blocked(
        self, state: MCMCState, movement_update_pid0: MCMCStateUpdate
    ):
        pot = make_blocking_spheres_from_state(identity_lens(MCMCState), _probe)
        blocked = self._with_sphere(state)
        assert pot(blocked).data.total_energies.data[0].to(EV) == 0.0
        energy = pot(blocked, movement_update_pid0).data.total_energies.data[0]
        assert jnp.isinf(energy.to(EV))

    def test_probed_move_outside_sphere_is_free(
        self,
        state: MCMCState,
        movement_update_newpos: tuple[MCMCStateUpdate, jax.Array],
    ):
        pot = make_blocking_spheres_from_state(identity_lens(MCMCState), _probe)
        update, _ = movement_update_newpos
        energy = pot(self._with_sphere(state), update).data.total_energies.data[0]
        assert energy.to(EV) == 0.0

    def test_probe_narrows_the_query(
        self, state: MCMCState, movement_update_pid0: MCMCStateUpdate
    ):
        """The probed plan carries only the moved particle, not the whole table."""
        blocked = self._with_sphere(state)
        sl = identity_lens(MCMCState)
        ((probed, _),) = make_blocking_spheres_from_state(sl, _probe).composer(
            blocked, movement_update_pid0
        )
        ((full, _),) = make_blocking_spheres_from_state(sl).composer(
            blocked, movement_update_pid0
        )
        assert len(probed.particles) == 1
        assert len(full.particles) == len(state.particles)

    def test_unprobed_move_into_sphere_is_blocked(
        self, state: MCMCState, movement_update_pid0: MCMCStateUpdate
    ):
        pot = make_blocking_spheres_from_state(identity_lens(MCMCState))
        blocked = self._with_sphere(state)
        energy = pot(blocked, movement_update_pid0).data.total_energies.data[0]
        assert jnp.isinf(energy.to(EV))


class TestFusedPairIntegration:
    def test_empty_and_occupied_systems_match_without_noop_guard(self):
        from kups.core.propagator import propagate_and_fix
        from kups.core.result import as_result_function

        config = batched_co2_config(n_hosts=2, init_adsorbates=(2,))
        config = config.model_copy(
            update={
                "hosts": (
                    config.hosts[0].model_copy(update={"init_adsorbates": (0,)}),
                    config.hosts[1],
                )
            }
        )
        state = init_state(jax.random.key(81), config)
        initializer, guarded = make_propagator(
            state, config.run.model_copy(update={"min_cycle_length": 4})
        )
        mc = guarded.propagator.propagator
        assert mc.is_noop is not None
        baseline = replace(
            guarded,
            propagator=replace(
                guarded.propagator, propagator=replace(mc, is_noop=None)
            ),
        )
        state = propagate_and_fix(
            jax.jit(as_result_function(initializer)), jax.random.key(82), state
        )
        npt.assert_array_equal(state.groups.data.system.counts.data, [0, 2])
        reference = candidate = state
        baseline_step = jax.jit(as_result_function(baseline))
        guarded_step = jax.jit(as_result_function(guarded))
        full_energy = jax.jit(_make_potential(state))
        for key in jax.random.split(jax.random.key(83), 8):
            reference = propagate_and_fix(baseline_step, key, reference)
            candidate = propagate_and_fix(guarded_step, key, candidate)
            # Also the charged, single-image (5 Å) case of the cycle checks below.
            testing.assert_allclose(
                candidate.systems.data.potential_energy.total,
                full_energy(candidate).data.total_energies.data,
                EV,
                rtol=1e-9,
                atol=1e-10,
            )
            for (path, a), b in zip(
                jax.tree_util.tree_leaves_with_path(candidate),
                jax.tree.leaves(reference),
                strict=True,
            ):
                # An evaluated empty system leaves ~1e-34 of rounding in the
                # Ewald Kahan terms where the skipped one keeps zeros.
                npt.assert_allclose(
                    a, b, rtol=0, atol=1e-30, err_msg=jax.tree_util.keystr(path)
                )

    # One host: the charged, single-image case without exchange (no free slots)
    # of the cycle checks below. Two hosts: GCMC over interleaved systems.
    @pytest.mark.parametrize("n_hosts,exchange_prob", [(1, 0.0), (2, 0.5)])
    def test_default_layout_culls_blocks_exactly(self, n_hosts, exchange_prob):
        from kups.core.propagator import propagate_and_fix
        from kups.core.result import as_result_function

        config = co2_config(exchange_prob=exchange_prob, init_adsorbates=(40,))
        cif = tmp_file(".cif", EMPTY_CIF.replace(str(BOX), "19.0"))
        host = config.hosts[0].model_copy(update={"cif_file": cif})
        config = config.model_copy(update={"hosts": (host,) * n_hosts})
        state = init_state(jax.random.key(74), config)
        assert len(state.groups) >= 40 * n_hosts
        layout = state.cell_tables.layout
        assert layout.key_layout == "slots"
        assert layout.max_images_per_pair == 1
        initialize, cycle = make_propagator(state, config.run)
        reference = jax.jit(_make_potential(state))
        cycle_step = jax.jit(as_result_function(cycle))

        state = propagate_and_fix(
            jax.jit(as_result_function(initialize)), jax.random.key(75), state
        )
        for key in [None, *jax.random.split(jax.random.key(76), 3)]:
            if key is not None:
                state = propagate_and_fix(cycle_step, key, state)
            testing.assert_allclose(
                state.systems.data.potential_energy.total,
                reference(state).data.total_energies.data,
                EV,
                rtol=1e-9,
                # Insertions cancel Ewald terms of ~1e7 down to ~1e-1.
                atol=1e-10 if exchange_prob == 0 else 1e-7,
            )
        # Some query skips a block that holds active rows.
        table = state.cell_tables.table
        cell = state.systems.data.cell
        near = jax.vmap(near_blocks, in_axes=(0, None, None, None, None, None, None))(
            table.rows.frac,
            table.block_bounds.lower,
            table.block_bounds.upper,
            cell.vectors[0],
            cell.perpendicular_lengths[0],
            5.0 * A,
            (True, True, True),
        )
        occupied = table.block_bounds.lower[0] <= table.block_bounds.upper[0]
        active = table.rows.cell != table.sentinel_cell
        assert jnp.any(active[:, None] & occupied & ~near)

    # Cutoff 8 exceeds half the 14 Å box, so pairs interact through several images.
    @pytest.mark.parametrize(
        ("charged", "cutoff", "exchange_prob", "loadings"),
        [(False, 5.0, 0.5, (2,)), (True, 8.0, 0.5, (2,)), (True, 5.0, 0.0, (0, 2))],
    )
    def test_cycles_match_full_recomputation(
        self, charged, cutoff, exchange_prob, loadings
    ):
        from kups.core.propagator import propagate_and_fix
        from kups.core.result import as_result_function

        config = co2_config(
            exchange_prob=exchange_prob, init_adsorbates=(2,), charged=charged
        )
        host = config.hosts[0]
        config = config.model_copy(
            update={
                "hosts": tuple(
                    host.model_copy(update={"init_adsorbates": (n,)}) for n in loadings
                ),
                "lj": config.lj.model_copy(update={"cutoff": cutoff * A}),
                "ewald": config.ewald.model_copy(update={"real_cutoff": cutoff * A}),
            }
        )
        state = initial = init_state(jax.random.key(71), config)
        initialize, cycle = make_propagator(state, config.run)
        # The unfused reference grows its own neighbor lists as molecules move.
        unfused = jax.jit(
            as_result_function(PotentialAsPropagator(_make_potential(state)))
        )

        def reference(state: MCMCState) -> units.Energy:
            state = propagate_and_fix(unfused, jax.random.key(70), state)
            return state.systems.data.potential_energy.total

        cycle_step = jax.jit(as_result_function(cycle))

        state = propagate_and_fix(
            jax.jit(as_result_function(initialize)), jax.random.key(72), state
        )
        for key in jax.random.split(jax.random.key(73), 3):
            testing.assert_allclose(
                state.systems.data.potential_energy.total,
                reference(state),
                EV,
                rtol=1e-9,
                atol=1e-10,
            )
            state = propagate_and_fix(cycle_step, key, state)
        testing.assert_allclose(
            state.systems.data.potential_energy.total,
            reference(state),
            EV,
            rtol=1e-9,
            atol=1e-10,
        )
        if exchange_prob == 0:
            npt.assert_array_equal(state.groups.data.system.counts.data, loadings)
            assert not allclose(
                state.particles.data.positions, initial.particles.data.positions, A
            )
