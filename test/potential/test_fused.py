# Copyright 2024-2026 Cusp AI
# SPDX-License-Identifier: Apache-2.0

import dataclasses
from collections.abc import Callable
from functools import partial
from operator import add
from typing import Any, Literal, Protocol, TypedDict, Unpack, overload

import jax
import jax.numpy as jnp
import numpy as np
import numpy.testing as npt
import pytest

from kups.core import units
from kups.core.assertion import runtime_assert
from kups.core.capacity import FixedCapacity
from kups.core.cell import AnyPeriodicity, Cell, TriclinicFrame
from kups.core.data import Index, Table, WithIndices
from kups.core.lens import Lens, View, identity_lens, lens
from kups.core.neighborlist import (
    EmptyNeighborList,
    NeighborList,
    SelectableNeighborList,
    UniversalNeighborlistParameters,
)
from kups.core.neighborlist.adaptive import (
    AdaptiveNeighborList,
    NeighborListCandidate,
    dense_cost,
)
from kups.core.neighborlist.cell_list import CellListNeighborList
from kups.core.neighborlist.cell_list_cache import (
    CellListCache,
    CellListCacheParameters,
)
from kups.core.neighborlist.dense import DenseNearestNeighborList
from kups.core.patch import Accept, Probe
from kups.core.potential import (
    EMPTY,
    EMPTY_LENS,
    EmptyType,
    Potential,
    PotentialOut,
    ScaledPotential,
    SummedPotential,
    empty_patch_idx_view,
    sum_potentials,
)
from kups.core.result import Result, as_result_function
from kups.core.typing import (
    ExclusionId,
    HasCell,
    InclusionId,
    Label,
    ParticleId,
    SystemId,
)
from kups.core.units import testing
from kups.core.utils.jax import dataclass
from kups.core.utils.kahan import KahanSummand
from kups.potential.classical.ewald import (
    EwaldParameters,
    ewald_short_range_energy,
    ewald_short_range_pair,
)
from kups.potential.classical.lennard_jones import (
    LennardJonesParameters,
    lennard_jones_energy,
    lennard_jones_pair,
)
from kups.potential.common.energy import (
    EnergyFunction,
    LocalSumComposer,
    PotentialFromEnergy,
)
from kups.potential.common.fused import (
    FUSED_GEOMETRY,
    FusedFullInput,
    FusedInputConstructor,
    FusedLocalInput,
    FusedNeighborEnergy,
    FusedPotentialCache,
    _gpu_query_chunk_size,
    fuse_pair_potentials,
    make_fused_potential,
    sum_chunks,
)
from kups.potential.common.graph import GraphPotentialInput, HyperGraph, PointCloud
from kups.potential.common.pair import (
    PairBatch,
    PairEnergy,
    PairEnergySum,
    PairTerm,
)
from test.units import CHARGE, EV, FORCE, A

_LABELS = (Label("A"), Label("B"))
_PARAMS = CellListCacheParameters(
    chunk_size=8, max_cells_per_system=64, cell_capacity=16
)


@dataclass
class _Points:
    positions: units.Length
    labels: Index[Label]
    charges: units.Charge
    system: Index[SystemId]
    inclusion: Index[InclusionId]
    exclusion: Index[ExclusionId]


@dataclass
class _System:
    cell: Cell[AnyPeriodicity]


@dataclass
class _MiniState:
    particles: Table[ParticleId, _Points]
    systems: Table[SystemId, HasCell[AnyPeriodicity]]
    cache: KahanSummand[PotentialOut[EmptyType, EmptyType]]

    @property
    def neighborlist_params(self) -> UniversalNeighborlistParameters:
        return UniversalNeighborlistParameters(768, 384, 768, 768)


@dataclass
class _CachedState[Feat](_MiniState):
    cell_table: CellListCache[Feat]


class _Parameters(Protocol):
    @property
    def cutoff(self) -> Table[SystemId, units.Length]: ...


class _PointChanges(TypedDict, total=False):
    positions: units.Length
    labels: Index[Label]
    charges: units.Charge
    system: Index[SystemId]
    inclusion: Index[InclusionId]
    exclusion: Index[ExclusionId]


@dataclass
class _Move:
    """Proposal patch carrying the changed rows."""

    indices: Index[ParticleId]
    data: _Points

    def __call__[State: _MiniState](self, state: State, accept: Accept) -> State:
        return dataclasses.replace(
            state, particles=state.particles.update_if(accept, self.indices, self.data)
        )


def _probe(state: _MiniState, move: _Move) -> WithIndices[ParticleId, _Points]:
    del state
    return WithIndices(move.indices, move.data)


def _make_state(
    key: jax.Array,
    counts: tuple[int, ...],
    box_lengths: tuple[float, ...],
    *,
    n_inactive: int = 0,
    molecule_size: int = 3,
) -> _MiniState:
    """Random particles; the last ``molecule_size`` active atoms of each system form a
    molecule (shared exclusion group); ``n_inactive`` trailing rows per system are
    inactive (out-of-bounds inclusion, zeroed positions)."""
    keys = jax.random.split(key, 2 * len(counts))
    n_systems = len(counts)
    positions: list[jax.Array] = []
    charges: list[jax.Array] = []
    system_ids: list[np.ndarray] = []
    exclusion: list[np.ndarray] = []
    inclusion: list[np.ndarray] = []
    group = 0
    for i, (count, length) in enumerate(zip(counts, box_lengths)):
        total = count + n_inactive
        pos = jax.random.uniform(keys[2 * i], (total, 3)) * length
        first = count - molecule_size
        pos = pos.at[first + 1 : count].set(
            pos[first] + 0.4 * pos[first + 1 : count] / length
        )
        pos = pos.at[count:].set(0.0)
        positions.append(pos)
        q = jax.random.normal(keys[2 * i + 1], (total,)) * 0.5
        charges.append(jnp.where(jnp.arange(total) < count, q, 0.0))
        system_ids.append(np.full((total,), i))
        excl = np.arange(total) + group
        excl[first:count] = group + first
        exclusion.append(excl)
        inclusion.append(np.where(np.arange(total) < count, i, n_systems))
        group += total
    n = sum(counts) + n_inactive * n_systems
    particles = Table.arange(
        _Points(
            positions=jnp.concatenate(positions) * A,
            labels=Index(_LABELS, jnp.arange(n) % 2),
            charges=jnp.concatenate(charges) * CHARGE,
            system=Index(
                tuple(SystemId(i) for i in range(n_systems)),
                jnp.asarray(np.concatenate(system_ids)),
            ),
            inclusion=Index(
                tuple(InclusionId(i) for i in range(n_systems)),
                jnp.asarray(np.concatenate(inclusion)),
            ),
            # Same vocabulary as per-particle groups, so both share programs.
            exclusion=Index.integer(np.concatenate(exclusion), n=n, label=ExclusionId),
        ),
        label=ParticleId,
    )
    lattices = jnp.stack([jnp.eye(3) * length for length in box_lengths]) * A
    systems = Table.arange(
        _System(
            cell=Cell(TriclinicFrame.from_matrix(lattices), periodic=(True, True, True))
        ),
        label=SystemId,
    )
    zero = Table.arange(jnp.zeros(n_systems) * EV, label=SystemId)
    return _MiniState(
        particles, systems, KahanSummand.init(PotentialOut(zero, EMPTY, EMPTY))
    )


def _lj_params(n_systems: int, cutoff: float) -> LennardJonesParameters:
    return LennardJonesParameters.from_lorentz_berthelot_mixing(
        labels=_LABELS,
        sigma=jnp.array([1.8, 2.2]) * A,
        epsilon=jnp.array([25.0, 60.0]) * EV,
        cutoff=Table.arange(jnp.full((n_systems,), cutoff) * A, label=SystemId),
    )


def _ewald_params(n_systems: int, cutoff: float) -> EwaldParameters:
    return EwaldParameters(
        alpha=Table.arange(jnp.full((n_systems,), 0.3) / A, label=SystemId),
        cutoff=Table.arange(jnp.full((n_systems,), cutoff) * A, label=SystemId),
        k_max=Table.arange(jnp.zeros(n_systems) / A, label=SystemId),
        reciprocal_lattice_shifts=Table.arange(
            jnp.zeros((n_systems, 1, 3), dtype=int), label=SystemId
        ),
    )


def _neighborlist(params: _Parameters) -> CellListNeighborList:
    return CellListNeighborList(
        avg_candidates=FixedCapacity(768),
        avg_edges=FixedCapacity(384),
        cells=FixedCapacity(128),
        avg_image_candidates=FixedCapacity(768),
        cutoffs=params.cutoff,
    )


def _graph_full[Params: _Parameters](
    state: _MiniState,
    params: Params,
    energy_fn: EnergyFunction[
        _MiniState,
        GraphPotentialInput[Params, _Points, HasCell[AnyPeriodicity], Literal[2]],
    ],
) -> units.Energy:
    """Ground truth: materialized-edge full evaluation, per-system energies."""
    edges = _neighborlist(params)(state.particles, state.systems)
    graph = HyperGraph(state.particles, state.systems, edges)
    return energy_fn(GraphPotentialInput(params, graph)).data.data


def _with_points[State: _MiniState](
    state: State, **changes: Unpack[_PointChanges]
) -> State:
    points = dataclasses.replace(state.particles.data, **changes)
    return dataclasses.replace(state, particles=Table(state.particles.keys, points))


def _per_particle_exclusion(state: _MiniState) -> _MiniState:
    """Ewald real-space convention: every particle its own exclusion group."""
    exclusion = Index.arange(state.particles.size, label=ExclusionId)
    return _with_points(state, exclusion=exclusion)


_LJ_PAIR: PairEnergy[LennardJonesParameters, _Points, Index[Label]] = (
    lennard_jones_pair.with_particles(identity_lens(_Points))
)
_EWALD_PAIR: PairEnergy[EwaldParameters, _Points, units.Charge] = (
    ewald_short_range_pair.with_particles(identity_lens(_Points))
)
type _PairParameters = tuple[LennardJonesParameters, EwaldParameters]
_LJ_EWALD_PAIR: PairEnergySum[_PairParameters, _Points, Index[Label] | units.Charge] = (
    _LJ_PAIR.with_parameters(lambda p: p[0])
    + _EWALD_PAIR.with_parameters(lambda p: p[1])
)

_LJ: FusedNeighborEnergy[_MiniState, LennardJonesParameters, _Points, Index[Label]] = (
    FusedNeighborEnergy(_LJ_PAIR, _PARAMS)
)
_EWALD: FusedNeighborEnergy[_MiniState, EwaldParameters, _Points, units.Charge] = (
    FusedNeighborEnergy(_EWALD_PAIR, _PARAMS)
)


def _potential[State: _MiniState, Params, Feat](
    engine: FusedNeighborEnergy[State, Params, _Points, Feat],
    params: Params,
    probe: Probe[State, _Move, WithIndices[ParticleId, _Points]] | None = None,
    *,
    patch_idx_view: View[State, PotentialOut[EmptyType, EmptyType]] | None = None,
    cache_lens: Lens[State, KahanSummand[PotentialOut[EmptyType, EmptyType]]]
    | None = None,
) -> Potential[State, EmptyType, EmptyType, _Move]:
    return make_fused_potential(
        engine,
        lambda s: s.particles,
        lambda s: s.systems,
        lambda s: params,
        probe,
        EMPTY_LENS,
        EMPTY_LENS,
        EMPTY_LENS,
        patch_idx_view=patch_idx_view,
        cache_lens=cache_lens,
    )


def _step[State: _MiniState](
    potential: Potential[State, EmptyType, EmptyType, _Move],
) -> Callable[[State, _Move, Accept], Result[Any, tuple[units.Energy, State]]]:
    """One compiled program that evaluates a move and commits it.

    It returns the proposed energies and the state after applying the move's
    patch for the systems in ``accept``.
    """

    @jax.jit
    @as_result_function
    def step(state: State, move: _Move, accept: Accept) -> tuple[units.Energy, State]:
        out = potential(state, move)
        return out.data.total_energies.data, move(out.patch(state, accept), accept)

    return step


type _KeyLayout = Literal["cells", "slots"]


def _patch_indices(state: _MiniState) -> PotentialOut[EmptyType, EmptyType]:
    return empty_patch_idx_view(state)


class TestPotentialFusion:
    @pytest.mark.parametrize(
        "invalid,error,message",
        [
            ("pair", TypeError, "Graph pair term 0 must be a PairEnergy.*got str"),
            ("cache_count", ValueError, "Fused cache feature structure"),
            ("cache_features", ValueError, "Fused cache feature structure"),
            (
                "topology",
                TypeError,
                "Pair fusion requires.*radius neighbor list.*EmptyNeighborList",
            ),
            (
                "adaptive_topology",
                TypeError,
                "Pair fusion requires.*radius neighbor list.*EmptyNeighborList",
            ),
            (
                "custom_topology",
                TypeError,
                "Pair fusion requires.*radius neighbor list.*CustomCellList",
            ),
            ("cutoff", ValueError, "Neighbor-list cutoffs must cover the pair cutoffs"),
        ],
    )
    def test_invalid_inputs_rejected_at_construction(
        self,
        invalid: Literal[
            "pair",
            "cache_count",
            "cache_features",
            "topology",
            "adaptive_topology",
            "custom_topology",
            "cutoff",
        ],
        error: type[Exception],
        message: str,
    ):
        from kups.application.potential.classical.lennard_jones import (
            make_lennard_jones_from_state,
        )

        state = _make_state(jax.random.key(33), (4,), (12.0,))
        params = _lj_params(1, 3.0)
        neighbors: NeighborList[Literal[2]] = _neighborlist(params)
        if invalid in ("topology", "adaptive_topology"):
            neighbors = EmptyNeighborList(degree=2)
            if invalid == "adaptive_topology":
                neighbors = AdaptiveNeighborList(
                    (NeighborListCandidate(neighbors, dense_cost),)
                )
        elif invalid == "custom_topology":

            class CustomCellList(CellListNeighborList):
                pass

            base = _neighborlist(params)
            neighbors = CustomCellList(
                base.avg_candidates,
                base.avg_edges,
                base.cells,
                base.avg_image_candidates,
                base.cutoffs,
            )
            assert isinstance(neighbors, SelectableNeighborList)
        elif invalid == "cutoff":
            neighbors = _neighborlist(
                dataclasses.replace(params, cutoff=params.cutoff * 0.5)
            )
        potential = make_lennard_jones_from_state(
            identity_lens(_MiniState),
            parameters=params,
            neighborlist_factory=lambda state, cutoffs: neighbors,
        )
        cache = FusedPotentialCache.create(
            PairEnergySum.from_term(_LJ_PAIR),
            params,
            PointCloud(state.particles, state.systems),
            _PARAMS,
        )
        if invalid == "pair":
            assert isinstance(potential, PotentialFromEnergy)
            potential = dataclasses.replace(
                potential,
                energy_fn=dataclasses.replace(potential.energy_fn, pair="invalid"),
            )
        elif invalid in ("cache_count", "cache_features"):
            features = () if invalid == "cache_count" else (cache.table.rows.frac,)
            cache = dataclasses.replace(
                cache,
                table=cache.table._replace(
                    rows=cache.table.rows._replace(data=features)
                ),
            )
        with pytest.raises(error, match=message):
            fuse_pair_potentials(
                potential,
                state,
                lambda s: s.particles,
                lambda s: s.systems,
                lens(lambda _: cache),
            )

    @pytest.mark.parametrize(
        "particle_count,layout,expected",
        [
            pytest.param(0, _PARAMS, 1, id="empty"),
            pytest.param(14, _PARAMS, 8, id="particle-count"),
            pytest.param(4096, _PARAMS, 512, id="query-cap"),
            pytest.param(
                4096,
                dataclasses.replace(_PARAMS, cell_capacity=1024),
                64,
                id="dense-cells",
            ),
            pytest.param(
                4096,
                dataclasses.replace(_PARAMS, cell_capacity=1024, key_chunk_size=16),
                512,
                id="key-blocks",
            ),
            pytest.param(
                4096,
                dataclasses.replace(_PARAMS, max_images_per_pair=27),
                32,
                id="periodic-images",
            ),
        ],
    )
    def test_gpu_query_chunk_size(
        self, particle_count: int, layout: CellListCacheParameters, expected: int
    ):
        assert _gpu_query_chunk_size(layout, particle_count) == expected

    def test_automatic_gpu_layout_limits_padding(self, monkeypatch):
        state = _make_state(jax.random.key(32), (8, 6), (12.0, 10.0))
        params = _lj_params(2, 3.0)
        cloud = PointCloud(state.particles, state.systems)
        monkeypatch.setattr(jax, "default_backend", lambda: "gpu")
        cache = FusedPotentialCache.create(_LJ_PAIR, params, cloud)
        assert cache.table.rows.frac.shape[0] < 2 * state.particles.size

    def test_nested_sum_and_remaining_terms_with_mixed_acceptance(self):
        from kups.application.potential.classical.lennard_jones import (
            make_lennard_jones_from_state,
        )
        from kups.core.lens import identity_lens
        from kups.potential.common.energy import FullSumComposer

        state = _make_state(jax.random.key(31), (8, 6), (12.0, 10.0))
        params = _lj_params(2, 3.0)
        params = dataclasses.replace(params, sigma=params.sigma * 0.25)
        other = dataclasses.replace(
            params, cutoff=params.cutoff.set_data(jnp.full(2, 3.5) * A)
        )

        def make(parameters: LennardJonesParameters):
            return make_lennard_jones_from_state(
                identity_lens(_CachedState[tuple[Index[Label], ...]]),
                parameters=parameters,
                neighborlist_factory=lambda state, cutoffs: _neighborlist(parameters),
            )

        first, second = make(params), make(other)
        assert isinstance(first, PotentialFromEnergy)
        assert isinstance(first.composer, LocalSumComposer)
        retained = ScaledPotential(
            dataclasses.replace(
                first, composer=FullSumComposer(first.composer.constructor)
            ),
            0.25,
        )
        original = sum_potentials(first, sum_potentials(retained, second))
        pair: PairEnergySum[
            tuple[LennardJonesParameters, LennardJonesParameters], _Points, Index[Label]
        ] = _LJ_PAIR.with_parameters(lambda p: p[0]) + _LJ_PAIR.with_parameters(
            lambda p: p[1]
        )
        cache = FusedPotentialCache.create(
            pair,
            (params, other),
            PointCloud(state.particles, state.systems),
            _PARAMS,
        )
        state = _CachedState(state.particles, state.systems, cache.energy, cache.table)
        potential = fuse_pair_potentials(
            original,
            state,
            lambda s: s.particles,
            lambda s: s.systems,
            lens(lambda s: FusedPotentialCache(s.cell_table, s.cache, _PARAMS)),
            probe=_probe,
            max_queries_per_system=1,
        )
        assert isinstance(potential, SummedPotential)
        assert potential.potentials[1:] == (retained,)
        accept_all = state.systems.set_data(jnp.ones(2, bool))
        state = potential(state).patch(state, accept_all)
        for accepted in ([True, False], [False, True]):
            move = _move(
                state,
                jnp.array([0, 8]),
                state.particles.data.positions[jnp.array([0, 8])] + 0.15 * A,
            )
            proposed = move(state, accept_all)
            result = potential(state, move)
            testing.assert_allclose(
                result.data.total_energies.data,
                original(proposed).data.total_energies.data,
                EV,
                rtol=1e-10,
                atol=1e-10,
            )
            accept = state.systems.set_data(jnp.array(accepted))
            state = move(result.patch(state, accept), accept)
            testing.assert_allclose(
                potential(state).data.total_energies.data,
                original(state).data.total_energies.data,
                EV,
                rtol=1e-10,
                atol=1e-10,
            )


class TestFullEvaluation:
    @pytest.mark.parametrize(
        "local,cache,indices",
        [
            (True, False, False),
            (True, False, True),
            (True, True, False),
            (False, True, False),
            (False, False, True),
        ],
    )
    def test_incomplete_cache_rejected_at_construction(
        self, local: bool, cache: bool, indices: bool
    ):
        with pytest.raises(ValueError, match="cache"):
            _potential(
                _LJ,
                _lj_params(1, 3.0),
                _probe if local else None,
                patch_idx_view=_patch_indices if indices else None,
                cache_lens=lens(lambda s: s.cache, cls=_MiniState) if cache else None,
            )

    @pytest.mark.parametrize("old_input", [False, True])
    def test_unprobed_constructor_selects_old_or_proposed_input(self, old_input: bool):
        state = _make_state(jax.random.key(32), (4,), (12.0,))
        move = _move(
            state, jnp.array([0]), state.particles.data.positions[:1] + 0.5 * A
        )
        constructor = FusedInputConstructor(
            particles=lambda s: s.particles,
            systems=lambda s: s.systems,
            parameter_view=lambda s: s.particles.data.positions.sum(),
            pair=_LJ_PAIR.with_parameters(lambda _: _lj_params(1, 3.0)),
            probe=None,
            cell_table=lambda s: _LJ.build_cell_list_cache(
                _lj_params(s.systems.size, 3.0), PointCloud(s.particles, s.systems)
            ),
        )
        inp = constructor(state, move, old_input=old_input)
        expected = state.particles.data.positions
        if not old_input:
            expected = expected.at[0].add(0.5 * A)
        testing.assert_allclose(inp.cloud.particles.data.positions, expected, A)
        testing.assert_allclose(inp.parameters, expected.sum(), A)

    def test_lj_matches_graph_with_inactive_rows(self):
        state = _make_state(jax.random.PRNGKey(0), (24, 16), (12.0, 10.0), n_inactive=4)
        params = _lj_params(2, 3.0)
        pot = _potential(_LJ, params)
        ref = _graph_full(state, params, lennard_jones_energy)
        testing.assert_allclose(
            pot(state).data.total_energies.data, ref, EV, rtol=1e-10
        )

    def test_ewald_sr_matches_graph(self):
        state = _per_particle_exclusion(
            _make_state(jax.random.PRNGKey(1), (24, 16), (12.0, 10.0), n_inactive=4)
        )
        params = _ewald_params(2, 3.5)
        pot = _potential(_EWALD, params)
        ref = _graph_full(state, params, ewald_short_range_energy)
        testing.assert_allclose(
            pot(state).data.total_energies.data, ref, EV, rtol=1e-10
        )

    def test_float32_kernels_sum_in_float64(self):
        state = _per_particle_exclusion(
            _make_state(jax.random.PRNGKey(1), (24, 16), (12.0, 10.0), n_inactive=4)
        )
        params = _ewald_params(2, 3.5)
        engine = FusedNeighborEnergy(_EWALD_PAIR, _PARAMS, dtype=jnp.float32)
        actual = _potential(engine, params)(state).data.total_energies.data
        ref = _graph_full(state, params, ewald_short_range_energy)
        assert actual.dtype == jnp.float64
        testing.assert_allclose(actual, ref, EV, rtol=1e-4)
        cloud = PointCloud(state.particles, state.systems)
        assert (
            engine.build_cell_list_cache(params, cloud).rows.frac.dtype == jnp.float32
        )

    def test_autodiff_gradients_match_graph(self):
        state = _make_state(jax.random.PRNGKey(2), (24, 16), (12.0, 10.0), n_inactive=4)
        params = _lj_params(2, 3.0)
        edges = _neighborlist(params)(state.particles, state.systems)

        def moved(positions: units.Length) -> Table[ParticleId, _Points]:
            return _with_points(state, positions=positions).particles

        def graph_energy(positions: units.Length) -> units.Energy:
            graph = HyperGraph(moved(positions), state.systems, edges)
            return lennard_jones_energy(
                GraphPotentialInput(params, graph)
            ).data.data.sum()

        def fused_energy(positions: units.Length) -> units.Energy:
            inp = FusedFullInput(params, PointCloud(moved(positions), state.systems))
            return _LJ(inp).data.data.sum()

        x = state.particles.data.positions
        fused, graph = (
            jax.jit(as_result_function(units.grad(energy)))(x)
            for energy in (fused_energy, graph_energy)
        )
        fused.raise_assertion()
        graph.raise_assertion()
        testing.assert_allclose(fused.value, graph.value, FORCE, rtol=1e-8, atol=1e-12)

    def test_small_box_stencil_dedup(self):
        # Two bins per axis: the stencil wraps onto duplicates, which must not
        # double-count pairs; also exercises the estimated stencil width.
        state = _make_state(jax.random.PRNGKey(3), (12,), (5.0,))
        params = _lj_params(1, 2.4)
        estimated = CellListCacheParameters.estimate(
            state.particles, state.systems, params.cutoff
        )
        assert estimated.stencil_width == 8
        pot = _potential(FusedNeighborEnergy(_LJ_PAIR, estimated), params)
        ref = _graph_full(state, params, lennard_jones_energy)
        testing.assert_allclose(
            pot(state).data.total_energies.data, ref, EV, rtol=1e-10
        )


class TestPeriodicImages:
    @staticmethod
    def _setup(
        periodic: AnyPeriodicity = (True, True, True),
        key_layout: _KeyLayout = "cells",
        key_chunk_size: int | None = None,
        key_block_size: int = 8,
    ):
        state = _make_state(jax.random.key(91), (6, 5), (4.0, 10.0), n_inactive=1)
        vectors = jnp.array(
            [[[4.0, 0.0, 0.0], [1.4, 5.0, 0.0], [0.6, 0.3, 6.0]], jnp.eye(3) * 10.0]
        )
        box, lattice = state.systems.set_data((jnp.array([4.0, 10.0]), vectors))[
            state.particles.data.system
        ]
        fractions = state.particles.data.positions.to(A) / box[:, None]
        state = _with_points(
            state,
            positions=jnp.einsum("ni,nij->nj", fractions, lattice) * A,
            charges=state.particles.data.charges.at[jnp.array([6, 12])].set(
                jnp.array([0.2, -0.3]) * CHARGE
            ),
        )
        state = dataclasses.replace(
            state,
            systems=state.systems.set_data(
                _System(
                    Cell(TriclinicFrame.from_matrix(vectors * A), periodic=periodic)
                )
            ),
        )
        lj = _lj_params(2, 4.4)
        lj = dataclasses.replace(
            lj,
            sigma=lj.sigma * 0.2,
            cutoff=lj.cutoff.set_data(jnp.array([4.4, 3.5]) * A),
        )
        ew = _ewald_params(2, 5.7)
        ew = dataclasses.replace(
            ew, cutoff=ew.cutoff.set_data(jnp.array([3.0, 5.7]) * A)
        )
        params = (lj, ew)
        layout = CellListCacheParameters.estimate(
            state.particles,
            state.systems,
            _LJ_EWALD_PAIR.cutoffs(params),
            chunk_size=4,
            occupancy_headroom=4,
            key_layout=key_layout,
            key_chunk_size=key_chunk_size,
        )
        layout = dataclasses.replace(layout, key_block_size=key_block_size)
        return state, params, FusedNeighborEnergy(_LJ_EWALD_PAIR, layout)

    @staticmethod
    def _reference(
        state: _MiniState, params: _PairParameters, images: int
    ) -> units.Energy:
        def evaluate[Params: _Parameters](
            points: _MiniState,
            parameters: Params,
            energy: EnergyFunction[
                _MiniState,
                GraphPotentialInput[
                    Params, _Points, HasCell[AnyPeriodicity], Literal[2]
                ],
            ],
        ) -> units.Energy:
            n = points.particles.size
            neighborlist = DenseNearestNeighborList(
                avg_candidates=FixedCapacity(n),
                avg_edges=FixedCapacity(n * images),
                avg_image_candidates=FixedCapacity(n * images),
                cutoffs=parameters.cutoff,
            )
            edges = neighborlist(points.particles, points.systems)
            graph = HyperGraph(points.particles, points.systems, edges)
            return energy(GraphPotentialInput(parameters, graph)).data.data

        return evaluate(state, params[0], lennard_jones_energy) + evaluate(
            _per_particle_exclusion(state), params[1], ewald_short_range_energy
        )

    @staticmethod
    @partial(jax.jit, static_argnums=2)
    @as_result_function
    def _compiled_reference(
        state: _MiniState, params: _PairParameters, images: int
    ) -> units.Energy:
        """Compiled once for all tests sharing state shapes and image count."""
        return TestPeriodicImages._reference(state, params, images)

    @pytest.mark.parametrize("periodic", [(True, True, True), (False, True, True)])
    def test_full_mixed_image_counts_and_exclusions(
        self,
        periodic: AnyPeriodicity,
    ):
        state, params, engine = self._setup(periodic)
        assert engine.layout.max_images_per_pair > 1

        actual = jax.jit(
            as_result_function(lambda cloud: engine(FusedFullInput(params, cloud)))
        )(PointCloud(state.particles, state.systems))
        actual.raise_assertion()
        expected = self._compiled_reference(
            state, params, engine.layout.max_images_per_pair
        )
        expected.raise_assertion()
        testing.assert_allclose(
            actual.value.data.data, expected.value, EV, rtol=1e-10, atol=1e-10
        )

    @pytest.mark.parametrize("kind", ["lj", "ewald"])
    def test_single_particle_retains_nonzero_self_images(
        self, kind: Literal["lj", "ewald"]
    ):
        state = _make_state(jax.random.key(92), (1,), (4.0,), molecule_size=1)

        def evaluate[Params: _Parameters, Feat](
            parameters: Params, pair: PairTerm[Params, _Points, Feat]
        ) -> units.Energy:
            layout = CellListCacheParameters.estimate(
                state.particles, state.systems, parameters.cutoff
            )
            engine = FusedNeighborEnergy(pair, layout)
            result = jax.jit(
                as_result_function(
                    lambda cloud: engine(FusedFullInput(parameters, cloud))
                )
            )(PointCloud(state.particles, state.systems))
            result.raise_assertion()
            return result.value.data.data

        if kind == "lj":
            lj = _lj_params(1, 4.4)
            c6 = (lj.sigma[0, 0] / (4.0 * A)) ** 6
            expected = 3 * 4 * lj.epsilon[0, 0] * (c6**2 - c6)
            actual = evaluate(lj, _LJ_PAIR)
        else:
            ew = _ewald_params(1, 4.4)
            charge = state.particles.data.charges[0]
            k_e = units.constants.k_e
            expected = 3 * k_e * charge**2 * (1 - jax.lax.erf(1.2)) / (4.0 * A)
            actual = evaluate(ew, _EWALD_PAIR)
        # Six nearest self-images, halved for directed pairs; the zero shift is absent.
        testing.assert_allclose(actual, expected[None], EV, rtol=1e-10, atol=1e-12)

    @pytest.mark.parametrize(
        "key_layout,key_chunk_size,key_block_size",
        [
            ("cells", None, 8),
            ("cells", 2, 8),
            ("slots", 4, 8),
            ("slots", 4, 2),
        ],
    )
    def test_persistent_updates_with_periodic_images(
        self,
        key_layout: _KeyLayout,
        key_chunk_size: int | None,
        key_block_size: int,
    ):
        state, params, engine = self._setup(
            key_layout=key_layout,
            key_chunk_size=key_chunk_size,
            key_block_size=key_block_size,
        )
        engine = dataclasses.replace(
            engine,
            cell_table_lens=lens(lambda s: s.cell_table),
            max_queries_per_system=3,
        )
        images = engine.layout.max_images_per_pair

        def expected_energies(current: _MiniState) -> units.Energy:
            # A plain _MiniState: the cached state's cell table would change the
            # reference's input signature and recompile it.
            result = self._compiled_reference(
                _MiniState(current.particles, current.systems, current.cache),
                params,
                images,
            )
            result.raise_assertion()
            return result.value

        state = _with_cache(
            state,
            expected_energies(state),
            engine.build_cell_list_cache(
                params, PointCloud(state.particles, state.systems)
            ),
        )

        potential = _potential(
            engine,
            params,
            _probe,
            patch_idx_view=_patch_indices,
            cache_lens=lens(lambda s: s.cache),
        )
        evaluate = _step(potential)
        accept_all = state.systems.set_data(jnp.ones(2, bool))
        for step, accepted in enumerate(
            ([True, False], [True, True], [False, True], [True, True])
        ):
            if step == 0:
                rows = jnp.array([3, 4, 5, 9, 10, 11])
                move = _move(
                    state,
                    rows,
                    state.particles.data.positions[rows]
                    + jnp.array([4.2, 0.3, -0.2]) * A,
                )
            elif step == 1:
                move = _move(
                    state,
                    jnp.array([6, 12]),
                    jnp.array([[1.1, 2.2, 3.3], [8.2, 1.2, 4.2]]) * A,
                )
            elif step == 2:
                rows = jnp.array([6, 12])
                move = _move(
                    state, rows, state.particles.data.positions[rows], active=False
                )
                move = dataclasses.replace(
                    move,
                    data=dataclasses.replace(
                        move.data, system=Index(state.systems.keys, jnp.full(2, 2, int))
                    ),
                )
            else:
                rows = jnp.array([3, 10])
                move = _move(
                    state, rows, state.particles.data.positions[rows] + 0.2 * A
                )
            result = evaluate(state, move, state.systems.set_data(jnp.array(accepted)))
            result.raise_assertion()
            energies, committed = result.value
            testing.assert_allclose(
                energies,
                expected_energies(move(state, accept_all)),
                EV,
                rtol=1e-9,
                atol=1e-9,
            )
            state = committed
            testing.assert_allclose(
                state.cache.total.total_energies.data,
                expected_energies(state),
                EV,
                rtol=1e-9,
                atol=1e-9,
            )

    def test_position_and_cell_derivatives_with_images(self):
        state, params, engine = self._setup()

        def energy(positions: units.Length, vectors: units.Length, fused: bool):
            moved = _with_points(state, positions=positions)
            moved = dataclasses.replace(
                moved,
                systems=state.systems.set_data(
                    _System(
                        Cell(
                            TriclinicFrame.from_matrix(vectors),
                            periodic=(True, True, True),
                        )
                    )
                ),
            )
            if fused:
                values = engine(
                    FusedFullInput(params, PointCloud(moved.particles, moved.systems))
                ).data.data
            else:
                values = self._reference(
                    moved, params, engine.layout.max_images_per_pair
                )
            return values.sum()

        actual = jax.jit(
            as_result_function(units.grad(lambda x, h: energy(x, h, True), (0, 1)))
        )(state.particles.data.positions, state.systems.data.cell.vectors)
        expected = jax.jit(
            as_result_function(units.grad(lambda x, h: energy(x, h, False), (0, 1)))
        )(state.particles.data.positions, state.systems.data.cell.vectors)
        actual.raise_assertion()
        expected.raise_assertion()
        for a, b in zip(actual.value, expected.value):
            assert jnp.isfinite(a.value).all()
            testing.assert_allclose(a, b, FORCE, rtol=1e-9, atol=1e-9)

    def test_image_capacity_is_checked(self):
        state, params, engine = self._setup()
        engine = dataclasses.replace(
            engine,
            layout=dataclasses.replace(engine.layout, max_images_per_pair=1),
        )
        result = jax.jit(as_result_function(engine.build_cell_list_cache))(
            params, PointCloud(state.particles, state.systems)
        )
        with pytest.raises(AssertionError, match="max_images_per_pair exceeded"):
            result.raise_assertion()


def _molecule_rows(state: _MiniState, system: int, size: int = 3) -> jax.Array:
    p = state.particles.data
    active = p.inclusion.valid_mask
    selected = p.system.isin(Index(p.system.keys, jnp.array([system])))
    return jnp.nonzero(active & selected)[0][-size:]


def _move(
    state: _MiniState, rows: jax.Array, positions: units.Length, active: bool = True
) -> _Move:
    p = state.particles.data
    return _Move(
        indices=Index(state.particles.keys, rows),
        data=_Points(
            positions=positions,
            labels=p.labels[rows],
            charges=p.charges[rows],
            system=p.system[rows],
            inclusion=p.system[rows].to_cls(InclusionId).apply_mask(jnp.array(active)),
            exclusion=p.exclusion[rows],
        ),
    )


@overload
def _with_cache[Feat](
    state: _MiniState, energies: units.Energy, table: CellListCache[Feat]
) -> _CachedState[Feat]: ...
@overload
def _with_cache(state: _MiniState, energies: units.Energy) -> _MiniState: ...
def _with_cache[Feat](
    state: _MiniState, energies: units.Energy, table: CellListCache[Feat] | None = None
) -> _MiniState:
    cache = KahanSummand.init(
        PotentialOut(Table.arange(energies, label=SystemId), EMPTY, EMPTY)
    )
    if table is None:
        return dataclasses.replace(state, cache=cache)
    return _CachedState(state.particles, state.systems, cache, table)


class TestDeltaEvaluation:
    """Fused delta vs graph full recomputation: the cache is seeded with the graph
    energy of the current state and the fused (cache + delta) total must equal the
    graph energy of the proposed state. One molecule per system moves."""

    def _check[Params: _Parameters, Feat](
        self,
        state: _MiniState,
        move: _Move,
        params: Params,
        energy_fn: EnergyFunction[
            _MiniState,
            GraphPotentialInput[Params, _Points, HasCell[AnyPeriodicity], Literal[2]],
        ],
        engine: FusedNeighborEnergy[_MiniState, Params, _Points, Feat],
    ) -> None:
        before = _graph_full(state, params, energy_fn)
        after = _graph_full(
            move(state, Table.arange(jnp.array([True, True]), label=SystemId)),
            params,
            energy_fn,
        )
        state = _with_cache(state, before)
        pot = _potential(
            engine,
            params,
            _probe,
            patch_idx_view=_patch_indices,
            cache_lens=lens(lambda s: s.cache),
        )
        testing.assert_allclose(
            pot(state, move).data.total_energies.data, after, EV, rtol=1e-9, atol=1e-12
        )

    def test_lj_translation_both_systems(self):
        state = _make_state(jax.random.PRNGKey(4), (18, 12), (12.0, 10.0), n_inactive=3)
        rows = jnp.concatenate([_molecule_rows(state, 0), _molecule_rows(state, 1)])
        move = _move(
            state,
            rows,
            state.particles.data.positions[rows] + jnp.array([1.1, -0.6, 0.4]) * A,
        )
        self._check(state, move, _lj_params(2, 3.0), lennard_jones_energy, _LJ)

    def test_ewald_sr_nonrigid_perturbation(self):
        # Non-rigid move: the intra-query pair term must reproduce the changed
        # intramolecular contributions (per-particle exclusion groups).
        state = _per_particle_exclusion(
            _make_state(jax.random.PRNGKey(5), (18, 12), (12.0, 10.0), n_inactive=3)
        )
        rows = jnp.concatenate([_molecule_rows(state, 0), _molecule_rows(state, 1)])
        new = state.particles.data.positions[rows] + jnp.array([0.9, 0.3, -0.5]) * A
        new = (
            new + 0.2 * jax.random.normal(jax.random.PRNGKey(6), (rows.shape[0], 3)) * A
        )
        self._check(
            state,
            _move(state, rows, new),
            _ewald_params(2, 3.5),
            ewald_short_range_energy,
            _EWALD,
        )

    def test_lj_insertion_and_deletion(self):
        state = _make_state(jax.random.PRNGKey(7), (18, 12), (12.0, 10.0), n_inactive=3)
        params = _lj_params(2, 3.0)
        p = state.particles.data
        inactive = jnp.nonzero(~p.inclusion.valid_mask)[0][:2]
        insert = _move(
            state, inactive, jnp.array([[3.1, 4.2, 5.3], [3.6, 4.2, 5.3]]) * A
        )
        self._check(state, insert, params, lennard_jones_energy, _LJ)
        rows = _molecule_rows(state, 1)
        delete = _move(state, rows, p.positions[rows], active=False)
        self._check(state, delete, params, lennard_jones_energy, _LJ)

    def test_ewald_sr_insertion(self):
        state = _per_particle_exclusion(
            _make_state(jax.random.PRNGKey(8), (18, 12), (12.0, 10.0), n_inactive=3)
        )
        p = state.particles.data
        inactive = jnp.nonzero(~p.inclusion.valid_mask)[0][:3]
        charges = p.charges.at[inactive].set(jnp.array([0.4, -0.25, -0.15]) * CHARGE)
        state = _with_points(state, charges=charges)
        new = jnp.array([[3.1, 4.2, 5.3], [4.0, 4.2, 5.3], [3.5, 4.9, 5.3]]) * A
        self._check(
            state,
            _move(state, inactive, new),
            _ewald_params(2, 3.5),
            ewald_short_range_energy,
            _EWALD,
        )


class TestPersistentCellListCache:
    """Multi-move chain through a persistent table with mixed accept/reject: after
    applying each composed patch (cache + table) and the move, the committed cache
    must equal a graph full recomputation of the committed particles."""

    @pytest.mark.parametrize("key_layout", ["cells", "slots"])
    def test_open_boundary_move_chain(self, key_layout: _KeyLayout):
        # One two-particle system for each open face, with no molecular exclusions.
        state = _make_state(jax.random.key(41), (2,) * 6, (10.0,) * 6, molecule_size=1)
        positions = np.full((6, 2, 3), 5.0)
        for system in range(6):
            positions[system, :, system // 2] = (
                [0.2, 1.2] if system % 2 == 0 else [9.8, 8.8]
            )
        state = _with_points(state, positions=jnp.array(positions.reshape(-1, 3)) * A)
        state = dataclasses.replace(
            state,
            systems=state.systems.set_data(
                _System(Cell(state.systems.data.cell.frame, (False, False, False)))
            ),
        )
        params = _lj_params(6, 3.0)
        params = dataclasses.replace(params, sigma=params.sigma * 0.2)
        dense = DenseNearestNeighborList(
            FixedCapacity(12), FixedCapacity(12), FixedCapacity(12), params.cutoff
        )

        def full(current: _MiniState) -> units.Energy:
            graph = HyperGraph(
                current.particles,
                current.systems,
                dense(current.particles, current.systems),
            )
            return lennard_jones_energy(GraphPotentialInput(params, graph)).data.data

        engine = FusedNeighborEnergy(
            _LJ_PAIR,
            dataclasses.replace(
                _PARAMS,
                key_layout=key_layout,
                key_block_size=2,
                key_chunk_size=2,
            ),
            lens(lambda s: s.cell_table),
        )
        table = engine.build_cell_list_cache(
            params, PointCloud(state.particles, state.systems)
        )
        state = _with_cache(state, full(state), table)
        potential = _potential(
            engine,
            params,
            _probe,
            patch_idx_view=_patch_indices,
            cache_lens=lens(lambda s: s.cache),
        )
        evaluate = _step(potential)
        rows = jnp.arange(0, 12, 2)
        direction = (
            jnp.repeat(jnp.eye(3), 2, axis=0) * jnp.tile(jnp.array([-1, 1]), 3)[:, None]
        )
        accept = state.systems.set_data(jnp.ones(6, bool))
        for distance in (0.3, 0.2, -0.8):
            move = _move(
                state,
                rows,
                state.particles.data.positions[rows] + distance * direction * A,
            )
            result = evaluate(state, move, accept)
            result.raise_assertion()
            _, state = result.value
            testing.assert_allclose(
                state.cache.total.total_energies.data,
                full(state),
                EV,
                rtol=1e-10,
                atol=1e-12,
            )

    @pytest.mark.parametrize("valid_target", [False, True])
    def test_padded_proposal_targets_ignore_active_payload(self, valid_target):
        state = _make_state(jax.random.key(31), (16,), (6.0,))
        params = _lj_params(1, 3.0)
        engine = FusedNeighborEnergy(_LJ_PAIR, _PARAMS, lens(lambda s: s.cell_table))
        table = engine.build_cell_list_cache(
            params, PointCloud(state.particles, state.systems)
        )
        state = _with_cache(
            state, _graph_full(state, params, lennard_jones_energy), table
        )
        potential = _potential(
            engine,
            params,
            _probe,
            patch_idx_view=_patch_indices,
            cache_lens=lens(lambda s: s.cache),
        )
        n = state.particles.size
        targets = Index(
            state.particles.keys, jnp.array([0 if valid_target else n, n, n])
        )
        data = state.particles[Index(state.particles.keys, jnp.zeros(3, dtype=int))]
        move = _Move(
            targets, dataclasses.replace(data, positions=data.positions + 0.2 * A)
        )
        accept = state.systems.set_data(jnp.array([True]))
        result = potential(state, move)
        expected = _graph_full(move(state, accept), params, lennard_jones_energy)
        testing.assert_allclose(
            result.data.total_energies.data, expected, EV, rtol=1e-10
        )
        updated = result.patch(state, accept)
        for before, after in zip(
            jax.tree.leaves(table.rows),
            jax.tree.leaves(updated.cell_table.rows),
            strict=True,
        ):
            npt.assert_array_equal(before[-1], after[-1])
        if not valid_target:
            for before, after in zip(
                jax.tree.leaves(table), jax.tree.leaves(updated.cell_table), strict=True
            ):
                npt.assert_array_equal(before, after)

    @pytest.mark.parametrize(
        "key_layout,key_chunk_size,key_block_size",
        [("cells", None, 8), ("slots", 8, 4)],
    )
    def test_move_chain_matches_graph(
        self,
        key_layout: _KeyLayout,
        key_chunk_size: int | None,
        key_block_size: int,
    ):
        state = _make_state(
            jax.random.PRNGKey(11), (18, 12), (12.0, 10.0), n_inactive=3
        )
        params = _lj_params(2, 3.0)
        engine = FusedNeighborEnergy(
            _LJ_PAIR,
            dataclasses.replace(
                _PARAMS,
                key_layout=key_layout,
                key_chunk_size=key_chunk_size,
                key_block_size=key_block_size,
            ),
            lens(lambda s: s.cell_table),
        )
        engine = dataclasses.replace(engine, max_queries_per_system=3)
        table = engine.build_cell_list_cache(
            params, PointCloud(state.particles, state.systems)
        )
        state = _with_cache(
            state, _graph_full(state, params, lennard_jones_energy), table
        )
        pot = _potential(
            engine,
            params,
            _probe,
            patch_idx_view=_patch_indices,
            cache_lens=lens(lambda s: s.cache),
        )
        inactive = jnp.nonzero(~state.particles.data.inclusion.valid_mask)[0]

        def translation(state: _MiniState, key: jax.Array) -> _Move:
            rows = jnp.concatenate([_molecule_rows(state, 0), _molecule_rows(state, 1)])
            shift = (jax.random.uniform(key, (1, 3)) * 2.0 - 1.0) * A
            return _move(state, rows, state.particles.data.positions[rows] + shift)

        def insertion(state: _MiniState, key: jax.Array) -> _Move:
            base = jax.random.uniform(key, (1, 3)) * 8.0 + 1.0
            offsets = jnp.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [0.0, 0.55, 0.0]])
            return _move(state, inactive[:3], (base + offsets) * A)

        def deletion(state: _MiniState, key: jax.Array) -> _Move:
            del key
            rows = _molecule_rows(state, 1)
            return _move(
                state, rows, state.particles.data.positions[rows], active=False
            )

        moves = [translation, insertion, translation, deletion, translation, insertion]
        accepts = [
            [True, True],
            [True, False],
            [False, True],
            [True, True],
            [False, False],
            [True, True],
        ]
        evaluate = _step(pot)
        for step, (make_move, accepted, key) in enumerate(
            zip(moves, accepts, jax.random.split(jax.random.PRNGKey(12), len(moves)))
        ):
            move = make_move(state, key)
            accept = Table.arange(jnp.array(accepted), label=SystemId)
            result = evaluate(state, move, accept)
            result.raise_assertion()
            _, state = result.value
            committed = _graph_full(state, params, lennard_jones_energy)
            npt.assert_allclose(
                state.cache.total.total_energies.data.to(EV),
                committed.to(EV),
                rtol=1e-9,
                atol=1e-12,
                err_msg=f"step {step}",
            )
            table = state.cell_table
            # Updated block bounds stay exact for the stored rows.
            n = table.sentinel_slot
            frac = np.asarray(table.rows.frac[:n]).reshape(-1, key_block_size, 3)
            active = np.asarray(table.rows.cell[:n] != table.sentinel_cell)
            active = active.reshape(-1, key_block_size, 1)
            npt.assert_array_equal(
                table.block_bounds.lower, np.where(active, frac, np.inf).min(1).T
            )
            npt.assert_array_equal(
                table.block_bounds.upper, np.where(active, frac, -np.inf).max(1).T
            )
            system = np.asarray(table.rows.system[:n]).astype(int)
            system = system.reshape(-1, key_block_size)
            active = active[..., 0]
            occupied = active.any(1)
            bounds = table.block_bounds.systems
            npt.assert_array_equal(
                np.asarray(bounds[:, occupied]).astype(int),
                [
                    np.where(active, system, system.max()).min(1)[occupied],
                    np.where(active, system, 0).max(1)[occupied],
                ],
            )
            # Empty blocks hold no system.
            assert not bounds[0, ~occupied].valid_mask.any()


class TestAdditivePairEnergy:
    @pytest.mark.parametrize("summed", [False, True])
    def test_addition_rejects_invalid_operand(self, summed: bool):
        pair = PairEnergySum.from_term(_LJ_PAIR) if summed else _LJ_PAIR
        with pytest.raises(TypeError, match="Cannot add str.*expected HasPairTerms"):
            add(pair, "invalid")

    def test_sum_rejects_invalid_term(self):
        pair = PairEnergySum.from_term(_LJ_PAIR)
        with pytest.raises(TypeError, match="term 1 must implement PairTerm; got str"):
            dataclasses.replace(pair, terms=(_LJ_PAIR, "invalid"))

    def test_sum_accepts_structural_pair_term(self):
        term = _LJ_PAIR + _LJ_PAIR
        nested = PairEnergySum.from_term(term) + _LJ_PAIR
        assert nested.terms == (term, _LJ_PAIR)

    def test_sum_with_shared_group_masks(self):
        state = _make_state(jax.random.key(84), (16, 12), (12.0, 10.0), n_inactive=2)
        params = _lj_params(2, 3.0)
        engine: FusedNeighborEnergy[
            _MiniState, LennardJonesParameters, _Points, tuple[Index[Label], ...]
        ] = FusedNeighborEnergy(_LJ_PAIR + _LJ_PAIR, _PARAMS)
        actual = _potential(engine, params)(state).data.total_energies.data
        expected = 2 * _graph_full(state, params, lennard_jones_energy)
        testing.assert_allclose(actual, expected, EV, rtol=1e-10, atol=1e-10)

    @staticmethod
    def _engine[State: _MiniState](
        table_lens: Lens[State, CellListCache[tuple[Index[Label] | units.Charge, ...]]]
        | None = None,
    ) -> FusedNeighborEnergy[
        State, _PairParameters, _Points, tuple[Index[Label] | units.Charge, ...]
    ]:
        return FusedNeighborEnergy(_LJ_EWALD_PAIR, _PARAMS, table_lens)

    @staticmethod
    def _reference(state: _MiniState, params: _PairParameters) -> units.Energy:
        return _graph_full(state, params[0], lennard_jones_energy) + _graph_full(
            _per_particle_exclusion(state), params[1], ewald_short_range_energy
        )

    def test_bounded_local_queries_with_uneven_system_counts(self):
        state = _make_state(jax.random.key(32), (8, 8, 8, 8), (12.0,) * 4, n_inactive=2)
        params = (_lj_params(4, 3.0), _ewald_params(4, 3.5))
        engine = dataclasses.replace(self._engine(), max_queries_per_system=2)
        state = _with_cache(state, self._reference(state, params))
        pot = _potential(
            engine,
            params,
            _probe,
            patch_idx_view=_patch_indices,
            cache_lens=lens(lambda s: s.cache),
        )
        # Unsorted queries, unequal active counts per system, and inactive rows
        # from several systems. Two distinct groups interact within systems 0/3.
        ids = jnp.array([30, 0, 11, 20, 1, 31, 8, 18, 28, 38])
        positions = jnp.array(
            [
                [3.0, 3.0, 3.0],
                [3.0, 3.0, 3.0],
                [4.0, 3.0, 3.0],
                [3.0, 4.0, 3.0],
                [5.0, 3.0, 3.0],
                [5.0, 3.0, 3.0],
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
            ]
        )
        positions = positions * A
        move = _Move(
            Index(state.particles.keys, ids),
            dataclasses.replace(
                state.particles[Index(state.particles.keys, ids)],
                positions=positions,
            ),
        )
        proposed = move(state, state.systems.set_data(jnp.ones(4, bool)))
        result = as_result_function(lambda: pot(state, move))()
        result.raise_assertion()
        testing.assert_allclose(
            result.value.data.total_energies.data,
            self._reference(proposed, params),
            EV,
            rtol=1e-9,
            atol=1e-9,
        )
        too_small = dataclasses.replace(engine, max_queries_per_system=1)
        cloud = PointCloud(state.particles, state.systems)
        inp = FusedLocalInput(
            params,
            cloud,
            (state.particles.subset(move.indices),),
            move.indices,
            engine.build_cell_list_cache(params, cloud),
        )
        with pytest.raises(AssertionError, match="max_queries_per_system"):
            as_result_function(lambda: too_small(inp))().raise_assertion()

    def test_local_sum_aligns_feature_vocabularies(self):
        state = _make_state(jax.random.key(44), (8,), (12.0,))
        state = _with_points(
            state,
            labels=Index((_LABELS[0],), jnp.zeros(state.particles.size, int)),
        )
        params = (_lj_params(1, 3.0), _ewald_params(1, 3.5))
        engine = self._engine()
        state = _with_cache(state, self._reference(state, params))
        potential = _potential(
            engine,
            params,
            _probe,
            patch_idx_view=_patch_indices,
            cache_lens=lens(lambda s: s.cache),
        )
        move = _move(
            state, jnp.array([0]), state.particles.data.positions[:1] + 0.2 * A
        )
        move = dataclasses.replace(
            move,
            data=dataclasses.replace(
                move.data, labels=Index((_LABELS[1],), jnp.zeros(1, int))
            ),
        )
        proposed = move(state, state.systems.set_data(jnp.ones(1, bool)))
        testing.assert_allclose(
            potential(state, move).data.total_energies.data,
            self._reference(proposed, params),
            EV,
            rtol=1e-9,
            atol=1e-10,
        )

    def test_sum_with_distinct_cutoffs_and_exclusions(self):
        state = _make_state(jax.random.key(21), (16, 12), (12.0, 10.0), n_inactive=2)
        # LJ has one broadcast cutoff; Ewald has two distinct system cutoffs.
        lj = _lj_params(1, 2.8)
        ew = dataclasses.replace(
            _ewald_params(2, 3.5),
            cutoff=Table.arange(jnp.array([3.5, 4.0]) * A, label=SystemId),
        )
        engine = self._engine()
        testing.assert_allclose(
            engine.pair.cutoffs((lj, ew)).data, jnp.array([3.5, 4.0]), A
        )
        result = _potential(engine, (lj, ew))(state)
        testing.assert_allclose(
            result.data.total_energies.data,
            self._reference(state, (lj, ew)),
            EV,
            rtol=1e-10,
        )
        # Composition remains flat when appending additional terms.
        assert isinstance(engine.pair, PairEnergySum)
        triple = engine.pair + PairEnergySum.from_term(engine.pair.terms[0])
        assert len(triple.terms) == 3
        doubled_lj = dataclasses.replace(engine, pair=triple)
        testing.assert_allclose(
            _potential(doubled_lj, (lj, ew))(state).data.total_energies.data,
            self._reference(state, (lj, ew))
            + _graph_full(state, lj, lennard_jones_energy),
            EV,
            rtol=1e-10,
        )

    @pytest.mark.parametrize(
        "key_layout,key_chunk_size", [("cells", None), ("cells", 4), ("slots", 8)]
    )
    def test_position_and_cell_derivatives(
        self, key_layout: _KeyLayout, key_chunk_size: int | None
    ):
        state = _make_state(jax.random.key(22), (16, 12), (12.0, 10.0), n_inactive=2)
        params = (_lj_params(2, 3.0), _ewald_params(2, 3.5))
        # Keep random close contacts from magnifying cancellation in cell derivatives.
        params = (
            dataclasses.replace(params[0], sigma=params[0].sigma * 0.25),
            params[1],
        )
        engine = dataclasses.replace(
            self._engine(),
            layout=dataclasses.replace(
                _PARAMS, key_layout=key_layout, key_chunk_size=key_chunk_size
            ),
        )
        edges_lj = _neighborlist(params[0])(state.particles, state.systems)
        atomic = _per_particle_exclusion(state)
        edges_ew = _neighborlist(params[1])(atomic.particles, state.systems)

        def energy(positions: units.Length, vectors: units.Length, fused: bool):
            moved = _with_points(state, positions=positions)
            systems: Table[SystemId, HasCell[AnyPeriodicity]] = Table(
                state.systems.keys,
                _System(
                    Cell(
                        TriclinicFrame.from_matrix(vectors), periodic=(True, True, True)
                    )
                ),
            )
            if fused:
                return engine(
                    FusedFullInput(params, PointCloud(moved.particles, systems))
                ).data.data.sum()
            lj = lennard_jones_energy(
                GraphPotentialInput(
                    params[0], HyperGraph(moved.particles, systems, edges_lj)
                )
            ).data.data.sum()
            ew = ewald_short_range_energy(
                GraphPotentialInput(
                    params[1],
                    HyperGraph(
                        _per_particle_exclusion(moved).particles, systems, edges_ew
                    ),
                )
            ).data.data.sum()
            return lj + ew

        x = state.particles.data.positions
        vectors = state.systems.data.cell.vectors
        grads = [
            jax.jit(
                as_result_function(
                    units.grad(lambda x, h, fused=fused: energy(x, h, fused), (0, 1))
                )
            )(x, vectors)
            for fused in (True, False)
        ]
        for result in grads:
            result.raise_assertion()
        for fused, reference in zip(grads[0].value, grads[1].value, strict=True):
            assert jnp.isfinite(fused.value).all()
            testing.assert_allclose(fused, reference, FORCE, rtol=1e-9, atol=1e-9)

    def test_persistent_sum_multiple_groups_and_mixed_acceptance(self):
        state = _make_state(jax.random.key(23), (16, 12), (12.0, 10.0), n_inactive=2)
        params = (_lj_params(2, 3.0), _ewald_params(2, 3.5))
        engine = self._engine(lens(lambda s: s.cell_table))
        state = _with_cache(
            state,
            self._reference(state, params),
            engine.build_cell_list_cache(
                params, PointCloud(state.particles, state.systems)
            ),
        )
        potential = _potential(
            engine,
            params,
            _probe,
            patch_idx_view=_patch_indices,
            cache_lens=lens(lambda s: s.cache),
        )
        # Multiple exclusion groups change together, including one inactive row.
        rows = jnp.array([0, 1, 16, 18, 19, 30])
        evaluate = _step(potential)
        for step, accepted in enumerate(([True, False], [False, True], [True, True])):
            positions = (
                jnp.array(
                    [
                        [2.0, 3.0, 4.0],
                        [4.0, 3.0, 4.0],
                        [3.0, 5.0, 4.0],
                        [2.0, 4.0, 5.0],
                        [4.0, 4.0, 5.0],
                        [3.0, 6.0, 5.0],
                    ]
                )
                + step * 0.2
            ) * A
            move = _move(state, rows, positions)
            result = evaluate(state, move, state.systems.set_data(jnp.array(accepted)))
            result.raise_assertion()
            energies, committed = result.value
            proposed = move(state, state.systems.set_data(jnp.ones(2, bool)))
            testing.assert_allclose(
                energies, self._reference(proposed, params), EV, rtol=1e-9, atol=1e-9
            )
            state = committed
            testing.assert_allclose(
                state.cache.total.total_energies.data,
                self._reference(state, params),
                EV,
                rtol=1e-9,
                atol=1e-9,
            )

    def test_full_recomputation_with_patch_without_probe(self):
        state = _make_state(jax.random.key(24), (16, 12), (12.0, 10.0))
        params = (_lj_params(2, 3.0), _ewald_params(2, 3.5))
        move = _move(
            state,
            jnp.array([0, 16]),
            jnp.array([[2.0, 3.0, 4.0], [4.0, 5.0, 6.0]]) * A,
        )
        proposed = move(state, state.systems.set_data(jnp.ones(2, bool)))
        testing.assert_allclose(
            _potential(self._engine(), params)(state, move).data.total_energies.data,
            self._reference(proposed, params),
            EV,
            rtol=1e-10,
        )

    def test_shared_inclusion_does_not_connect_different_systems(self):
        from kups.core.typing import InclusionId

        state = _make_state(jax.random.key(25), (5, 5), (12.0, 10.0))
        state = _with_points(
            state, inclusion=Index((InclusionId(0),), jnp.zeros(10, int))
        )
        params = (_lj_params(2, 3.0), _ewald_params(2, 3.5))
        engine = self._engine()
        full = _potential(engine, params)
        state = _with_cache(state, full(state).data.total_energies.data)
        pot = _potential(
            engine,
            params,
            _probe,
            patch_idx_view=_patch_indices,
            cache_lens=lens(lambda s: s.cache),
        )
        rows = jnp.array([0, 5])
        # Nearby coordinates in independent systems must not add an intra-query edge.
        move = _move(state, rows, jnp.array([[3.0, 3.0, 3.0], [3.1, 3.0, 3.0]]) * A)
        move = dataclasses.replace(
            move,
            data=dataclasses.replace(
                move.data, inclusion=Index((InclusionId(0),), jnp.zeros(2, int))
            ),
        )
        proposed = move(state, state.systems.set_data(jnp.ones(2, bool)))
        testing.assert_allclose(
            pot(state, move).data.total_energies.data,
            full(proposed).data.total_energies.data,
            EV,
            rtol=1e-9,
            atol=1e-9,
        )

    def test_empty_cloud(self):
        state = _make_state(jax.random.key(26), (4, 4), (12.0, 10.0))
        empty = state.particles.subset(Index(state.particles.keys, jnp.array([], int)))
        state = dataclasses.replace(state, particles=empty)
        params = (_lj_params(2, 3.0), _ewald_params(2, 3.5))
        npt.assert_array_equal(
            _potential(self._engine(), params)(state).data.total_energies.data.to(EV),
            jnp.zeros(2),
        )

    def test_generic_selector_can_be_consumed_in_chunks(self):
        from kups.core.neighborlist.all_dense import AllDenseSelector
        from kups.core.neighborlist.pipeline import prepare_context

        state = _make_state(jax.random.key(27), (8, 4), (12.0, 10.0), n_inactive=2)
        params = (_lj_params(2, 3.0), _ewald_params(2, 3.5))
        pair = self._engine().pair
        ctx = prepare_context(state.particles, None, state.systems, None)
        features = pair.features(state.particles.data)
        selector = AllDenseSelector(
            pair.cutoffs(params), FixedCapacity(state.particles.size * 4)
        )

        def consume(indices: jax.Array):
            local = dataclasses.replace(ctx, queried_keys=Index(ctx.keys.keys, indices))
            batch = selector(local)
            pairs = PairBatch.from_candidates(batch, local)
            pairs = pairs._replace(
                valid=pairs.valid
                & jnp.not_equal(*Index.match(batch.key_idx, batch.query_idx))
            )
            table = ctx.keys.set_data(features)
            left, right = table[batch.query_idx], table[batch.key_idx]
            energies = pair.evaluate(params, left, right, pairs)
            return pairs.system.sum_over(energies).data

        result = (
            jax.jit(lambda: sum_chunks(consume, jnp.arange(state.particles.size), 4))()
            / 2
        )
        testing.assert_allclose(result, self._reference(state, params), EV, rtol=1e-10)

    def test_fused_gradient_matches_application_geometry_lens(self):
        from kups.application.potential.classical.lennard_jones import (
            make_lennard_jones_from_state,
        )
        from kups.application.potential.filter import POSITIONS_AND_CELL
        from kups.core.lens import identity_lens

        state = _make_state(jax.random.key(28), (8, 4), (12.0, 10.0), n_inactive=2)
        params = _lj_params(2, 3.0)
        params = dataclasses.replace(params, sigma=params.sigma * 0.25)
        fused = make_fused_potential(
            _LJ,
            lambda s: s.particles,
            lambda s: s.systems,
            lambda s: params,
            None,
            FUSED_GEOMETRY.nest(POSITIONS_AND_CELL),
            EMPTY_LENS,
            EMPTY_LENS,
        )(state).data
        graph = make_lennard_jones_from_state(
            identity_lens(_MiniState),
            neighborlist_factory=lambda state, cutoffs: _neighborlist(params),
            parameters=params,
            gradient=POSITIONS_AND_CELL,
        )(state).data
        for a, b in zip(jax.tree.leaves(fused), jax.tree.leaves(graph)):
            npt.assert_allclose(a, b, rtol=1e-9, atol=1e-8)

    def test_query_inclusion_vocabulary_is_independent(self):
        state = _make_state(jax.random.key(29), (8,), (12.0,))
        params = _ewald_params(1, 3.5)
        removed = Index(state.particles.keys, jnp.array([0]))
        old = state.particles.subset(removed)
        new = dataclasses.replace(
            old,
            data=dataclasses.replace(
                old.data,
                positions=jnp.array([[3.0, 4.0, 5.0]]) * A,
                inclusion=Index((InclusionId(0), InclusionId(1)), jnp.array([1])),
            ),
        )
        proposal = _with_points(
            state,
            positions=state.particles.data.positions.at[0].set(new.data.positions[0]),
            inclusion=Index(new.data.inclusion.keys, jnp.zeros(8, int).at[0].set(1)),
        )

        @jax.jit
        def evaluate(
            cloud: PointCloud[_Points, HasCell[AnyPeriodicity]],
            proposed: PointCloud[_Points, HasCell[AnyPeriodicity]],
        ) -> list[units.Energy]:
            # The new group is active, even though it is absent from the key
            # vocabulary.
            table = _EWALD.build_cell_list_cache(params, cloud)
            local = FusedLocalInput(params, cloud, (old, new), removed, table)
            return [
                _EWALD(inp).data.data
                for inp in (
                    local,
                    FusedFullInput(params, cloud),
                    FusedFullInput(params, proposed),
                )
            ]

        result, before, after = evaluate(
            PointCloud(state.particles, state.systems),
            PointCloud(proposal.particles, proposal.systems),
        )
        testing.assert_allclose(result + before, after, EV, rtol=1e-10, atol=1e-12)

    def test_buffered_deletion_uses_old_system_for_acceptance(self):
        state = _make_state(jax.random.key(30), (16, 12), (12.0, 10.0), n_inactive=2)
        params = (_lj_params(2, 3.0), _ewald_params(2, 3.5))
        engine = self._engine(lens(lambda s: s.cell_table))
        state = _with_cache(
            state,
            self._reference(state, params),
            engine.build_cell_list_cache(
                params, PointCloud(state.particles, state.systems)
            ),
        )
        potential = _potential(
            engine,
            params,
            _probe,
            patch_idx_view=_patch_indices,
            cache_lens=lens(lambda s: s.cache),
        )
        deleted = jnp.concatenate([_molecule_rows(state, 0), _molecule_rows(state, 1)])
        positions = state.particles.data.positions[deleted]
        deletion = _move(state, deleted, positions, active=False)
        deletion = dataclasses.replace(
            deletion,
            data=dataclasses.replace(
                deletion.data,
                system=Index(
                    state.systems.keys, jnp.full(deleted.size, state.systems.size)
                ),
            ),
        )
        accept = state.systems.set_data(jnp.array([False, True]))
        result = potential(state, deletion)
        state = deletion(result.patch(state, accept), accept)
        testing.assert_allclose(
            state.cache.total.total_energies.data,
            self._reference(state, params),
            EV,
            rtol=1e-9,
            atol=1e-9,
        )
        # A subsequent nearby move must not see the deleted molecule in the table.
        move = _move(state, jnp.array([0, 18]), positions[jnp.array([0, 3])] + 0.6 * A)
        result = potential(state, move)
        proposed = move(state, state.systems.set_data(jnp.ones(2, bool)))
        testing.assert_allclose(
            result.data.total_energies.data,
            self._reference(proposed, params),
            EV,
            rtol=1e-9,
            atol=1e-9,
        )


class TestSumChunks:
    @pytest.mark.parametrize("disable_jit", [False, True])
    def test_shape_discovery_reuses_consumer_trace(self, disable_jit):
        traced = []

        def consume(chunk):
            traced.append(chunk.shape)
            return jnp.sum(chunk**2)

        def evaluate(rows):
            with jax.disable_jit(disable_jit):
                return sum_chunks(consume, rows, 4)

        rows = jnp.arange(12.0)
        result = jax.jit(evaluate)(rows)
        npt.assert_allclose(result, jnp.sum(rows**2))
        assert traced == [(4,)]

    def test_chunk_tracing_does_not_grow_with_number_of_chunks(self):
        def evaluate(rows: jax.Array):
            # MCMC uses this context while constructing and applying patches.
            with jax.disable_jit():
                return sum_chunks(lambda chunk: jnp.sum(chunk**2), rows, 4)

        programs = [
            jax.make_jaxpr(evaluate)(jnp.arange(n, dtype=float)) for n in (8, 800)
        ]
        assert len(programs[0].jaxpr.eqns) == len(programs[1].jaxpr.eqns)
        for program in programs:
            assert any(eqn.primitive.name == "scan" for eqn in program.jaxpr.eqns)
        rows = jnp.arange(12, dtype=float)
        npt.assert_allclose(jax.jit(evaluate)(rows), jnp.sum(rows**2))
        npt.assert_allclose(jax.jit(jax.grad(evaluate))(rows), 2 * rows)

    @pytest.mark.parametrize("disable_jit", [False, True])
    @pytest.mark.parametrize("n_chunks", [1, 3])
    def test_inactive_chunks_skip_consumer(self, disable_jit: bool, n_chunks: int):
        visited: list[float] = []

        def consume(chunk: tuple[jax.Array, jax.Array]):
            values, _ = chunk
            jax.debug.callback(lambda x: visited.append(float(x)), values[0])
            runtime_assert(jnp.all(values >= 0), "negative active row")
            return jnp.sum(values**2).astype(jnp.float32)

        def evaluate(values: jax.Array, active: jax.Array):
            with jax.disable_jit(disable_jit):
                return sum_chunks(
                    consume,
                    (values, active),
                    2,
                    active=lambda chunk: jnp.any(chunk[1]),
                )

        flags = jnp.arange(2 * n_chunks) >= 2 * (n_chunks - 1)
        values = jnp.where(flags, jnp.arange(2 * n_chunks, dtype=jnp.float64), -1.0)
        run = jax.jit(as_result_function(evaluate))
        result = run(values, flags)
        result.raise_assertion()
        jax.effects_barrier()
        assert visited == [float(values[-2])]
        assert result.value.dtype == jnp.float32
        npt.assert_allclose(result.value, jnp.sum(values[-2:] ** 2))
        visited.clear()
        empty = run(values, jnp.zeros_like(flags))
        empty.raise_assertion()
        jax.effects_barrier()
        assert visited == []
        assert empty.value == 0
        npt.assert_allclose(
            jax.jit(jax.grad(lambda v: run(v, flags).value))(values),
            jnp.where(flags, 2 * values, 0),
        )
        with pytest.raises(AssertionError, match="negative active row"):
            run(-jnp.ones_like(values), flags).raise_assertion()

    @pytest.mark.parametrize("disable_jit", [False, True])
    def test_chunked_selector_assertions_survive_checkpointing(self, disable_jit: bool):
        def consume(rows: jax.Array):
            runtime_assert(jnp.all(rows >= 0), "negative chunk entry")
            return jnp.sum(rows**2)

        def evaluate(rows: jax.Array):
            with jax.disable_jit(disable_jit):
                return sum_chunks(consume, rows, 2)

        run = jax.jit(as_result_function(evaluate))
        valid = run(jnp.array([1.0, 2.0, 3.0, 4.0]))
        valid.raise_assertion()
        npt.assert_allclose(valid.value, 30.0)
        # A failure in a later chunk must propagate out through remat and scan.
        with pytest.raises(AssertionError, match="negative chunk entry"):
            run(jnp.array([1.0, 2.0, -3.0, 4.0])).raise_assertion()
        empty = run(jnp.zeros(0))
        empty.raise_assertion()
        npt.assert_allclose(empty.value, 0.0)


class TestBlockCulling:
    # At block size 4, both phases fit 224-slot batches while their union does
    # not, 264 slots miss the union by one, and 4096 always merge.
    @pytest.mark.parametrize(
        "block_size,chunk_size",
        [(4, 16), (16, 4096), (4, 224), (4, 264), (4, 4096)],
    )
    def test_local_deltas_match_unculled_traversal_in_skewed_cell(
        self, block_size: int, chunk_size: int
    ):
        state = _make_state(jax.random.key(31), (300,), (1.0,), n_inactive=3)
        vectors = 14.0 * jnp.array(
            [[1.0, 0.0, 0.0], [0.5, 0.866, 0.0], [0.5, 0.289, 0.816]]
        )
        fractions = state.particles.data.positions.to(A)
        rows = _molecule_rows(state, 0)
        # Keep the molecule compact in real space.
        fractions = fractions.at[rows].set(fractions[rows[0]] + 0.02 * jnp.eye(3))
        state = _with_points(state, positions=fractions @ vectors * A)
        state = dataclasses.replace(
            state,
            systems=state.systems.set_data(
                _System(
                    Cell(TriclinicFrame.from_matrix(vectors[None] * A), (True,) * 3)
                )
            ),
        )
        lj = _lj_params(1, 4.0)
        lj = dataclasses.replace(lj, sigma=lj.sigma * 0.5)
        params = (lj, _ewald_params(1, 4.5))
        layout = CellListCacheParameters.estimate(
            state.particles,
            state.systems,
            _LJ_EWALD_PAIR.cutoffs(params),
            chunk_size=4,
            key_layout="slots",
        )
        assert layout.max_images_per_pair == 1
        cloud = PointCloud(state.particles, state.systems)
        engines = [
            FusedNeighborEnergy(
                _LJ_EWALD_PAIR,
                variant,
                max_queries_per_system=3,
            )
            for variant in (
                dataclasses.replace(layout, key_layout="cells", key_chunk_size=None),
                dataclasses.replace(
                    layout, key_block_size=block_size, key_chunk_size=chunk_size
                ),
            )
        ]
        tables = [engine.build_cell_list_cache(params, cloud) for engine in engines]
        evaluate = [
            jax.jit(lambda inp, engine=engine: engine(inp).data.data)
            for engine in engines
        ]
        old = state.particles.subset(Index(state.particles.keys, rows))

        def pad(
            table: Table[ParticleId, _Points], active: int
        ) -> Table[ParticleId, _Points]:
            mask = jnp.arange(3) < active
            return table.map_data(
                lambda p: dataclasses.replace(p, inclusion=p.inclusion.apply_mask(mask))
            )

        for key in jax.random.split(jax.random.key(32), 8):
            shift = jax.random.uniform(key, (1, 3), minval=-9.0, maxval=9.0) * A
            move = _move(state, rows, state.particles.data.positions[rows] + shift)
            new = Table(old.keys, move.data, _cls=old.cls)
            # Each move also with a padding row in both phases, as an insertion
            # and as a deletion.
            for queries in (
                (old, new),
                (pad(old, 2), pad(new, 2)),
                (pad(old, 0), new),
                (old, pad(new, 0)),
            ):
                energies = [
                    f(FusedLocalInput(params, cloud, queries, move.indices, table))
                    for f, table in zip(evaluate, tables)
                ]
                testing.assert_allclose(
                    energies[1], energies[0], EV, rtol=1e-12, atol=1e-12
                )

    def test_batched_systems_match_unculled_traversal(self):
        # Nine moved rows per system give 18-row phases, and one shared inclusion
        # id leaves only the system mask between the two cells.
        state = _make_state(jax.random.key(33), (120, 60), (16.0, 11.0), n_inactive=2)
        p = state.particles.data
        inclusion = Index(p.inclusion.keys, jnp.where(p.inclusion.valid_mask, 0, 2))
        state = _with_points(state, inclusion=inclusion)
        params = _lj_params(2, 4.0)
        layout = CellListCacheParameters.estimate(
            state.particles,
            state.systems,
            _LJ_PAIR.cutoffs(params),
            chunk_size=4,
            key_layout="slots",
        )
        assert layout.max_images_per_pair == 1
        cloud = PointCloud(state.particles, state.systems)
        engines = [
            FusedNeighborEnergy(
                _LJ_PAIR,
                variant,
                max_queries_per_system=9,
            )
            for variant in (
                dataclasses.replace(layout, key_layout="cells", key_chunk_size=None),
                dataclasses.replace(layout, key_block_size=4, key_chunk_size=16),
            )
        ]
        tables = [engine.build_cell_list_cache(params, cloud) for engine in engines]
        evaluate = [
            jax.jit(lambda inp, engine=engine: engine(inp).data.data)
            for engine in engines
        ]
        rng = np.random.default_rng(34)
        # Eight active rows and one inactive row per system, systems interleaved.
        rows = np.stack(
            [
                np.append(rng.choice(120, 8, False), 120),
                np.append(122 + rng.choice(60, 8, False), 182),
            ]
        )
        rows = jnp.asarray(rows.T.reshape(-1))
        old = state.particles.subset(Index(state.particles.keys, rows))
        keys = jax.random.split(jax.random.key(35), 3)
        # Translations that insert the inactive rows, then a deletion of all rows.
        for key, active in zip(keys, (True, True, False)):
            shift = jax.random.uniform(key, (18, 3), minval=-3.0, maxval=3.0) * A
            move = _move(state, rows, state.particles.data.positions[rows] + shift)
            new_inclusion = Index(inclusion.keys, jnp.full(18, 0 if active else 2))
            data = dataclasses.replace(move.data, inclusion=new_inclusion)
            new = Table(old.keys, data, _cls=old.cls)
            energies = [
                f(FusedLocalInput(params, cloud, (old, new), move.indices, table))
                for f, table in zip(evaluate, tables)
            ]
            testing.assert_allclose(
                energies[1], energies[0], EV, rtol=1e-12, atol=1e-12
            )

    def test_mixed_precision_matches_unculled_traversal(self):
        # float32 geometry with float64 parameters (x64 is on in tests) yields
        # float64 energies.
        state = _make_state(jax.random.key(36), (60,), (12.0,))
        state = _with_points(
            state, positions=state.particles.data.positions.astype(jnp.float32)
        )
        frame = TriclinicFrame.from_matrix(jnp.eye(3, dtype=jnp.float32)[None] * 12 * A)
        state = dataclasses.replace(
            state, systems=state.systems.set_data(_System(Cell(frame, (True,) * 3)))
        )
        params = _lj_params(1, 4.0)
        layout = CellListCacheParameters.estimate(
            state.particles,
            state.systems,
            _LJ_PAIR.cutoffs(params),
            chunk_size=4,
            key_layout="slots",
        )
        cloud = PointCloud(state.particles, state.systems)
        rows = _molecule_rows(state, 0)
        old = state.particles.subset(Index(state.particles.keys, rows))
        move = _move(state, rows, state.particles.data.positions[rows] + 1.5 * A)
        new = Table(old.keys, move.data, _cls=old.cls)
        energies = []
        for variant in (
            dataclasses.replace(layout, key_layout="cells", key_chunk_size=None),
            dataclasses.replace(layout, key_block_size=4, key_chunk_size=8),
        ):
            engine = FusedNeighborEnergy(
                _LJ_PAIR,
                variant,
                max_queries_per_system=3,
            )
            table = engine.build_cell_list_cache(params, cloud)
            energies.append(
                engine(
                    FusedLocalInput(params, cloud, (old, new), move.indices, table)
                ).data.data
            )
        assert energies[1].dtype == jnp.float64
        testing.assert_allclose(energies[1], energies[0], EV, rtol=1e-6)
