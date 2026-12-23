# Copyright 2024-2026 Cusp AI
# SPDX-License-Identifier: Apache-2.0

"""A stored skin list returns the pairs of a fresh search while its skin lasts."""

from __future__ import annotations

import dataclasses
import functools
import itertools
from collections.abc import Iterator
from contextlib import contextmanager

import jax
import jax.numpy as jnp
import numpy as np
import numpy.testing as npt
import pytest
from jax import Array

from kups.core.cell import Cell, TriclinicFrame
from kups.core.data import Index, Table
from kups.core.lens import identity_lens
from kups.core.neighborlist import (
    Edges,
    SkinList,
    SkinListUpdate,
    SkinNeighborList,
    UniversalNeighborlistParameters,
)
from kups.core.propagator import propagate_and_fix
from kups.core.result import as_result_function
from kups.core.typing import ExclusionId, InclusionId, ParticleId, SystemId
from kups.core.utils.jax import dataclass
from test.units import A

from ._builders import SamplePoints, SampleSystems


@contextmanager
def _x64(enabled: bool) -> Iterator[None]:
    """Scoped x64 toggle; `jax.enable_x64` only exists from jax 0.8."""
    prev = jax.config.read("jax_enable_x64")
    jax.config.update("jax_enable_x64", enabled)
    try:
        yield
    finally:
        jax.config.update("jax_enable_x64", prev)


CUTOFF, SKIN = 3.0, 1.0
type Pair = tuple[int, int, float, float, float]


@dataclass
class _State:
    particles: Table[ParticleId, SamplePoints]
    systems: Table[SystemId, SampleSystems]
    neighborlist_params: UniversalNeighborlistParameters
    skin_list: SkinList


@pytest.fixture(autouse=True)
def _x32() -> Iterator[None]:
    """States of one shape and precision share their compiles."""
    with _x64(False):
        yield


LENS = identity_lens(_State)
UPDATE = jax.jit(as_result_function(SkinListUpdate(LENS)))


CELLS = {
    "cubic": 9.0 * np.eye(3),
    "triclinic": np.array([[9.0, 0.0, 0.0], [2.0, 8.5, 0.0], [1.0, -1.5, 9.5]]),
    # Half the cell limits the skin to 0.5 A.
    "mid": 7.0 * np.eye(3),
    # narrower than twice the cutoff: no skin to spend
    "narrow": 4.5 * np.eye(3),
}
PARTICLES = {"cubic": 80, "triclinic": 80, "mid": 40, "narrow": 20}
PBC = (True, True, True)
SLAB = (True, True, False)
VACUUM = (False, False, False)
# d_now = d_built @ STRAIN shortens a pair vector by at most 1.2%.
STRAIN = np.eye(3) + 0.01 * np.array([[1, 0, 0], [0.5, -1, 0], [0.2, 0.3, 0.5]])


def _fluid(n: int, box: float, dtype: type, seed: int = 0) -> Array:
    rng = np.random.default_rng(seed)
    return jnp.asarray(rng.uniform(0, box, (n, 3)), dtype)


def _systems(
    lattice: np.ndarray, periodic: tuple[bool, bool, bool], n_sys: int, dtype: type
) -> Table[SystemId, SampleSystems]:
    vectors = jnp.repeat(jnp.asarray(lattice, dtype)[None], n_sys, axis=0)
    cell = Cell.from_pbc(TriclinicFrame.from_matrix(vectors * A), periodic)
    return Table(tuple(SystemId(i) for i in range(n_sys)), SampleSystems(cell))


def _build(
    positions: Array,
    lattice: np.ndarray,
    periodic: tuple[bool, bool, bool] = PBC,
    n_sys: int = 1,
    compacted: bool = False,
    exclusion: Array | None = None,
) -> _State:
    """``n_sys`` copies of one cell, each with the same share of the particles.

    Reads mask the stored edges in place, or compact them if ``compacted``.
    """
    n = len(positions)
    systems = _systems(lattice, periodic, n_sys, positions.dtype)
    system = Index(systems.keys, jnp.arange(n) * n_sys // n)
    points = SamplePoints(
        positions * A,
        system,
        system.to_cls(InclusionId),
        Index.integer(
            jnp.arange(n) if exclusion is None else exclusion, n=n, label=ExclusionId
        ),
    )
    particles = Table(tuple(ParticleId(i) for i in range(n)), points)
    cutoffs = systems.set_data(jnp.full(n_sys, CUTOFF, positions.dtype) * A)
    skin = jnp.asarray(SKIN, positions.dtype) * A
    skin_list = SkinList.create(particles, systems, cutoffs, skin)
    capacities = skin_list.parameters
    if compacted:
        capacities = UniversalNeighborlistParameters.estimate(
            system.counts, systems, cutoffs, base=1
        )
        assert capacities.avg_edges < skin_list.parameters.avg_edges
    return _State(particles, systems, capacities, skin_list)


@functools.cache
def _state(
    cell: str = "cubic",
    periodic: tuple[bool, bool, bool] = PBC,
    dtype: type = jnp.float32,
    n_sys: int = 1,
    compacted: bool = False,
) -> _State:
    """A fluid in a cell of ``CELLS``. States of one shape share their compiles."""
    lattice = CELLS[cell]
    positions = _fluid(PARTICLES[cell], float(lattice[0, 0]), dtype)
    return _build(positions, lattice, periodic, n_sys, compacted)


def _positions(state: _State) -> Array:
    return state.particles.data.positions.to(A)


def _moved(
    state: _State, positions: Array, lattice: np.ndarray | None = None
) -> _State:
    """``state`` with other positions and, if given, another lattice."""
    data = state.particles.data
    points = SamplePoints(positions * A, data.system, data.inclusion, data.exclusion)
    state = dataclasses.replace(state, particles=state.particles.set_data(points))
    if lattice is None:
        return state
    periodic = state.systems.data.cell.periodic
    systems = _systems(lattice, periodic, state.systems.size, positions.dtype)
    return dataclasses.replace(state, systems=systems)


def _geometry(state: _State) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Positions, system of each particle and its lattice, in float64."""
    data = state.particles.data
    system = np.asarray(data.system.raw_indices)
    lattice = np.asarray(state.systems.data.cell.vectors.to(A), np.float64)
    return np.asarray(data.positions.to(A), np.float64), system, lattice[system]


def _as_set(i: np.ndarray, j: np.ndarray, vectors: np.ndarray) -> set[Pair]:
    """Each pair with its vector, which does not depend on how positions wrap."""
    rows = zip(i.tolist(), j.tolist(), *np.round(vectors, 3).T.tolist(), strict=True)
    pairs = list(rows)
    assert len(pairs) == len(set(pairs))
    return set(pairs)


def _pairs(state: _State, edges: Edges) -> set[Pair]:
    positions, _, lattice = _geometry(state)
    raw = np.asarray(edges.indices.raw_indices)
    listed = raw[:, 0] < len(positions)
    i, j = raw[listed].T
    shifts = np.asarray(edges.shifts, np.float64)[listed, 0]
    vectors = positions[j] - positions[i] + np.einsum("ea,eab->eb", shifts, lattice[i])
    return _as_set(i, j, vectors)


def _searched(state: _State) -> set[Pair]:
    """Pairs within the cutoff by brute force over the images next to the nearest.

    The nearest image of a pair in one exclusion group is left out.
    """
    positions, system, lattice = _geometry(state)
    n = len(positions)
    i, j = (index.ravel() for index in np.indices((n, n)))
    exclusion = np.asarray(state.particles.data.exclusion.raw_indices)
    periodic = np.asarray(state.systems.data.cell.periodic)
    fractional = np.einsum("eb,ebc->ec", positions, np.linalg.inv(lattice))
    separation = fractional[j] - fractional[i]
    nearest = -np.round(separation) * periodic
    found: set[Pair] = set()
    for offset in itertools.product((0, -1, 1), repeat=3):
        shifts = nearest + np.asarray(offset) * periodic
        vectors = np.einsum("ea,eab->eb", separation + shifts, lattice[i])
        keep = (system[i] == system[j]) & (np.linalg.norm(vectors, axis=-1) < CUTOFF)
        if offset == (0, 0, 0):
            keep &= exclusion[i] != exclusion[j]
        elif not np.any(np.asarray(offset) * periodic):
            continue
        found |= _as_set(i[keep], j[keep], vectors[keep])
    return found


@jax.jit
@as_result_function
def _edges(state: _State, queried_keys: Index[ParticleId] | None) -> Edges:
    reader = SkinNeighborList.from_state(state, state.skin_list.cutoffs)
    return reader(state.particles, state.systems, queried_keys=queried_keys)


def _read(state: _State, queried_keys: Index[ParticleId] | None = None) -> set[Pair]:
    while (result := _edges(state, queried_keys)).failed_assertions:
        state = result.fix_or_raise(state)
    size = state.particles.size if queried_keys is None else queried_keys.size
    assert len(result.value) <= state.neighborlist_params.avg_edges * size
    return _pairs(state, result.value)


def _kept(state: _State, updated: _State) -> bool:
    built = updated.skin_list.reference.positions.to(A)
    return bool(jnp.all(built == state.skin_list.reference.positions.to(A)))


@pytest.mark.parametrize(
    ("cell", "periodic", "dtype", "n_sys", "compacted"),
    [
        ("cubic", PBC, jnp.float32, 1, False),
        ("cubic", SLAB, jnp.float64, 2, True),
        ("triclinic", PBC, jnp.float64, 1, True),
        ("triclinic", VACUUM, jnp.float32, 2, False),
        ("mid", PBC, jnp.float32, 1, False),
        ("mid", SLAB, jnp.float64, 2, True),
        ("narrow", PBC, jnp.float64, 2, False),
        ("narrow", SLAB, jnp.float32, 1, True),
    ],
)
def test_reads_the_pairs_of_a_search_after_motion_wraps_and_strain(
    cell: str,
    periodic: tuple[bool, bool, bool],
    dtype: type,
    n_sys: int,
    compacted: bool,
):
    with _x64(dtype == jnp.float64):
        state = _state(cell, periodic, dtype, n_sys, compacted)
        assert _read(state) == _searched(state)
        # 0.3 of the skin a 7 A cell leaves, then whole cells of displacement.
        rng = np.random.default_rng(1)
        positions = _positions(state)
        step = rng.normal(size=positions.shape)
        step *= 0.15 * SKIN / np.linalg.norm(step, axis=-1, keepdims=True)
        images = rng.integers(-1, 2, positions.shape) * np.asarray(periodic)
        for strain in (np.eye(3), STRAIN):
            lattice = CELLS[cell] @ strain
            moved = (positions + step) @ strain + images @ lattice
            new = _moved(state, jnp.asarray(moved, dtype), lattice)
            updated = propagate_and_fix(UPDATE, jax.random.key(0), new)
            # A cell narrower than twice the cutoff has no skin to spend.
            assert _kept(state, updated) is (cell != "narrow")
            assert _read(updated) == _searched(updated)


@pytest.mark.parametrize("periodic", [PBC, SLAB, (True, False, False), VACUUM])
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_build_and_rebuild_skip_images_outside_the_usable_skin(
    periodic: tuple[bool, bool, bool], dtype: type
) -> None:
    with _x64(dtype == jnp.float64):
        positions = jnp.array([[0, 0, 0], [3.125, 0, 0]] * 2, dtype)
        state = _build(positions, CELLS["mid"], periodic, n_sys=2)
        params = state.skin_list.parameters
        assert params.avg_image_candidates == params.avg_candidates
        assert len(_pairs(state, state.skin_list.edges)) == 4

        moved = _moved(state, positions + 1.0)
        result = UPDATE(jax.random.key(0), moved)
        result.raise_assertion()
        rebuilt = result.value
        assert not _kept(state, rebuilt)
        assert len(_pairs(rebuilt, rebuilt.skin_list.edges)) == 4

        # Both pairs enter the cutoff without another build.
        near = _moved(rebuilt, _positions(rebuilt).at[1::2, 0].add(-0.1875))
        assert near.skin_list.is_complete(near.particles, near.systems)
        assert _read(near) == _searched(near)


def test_half_the_cell_caps_the_skin_so_an_excluded_image_stays_excluded():
    # The 3.4 A image is excluded. The 3.6 A image lies outside the search.
    positions = (
        _fluid(40, 7.0, jnp.float32)
        .at[:2]
        .set(jnp.array([[1.0, 0.5, 0.5], [4.4, 0.5, 0.5]]))
    )
    state = _build(positions, CELLS["mid"], exclusion=jnp.arange(40).at[1].set(0))
    assert not {p for p in _read(state) if p[:2] in ((0, 1), (1, 0))}
    # 0.98 A of approach is less than the skin and makes the 3.6 A image the
    # minimum image, at 2.62 A.
    near = positions.at[:2, 0].add(jnp.array([-0.49, 0.49]))
    new = _moved(state, near)
    assert not bool(new.skin_list.is_complete(new.particles, new.systems))
    updated = propagate_and_fix(UPDATE, jax.random.key(0), new)
    assert not {p for p in _read(updated) if p[:2] in ((0, 1), (1, 0))}
    assert _read(updated) == _searched(updated)


def test_update_rebuilds_only_when_the_skin_is_used_up():
    state = _state()
    positions = _positions(state)
    near = _moved(state, positions.at[0, 0].add(0.49 * SKIN))
    out = UPDATE(jax.random.key(0), near)
    out.raise_assertion()
    assert _kept(state, out.value)
    far = _moved(state, positions.at[0, 0].add(0.51 * SKIN))
    assert not bool(far.skin_list.is_complete(far.particles, far.systems))
    out = UPDATE(jax.random.key(0), far)
    out.raise_assertion()
    npt.assert_array_equal(
        out.value.skin_list.reference.positions.to(A), _positions(far)
    )
    assert _read(out.value) == _searched(far)


def test_update_rebuilds_after_the_cell_shrank():
    state = _state()
    scale = 0.7
    shrunk = _moved(state, scale * _positions(state), scale * CELLS["cubic"])
    assert not bool(shrunk.skin_list.is_complete(shrunk.particles, shrunk.systems))
    updated = propagate_and_fix(UPDATE, jax.random.key(0), shrunk)
    assert _read(updated) == _searched(updated)


def test_a_rebuild_that_outgrows_its_capacities_keeps_the_list_and_is_fixed():
    state = _state()
    stored = state.skin_list
    # All particles in one corner: more pairs than the stored edges hold.
    dense = _moved(state, _positions(state) / 3)
    out = UPDATE(jax.random.key(0), dense)
    assert out.failed_assertions
    npt.assert_array_equal(
        out.value.skin_list.edges.indices.raw_indices, stored.edges.indices.raw_indices
    )
    assert _kept(state, out.value)
    fixed = propagate_and_fix(UPDATE, jax.random.key(0), dense)
    assert fixed.skin_list.parameters.avg_edges > stored.parameters.avg_edges
    assert len(fixed.skin_list.edges) == (
        fixed.skin_list.parameters.avg_edges * dense.particles.size
    )
    assert _read(fixed) == _searched(fixed)


def test_reader_refuses_cutoffs_beyond_the_list():
    state = _state()
    cutoffs = state.skin_list.cutoffs
    reader = SkinNeighborList.from_state(state, cutoffs.set_data(cutoffs.data * 1.1))
    result = jax.jit(as_result_function(reader))(state.particles, state.systems)
    with pytest.raises(AssertionError, match="exceed the skin list"):
        result.raise_assertion()


@pytest.mark.parametrize("compacted", [False, True])
def test_reader_returns_the_pairs_of_queried_keys(compacted: bool):
    state = _state(compacted=compacted)
    queried = Index(state.particles.keys, jnp.array([3, 7]))
    touching = {p for p in _searched(state) if p[0] in (3, 7) or p[1] in (3, 7)}
    assert _read(state, queried) == touching
