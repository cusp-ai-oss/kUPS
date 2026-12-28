# Copyright 2024-2026 Cusp AI
# SPDX-License-Identifier: Apache-2.0

"""Tests for the Jaxified potential from kups.potential.mliap.tojax."""

from __future__ import annotations

import json
import zipfile
from itertools import product

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import Array, export

from kups.core import units
from kups.core.capacity import FixedCapacity
from kups.core.cell import Cell, PeriodicCell, TriclinicFrame
from kups.core.data.index import Index
from kups.core.data.table import Table
from kups.core.lens import lens
from kups.core.neighborlist import AllDenseNearestNeighborList
from kups.core.potential import PotentialOut
from kups.core.result import as_result_function
from kups.core.typing import (
    UNSPECIFIED_SPIN,
    ExclusionId,
    InclusionId,
    ParticleId,
    SystemId,
)
from kups.core.units import testing
from kups.core.utils.jax import astype_floating, dataclass
from kups.core.utils.kahan import KahanSummand
from kups.core.utils.msgpack import serialize as msgpack_serialize
from kups.potential.common.energy import PotentialFromEnergy
from kups.potential.mliap.tojax import (
    TojaxedMliap,
    UMATaskName,
    make_tojaxed_potential,
)
from test.units import EV, A, as_length

# --- Data structures ---


@dataclass
class AtomData:
    positions: units.Length
    atomic_numbers: Array
    system: Index[SystemId]
    inclusion: Index[InclusionId]
    exclusion: Index[ExclusionId]


@dataclass
class SystemData:
    cell: Cell
    cutoff: units.Length


@dataclass
class State:
    atoms: Table[ParticleId, AtomData]
    systems: Table[SystemId, SystemData]
    jaxified_model: TojaxedMliap
    out: KahanSummand[PotentialOut[tuple[()], tuple[()]]]
    neighborlist: AllDenseNearestNeighborList


# --- Mock helpers ---


def _make_mock_exported(
    fn=None,
) -> tuple[export.Exported, list]:
    """Create a mock Jaxified exported function with symbolic shapes."""
    mock_params = [np.array(1.0, dtype=np.float32)]

    if fn is None:

        @jax.jit
        def fn(params: list[jax.Array], x: dict[str, jax.Array]) -> jax.Array:
            return jnp.sum(x["pos"] ** 2) * params[0] * jnp.ones_like(x["charge"])

    concrete: dict[str, np.ndarray] = {
        "pos": np.zeros((4, 3), dtype=np.float32),
        "atomic_numbers": np.zeros((4,), dtype=np.int32),
        "cell": np.zeros((2, 3, 3), dtype=np.float32),
        "pbc": np.ones((2, 3), dtype=np.bool_),
        "edge_index": np.zeros((2, 6), dtype=np.int32),
        "cell_offsets": np.zeros((6, 3), dtype=np.float32),
        "charge": np.zeros((2,), dtype=np.float32),
        "spin": np.zeros((2,), dtype=np.float32),
        "batch": np.zeros((4,), dtype=np.int32),
    }
    shapes: dict[str, str] = {
        "pos": "n_atoms, _",
        "atomic_numbers": "n_atoms",
        "cell": "n_sys, _, _",
        "pbc": "n_sys, _",
        "edge_index": "_, n_edges",
        "cell_offsets": "n_edges, _",
        "charge": "n_sys",
        "spin": "n_sys",
        "batch": "n_atoms",
    }
    specs = export.symbolic_args_specs(
        (mock_params, concrete), shapes_specs=(None, shapes)
    )
    exported = export.export(fn)(*specs)
    return exported, mock_params


# --- Fixtures ---


@pytest.fixture(scope="module")
def mock_exported():
    return _make_mock_exported()


@pytest.fixture(scope="module")
def jaxified_model(mock_exported):
    exported, params = mock_exported
    return TojaxedMliap(
        cutoff=Table((SystemId(0),), jnp.array([5.0]) * A),
        params=params,
        model=exported,
    )


@pytest.fixture(scope="module")
def simple_system(jaxified_model):
    """4 atoms in a 10 Angstrom cubic box."""
    n_atoms = 4
    positions = jnp.array(
        [[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [0.0, 3.0, 0.0], [3.0, 3.0, 0.0]]
    )
    atomic_numbers = jnp.array([6, 8, 6, 8], dtype=int)
    system_ids = Index.new([SystemId(0)] * n_atoms)
    inclusion_ids = Index.new([InclusionId(0)] * n_atoms)
    exclusion_ids = Index.new([ExclusionId(i) for i in range(n_atoms)])
    cell = PeriodicCell(TriclinicFrame.from_matrix((jnp.eye(3)[None] * 10.0) * A))

    return State(
        atoms=Table.arange(
            AtomData(
                positions=as_length(positions),
                atomic_numbers=atomic_numbers,
                system=system_ids,
                inclusion=inclusion_ids,
                exclusion=exclusion_ids,
            ),
            label=ParticleId,
        ),
        systems=Table.arange(
            SystemData(cell=cell, cutoff=jnp.array([5.0]) * A),
            label=SystemId,
        ),
        jaxified_model=jaxified_model,
        out=KahanSummand.init(
            PotentialOut(Table.arange(jnp.zeros((1,)) * EV, label=SystemId), (), ())
        ),
        neighborlist=AllDenseNearestNeighborList(
            avg_edges=FixedCapacity(n_atoms),
            avg_image_candidates=FixedCapacity(n_atoms),
            cutoffs=Table((SystemId(0),), jnp.array([5.0]) * A),
        ),
    )


@pytest.fixture(scope="module")
def potential(jaxified_model):
    return make_tojaxed_potential(
        particles_view=lambda s: s.atoms,
        systems_view=lambda s: s.systems,
        neighborlist_view=lambda s: s.neighborlist,
        model=jaxified_model,
        gradient_lens=lens(lambda x: ()),
        hessian_lens=lens(lambda x: ()),
        hessian_idx_view=lambda x: (),
        out_cache_lens=lens(lambda x: x.out, cls=State),
        patch_idx_view=lambda x: PotentialOut(
            Table((SystemId(0),), Index.new((SystemId(0),)), _cls=SystemId), (), ()
        ),
    )


# --- Tests ---


class TestTojaxedMliapFromZipFile:
    def test_loads_model_correctly(self, tmp_path, mock_exported):
        """Test from_zip_file loads cutoff, params, and model."""
        exported, params = mock_exported
        cutoff = 5.0
        zip_path = tmp_path / "mock.zip"
        with zipfile.ZipFile(zip_path, "w") as zf:
            zf.writestr("model.jax", exported.serialize())
            zf.writestr("metadata.json", json.dumps({"cutoff": cutoff}))
            zf.writestr("params.msgpack", msgpack_serialize(params))

        model = TojaxedMliap.from_zip_file(zip_path)

        testing.assert_allclose(model.cutoff.data, jnp.array([cutoff]) * A, A)
        assert model.params is not None
        assert model.model is not None


class TestJaxifiedEnergy:
    def test_energy_value(self, simple_system, potential):
        """Test energy computation matches expected value from mock model.

        Mock model computes energy = sum(pos^2) per system.
        Positions: [[0,0,0],[3,0,0],[0,3,0],[3,3,0]] -> sum = 36.
        """
        state = simple_system
        potential_fn = as_result_function(potential)

        state = potential_fn(state).fix_or_raise(state)
        result = potential_fn(state)
        result.raise_assertion()

        assert result.value.data.total_energies.data.shape == (1,)
        testing.assert_allclose(
            result.value.data.total_energies.data, jnp.array([36.0]) * EV, EV
        )

    @pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
    def test_energy_in_the_dtype_of_the_positions(
        self, simple_system, potential, dtype
    ):
        """The exported model runs in float32; energies come back in the dtype of
        the positions."""
        state = astype_floating(simple_system, dtype)
        potential_fn = as_result_function(potential)

        state = potential_fn(state).fix_or_raise(state)
        energies = potential_fn(state).value.data.total_energies.data

        assert energies.dtype == dtype
        testing.assert_allclose(energies, jnp.array([36.0]) * EV, EV)


class TestMakeJaxifiedPotential:
    def test_returns_potential_from_energy(self, potential):
        assert isinstance(potential, PotentialFromEnergy)


@dataclass
class ChargedSystem:
    cell: Cell
    total_charge: Array
    spin_multiplicity: Array


@dataclass
class ChargedState:
    particles: Table[ParticleId, AtomData]
    systems: Table[SystemId, ChargedSystem]
    neighborlist: AllDenseNearestNeighborList


@pytest.fixture(scope="module")
def uma_potentials(tmp_path_factory):
    from kups.application.potential.filter import POSITIONS_ONLY
    from kups.application.simulations.potentials import TojaxPotentialConfig
    from kups.core.lens import identity_lens

    @jax.jit
    def charge_spin_fn(params: list[jax.Array], x: dict[str, jax.Array]) -> jax.Array:
        return params[0] * (10.0 * x["charge"] + x["spin"])

    exported, params = _make_mock_exported(charge_spin_fn)
    zip_path = tmp_path_factory.mktemp("uma") / "omol.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("model.jax", exported.serialize(vjp_order=1))
        zf.writestr("metadata.json", json.dumps({"cutoff": 5.0}))
        zf.writestr("params.msgpack", msgpack_serialize(params))

    def build(task_name: UMATaskName | None):
        potential, _ = TojaxPotentialConfig(
            model_path=zip_path, task_name=task_name
        ).build(
            identity_lens(ChargedState),
            POSITIONS_ONLY,
            neighborlist_factory=lambda s, _: s.neighborlist,
        )
        return as_result_function(potential)

    return {task: build(task) for task in (None, "omol", "omat")}


@pytest.mark.parametrize("system_ids", [(5,), (5, 8)])
@pytest.mark.parametrize("periodic", list(product((False, True), repeat=3)))
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_systems_share_the_exported_uma_task(
    uma_potentials, system_ids, periodic, dtype
):
    keys = tuple(map(SystemId, system_ids))
    n = len(keys)
    atoms = Table(
        (ParticleId(0), ParticleId(1)),
        AtomData(
            positions=as_length(jnp.array([[0, 0, 0], [1, 0, 0]], dtype)),
            atomic_numbers=jnp.array([1, 1]),
            system=Index(keys, jnp.array([0, n - 1])),
            inclusion=Index((InclusionId(0),), jnp.array([0, 0])),
            exclusion=Index((ExclusionId(0), ExclusionId(1)), jnp.array([0, 1])),
        ),
    )
    vectors = jnp.eye(3, dtype=dtype)[None].repeat(n, 0) * 10.0
    cell = Cell.from_pbc(TriclinicFrame.from_matrix(as_length(vectors)), periodic)
    systems = Table(
        keys,
        ChargedSystem(
            cell=cell,
            total_charge=jnp.array([2, -1])[:n],
            spin_multiplicity=jnp.array([3, UNSPECIFIED_SPIN])[:n],
        ),
    )
    nl = AllDenseNearestNeighborList(
        avg_edges=FixedCapacity(8),
        avg_image_candidates=FixedCapacity(8),
        cutoffs=Table(keys, as_length(jnp.full(n, 5.0, dtype))),
    )
    state = ChargedState(atoms, systems, nl)

    def eval_energy(task_name: UMATaskName | None) -> units.Energy:
        res = uma_potentials[task_name](state)
        res.raise_assertion()
        assert res.value.data.total_energies.keys == keys
        return res.value.data.total_energies.data

    testing.assert_allclose(
        eval_energy("omol"), jnp.array([23, -9], dtype)[:n] * EV, EV
    )
    testing.assert_allclose(
        eval_energy("omat"), jnp.array([23, -10], dtype)[:n] * EV, EV
    )
    testing.assert_allclose(eval_energy(None), jnp.zeros(n, dtype) * EV, EV)
