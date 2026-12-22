# Copyright 2024-2026 Cusp AI
# SPDX-License-Identifier: Apache-2.0

"""Tests for kups.application.md.data."""

from __future__ import annotations

import inspect
from pathlib import Path

import ase
import ase.io
import jax
import jax.numpy as jnp
import numpy as np
import numpy.testing as npt
import pytest

import kups.application.md.data as md_data
from kups.application.md.data import (
    BAOABLangevinParams,
    BAOABNPTLangevinParams,
    CSVRNPTParams,
    CSVRParams,
    MdParameters,
    MDParticles,
    MDSystems,
    VerletParams,
    md_state_from_ase,
    md_state_from_particles_and_cell,
)
from kups.application.utils.particles import Particles, particles_from_arrays
from kups.core import units
from kups.core.cell import AnyPeriodicity, Cell, TriclinicFrame
from kups.core.data import Index, Table
from kups.core.typing import UNSPECIFIED_SPIN, ExclusionId, Label, ParticleId, SystemId
from kups.core.units import catalog as u
from kups.core.units import testing
from test.units import AMU, AMU_A_PER_FS, EV, FORCE, MOMENTUM, PRESSURE, T0, A


@pytest.fixture
def md_config() -> MdParameters:
    """Return a complete MD configuration for builder tests."""
    return MdParameters(
        temperature="300 K",
        time_step="1 fs",
        friction_coefficient="0.01 1/fs",
        thermostat_time_constant="100 fs",
        target_pressure="1e5 Pa",
        pressure_coupling_time="1e3 fs",
        compressibility="4.5e-10 1/Pa",
        minimum_scale_factor=0.9,
        integrator="verlet",
        initialize_momenta=False,
    )


def _cell() -> Cell[AnyPeriodicity]:
    """Return an unbatched triclinic test cell."""
    return Cell.from_pbc(
        TriclinicFrame.from_matrix(
            jnp.array(
                [
                    [4.0, 0.0, 0.0],
                    [0.5, 5.0, 0.0],
                    [0.25, 0.75, 6.0],
                ]
            )
            * A
        ),
        (True, True, True),
    )


def _particles(
    system: Index[SystemId],
    *,
    keys: tuple[ParticleId, ...] | None = None,
) -> Table[ParticleId, Particles]:
    """Build a one-system particle table for builder tests."""
    n_particles = len(system)
    if keys is None:
        keys = tuple(ParticleId(i) for i in range(n_particles))
    return Table(
        keys,
        Particles(
            positions=jnp.arange(n_particles * 3, dtype=float).reshape(n_particles, 3)
            * A,
            masses=jnp.arange(1, n_particles + 1, dtype=float) * u.amu,
            atomic_numbers=jnp.full(n_particles, 18, dtype=int),
            charges=jnp.zeros(n_particles) * u.e,
            labels=Index(
                (Label("Ar"),),
                jnp.zeros(n_particles, dtype=int),
                _cls=Label,
            ),
            system=system,
        ),
        _cls=ParticleId,
    )


def _assert_tree_allclose(actual: object, expected: object) -> None:
    """Compare two PyTrees numerically, including structure and dimensions.

    A quantity flattens to its base magnitudes and keeps its dimension in the
    treedef, so equal structures compare every leaf in the same unit.
    """
    actual_leaves, actual_structure = jax.tree.flatten(actual)
    expected_leaves, expected_structure = jax.tree.flatten(expected)
    assert actual_structure == expected_structure
    for actual_leaf, expected_leaf in zip(actual_leaves, expected_leaves, strict=True):
        npt.assert_allclose(actual_leaf, expected_leaf, rtol=1e-12, atol=1e-12)


def test_public_builder_signature_and_export() -> None:
    """Public signature, keyword-only key, and module export."""
    signature = inspect.signature(md_state_from_particles_and_cell)

    assert tuple(signature.parameters) == (
        "particles",
        "cell",
        "config",
        "key",
        "total_charge",
        "spin_multiplicity",
    )
    assert signature.parameters["key"].kind is inspect.Parameter.KEYWORD_ONLY
    assert signature.parameters["key"].default is None
    assert "md_state_from_particles_and_cell" in md_data.__all__


def test_builder_preserves_identity_and_geometry(md_config: MdParameters) -> None:
    """Particle keys, the sole SystemId, and geometry are preserved."""
    system_key = SystemId(12)
    particle_keys = (ParticleId(4), ParticleId(9))
    particles = _particles(
        Index((system_key,), jnp.zeros(2, dtype=int)),
        keys=particle_keys,
    )
    cell = _cell()

    md_particles, systems = md_state_from_particles_and_cell(particles, cell, md_config)

    assert md_particles.keys == particle_keys
    assert md_particles.data.system.keys == (system_key,)
    npt.assert_array_equal(
        md_particles.data.system.value,
        [system_key, system_key],
    )
    assert systems.keys == (system_key,)
    npt.assert_array_equal(
        md_particles.data.positions.to(A),
        particles.data.positions.to(A),
    )
    assert systems.data.cell.vectors.shape == (1, 3, 3)
    npt.assert_array_equal(systems.data.cell.vectors[0].to(A), cell.vectors.to(A))


def test_empty_particles_are_rejected(md_config: MdParameters) -> None:
    """Empty particle tables raise ValueError."""
    particles = _particles(
        Index((SystemId(12),), jnp.empty((0,), dtype=int)),
        keys=(),
    )

    with pytest.raises(ValueError, match="particles.*at least one"):
        md_state_from_particles_and_cell(particles, _cell(), md_config)


def test_multiple_system_keys_are_rejected(md_config: MdParameters) -> None:
    """Multiple SystemId keys raise ValueError."""
    particles = _particles(
        Index((SystemId(12), SystemId(13)), jnp.array([0, 1])),
    )

    with pytest.raises(ValueError, match="particles.*exactly one system"):
        md_state_from_particles_and_cell(particles, _cell(), md_config)


def test_invalid_reference_into_single_system_key_is_rejected(
    md_config: MdParameters,
) -> None:
    """Indices that do not select the sole SystemId raise ValueError."""
    particles = _particles(
        Index((SystemId(12),), jnp.array([0, 1])),
    )

    with pytest.raises(ValueError, match="particles.*sole SystemId"):
        md_state_from_particles_and_cell(particles, _cell(), md_config)


def test_column_vector_system_indices_are_rejected(md_config: MdParameters) -> None:
    """Column-vector system.indices raise ValueError."""
    particles = _particles(
        Index((SystemId(12),), jnp.zeros((2, 1), dtype=int)),
    )

    with pytest.raises(
        ValueError, match=r"particles.*one system reference per particle"
    ):
        md_state_from_particles_and_cell(particles, _cell(), md_config)


def test_batched_cell_is_rejected(md_config: MdParameters) -> None:
    """A cell whose vectors are not shape (3, 3) raises ValueError."""
    particles = _particles(
        Index((SystemId(12),), jnp.zeros(2, dtype=int)),
    )

    with pytest.raises(ValueError, match=r"cell\.vectors.*\(3, 3\)"):
        md_state_from_particles_and_cell(particles, _cell()[None], md_config)


def test_ase_wrapper_delegates_to_source_neutral_builder(
    md_config: MdParameters, monkeypatch: pytest.MonkeyPatch
) -> None:
    """md_state_from_ase forwards adapter output to the source-neutral builder."""
    particles = _particles(
        Index((SystemId(0),), jnp.zeros(2, dtype=int)),
    )
    cell = _cell()
    key = jax.random.key(7)
    expected = (object(), object())
    calls: list[tuple[object, ...]] = []

    def fake_particles_from_ase(
        atoms: ase.Atoms | str | Path,
    ) -> tuple[Table[ParticleId, Particles], Cell[AnyPeriodicity], object]:
        calls.append(("adapter", atoms))
        return particles, cell, object()

    def fake_md_state_from_particles_and_cell(
        actual_particles: Table[ParticleId, Particles],
        actual_cell: Cell[AnyPeriodicity],
        actual_config: MdParameters,
        *,
        key: jax.Array | None = None,
        total_charge: object = None,
        spin_multiplicity: object = None,
    ) -> tuple[object, object]:
        del total_charge, spin_multiplicity
        calls.append(("builder", actual_particles, actual_cell, actual_config, key))
        return expected

    monkeypatch.setattr(md_data, "particles_from_ase", fake_particles_from_ase)
    monkeypatch.setattr(
        md_data,
        "ase_charge_and_spin",
        lambda atoms, **_: (None, None),
    )
    monkeypatch.setattr(
        md_data,
        "md_state_from_particles_and_cell",
        fake_md_state_from_particles_and_cell,
    )

    actual = md_state_from_ase("input.cif", md_config, key=key)

    assert actual is expected
    assert calls == [
        ("adapter", "input.cif"),
        ("builder", particles, cell, md_config, key),
    ]


@pytest.mark.parametrize("use_path", [False, True], ids=["atoms", "file-path"])
def test_ase_wrapper_retains_input_forms(
    md_config: MdParameters, tmp_path: Path, use_path: bool
) -> None:
    """ASE Atoms and file-path inputs remain supported."""
    atoms = ase.Atoms(
        "Ar2",
        positions=[[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]],
        cell=[4.0, 4.0, 4.0],
        pbc=True,
    )
    source: ase.Atoms | str = atoms
    if use_path:
        path = tmp_path / "atoms.cif"
        ase.io.write(path, atoms)
        source = str(path)

    particles, systems = md_state_from_ase(source, md_config)

    assert particles.keys == (ParticleId(0), ParticleId(1))
    assert systems.keys == (SystemId(0),)


def test_array_builder_matches_ase_for_skewed_cell(
    md_config: MdParameters,
) -> None:
    """Array and ASE paths agree for the same skewed-cell input."""
    positions = jnp.array(
        [
            [0.4, 0.8, 1.2],
            [1.5, 0.3, 2.1],
            [0.7, 1.1, 0.5],
        ]
    )
    cell_vectors = jnp.array(
        [
            [0.0, 2.0, 0.0],
            [1.5, 0.2, 0.0],
            [0.3, 0.4, 3.0],
        ]
    )
    masses = jnp.array([12.5, 16.25, 14.0])
    atomic_numbers = jnp.array([6, 8, 7])
    charges = jnp.array([0.2, -0.3, 0.1])
    labels = ["carbon-site", "oxygen-site", "nitrogen-site"]
    atoms = ase.Atoms(
        "CON",
        positions=np.asarray(positions),
        cell=np.asarray(cell_vectors),
        masses=np.asarray(masses),
        pbc=(True, False, True),
    )
    atoms.info["_atom_type_partial_charge"] = np.asarray(charges)
    atoms.info["_atom_site_label"] = labels
    key = jax.random.key(23)

    array_particles, array_cell, _ = particles_from_arrays(
        positions=positions * u.angstrom,
        cell_vectors=cell_vectors * u.angstrom,
        periodicity=(True, False, True),
        masses=masses * u.amu,
        atomic_numbers=atomic_numbers,
        charges=charges * u.e,
        labels=labels,
    )
    actual_particles, actual_systems = md_state_from_particles_and_cell(
        array_particles,
        array_cell,
        md_config,
        key=key,
    )
    expected_particles, expected_systems = md_state_from_ase(
        atoms,
        md_config,
        key=key,
    )

    assert not jnp.allclose(cell_vectors, jnp.tril(cell_vectors))
    assert actual_particles.keys == expected_particles.keys
    assert actual_systems.keys == expected_systems.keys
    _assert_tree_allclose(actual_particles.data, expected_particles.data)
    _assert_tree_allclose(actual_systems.data, expected_systems.data)


def test_canonical_array_outputs_support_table_union(
    md_config: MdParameters,
) -> None:
    """Canonical source-adapter outputs remain compatible with Table.union()."""
    outputs = []
    for offset in (0.0, 0.5):
        particles, cell, _ = particles_from_arrays(
            positions=jnp.array(
                [
                    [0.2 + offset, 0.4, 0.6],
                    [1.1 + offset, 1.3, 1.5],
                ]
            )
            * u.angstrom,
            cell_vectors=jnp.diag(jnp.array([4.0, 5.0, 6.0])) * u.angstrom,
            periodicity=(True, True, True),
            masses=jnp.array([22.99, 35.45]) * u.amu,
            atomic_numbers=jnp.array([11, 17]),
            charges=jnp.array([0.75, -0.75]) * u.e,
            labels=["Na", "Cl"],
        )
        outputs.append(md_state_from_particles_and_cell(particles, cell, md_config))

    merged_particles, merged_systems = Table.union(
        [outputs[0][0], outputs[1][0]],
        [outputs[0][1], outputs[1][1]],
    )

    assert merged_particles.keys == tuple(ParticleId(i) for i in range(4))
    assert merged_systems.keys == (SystemId(0), SystemId(1))
    assert merged_particles.data.system.keys == (SystemId(0), SystemId(1))
    npt.assert_array_equal(merged_particles.data.system.value, [0, 0, 1, 1])
    assert merged_particles.data.exclusion.keys == (
        ExclusionId(0),
        ExclusionId(1),
    )
    npt.assert_array_equal(merged_particles.data.exclusion.value, [0, 1, 0, 1])
    assert merged_systems.data.cell.vectors.shape == (2, 3, 3)


def test_key_alone_controls_momentum_initialization(
    md_config: MdParameters,
) -> None:
    """key controls momenta; MdParameters.initialize_momenta is ignored."""
    particles = _particles(
        Index((SystemId(4),), jnp.zeros(3, dtype=int)),
    )
    initialize_config = md_config.model_copy(update={"initialize_momenta": True})
    zero_particles, _ = md_state_from_particles_and_cell(
        particles,
        _cell(),
        initialize_config,
        key=None,
    )

    npt.assert_array_equal(
        zero_particles.data.momenta.to(AMU_A_PER_FS), jnp.zeros((3, 3))
    )

    key = jax.random.key(41)
    no_initialize_config = md_config.model_copy(update={"initialize_momenta": False})
    sampled_particles, _ = md_state_from_particles_and_cell(
        particles,
        _cell(),
        no_initialize_config,
        key=key,
    )
    masses = particles.data.masses
    standard_deviation = units.sqrt(
        masses * units.constants.k_B * md_config.temperature
    )
    raw_momenta = jax.random.normal(key, (3, 3)) * standard_deviation[:, None]
    expected_momenta = raw_momenta - masses[:, None] * (
        raw_momenta.sum(axis=0) / masses.sum()
    )

    testing.assert_allclose(
        sampled_particles.data.momenta,
        expected_momenta,
        MOMENTUM,
        rtol=1e-12,
        atol=1e-12,
    )
    testing.assert_allclose(
        sampled_particles.data.momenta.sum(axis=0),
        jnp.zeros(3),
        MOMENTUM,
        atol=1e-12,
    )


def test_builder_initial_zero_state_and_pytree_contract(
    md_config: MdParameters,
) -> None:
    """Zero-state fields, dtypes, shapes, and PyTree layout are preserved."""
    particles = _particles(
        Index((SystemId(4),), jnp.zeros(3, dtype=int)),
    )
    cell = _cell()

    md_particles, systems = md_state_from_particles_and_cell(
        particles,
        cell,
        md_config,
        key=None,
    )

    for field_name in (
        "positions",
        "masses",
        "atomic_numbers",
        "charges",
    ):
        actual = getattr(md_particles.data, field_name)
        expected = getattr(particles.data, field_name)
        assert actual.shape == expected.shape
        assert actual.dtype == expected.dtype
        jax.tree.map(npt.assert_array_equal, actual, expected)
    assert md_particles.data.labels.keys == particles.data.labels.keys
    assert md_particles.data.system.keys == particles.data.system.keys
    npt.assert_array_equal(
        md_particles.data.labels.value,
        particles.data.labels.value,
    )
    npt.assert_array_equal(
        md_particles.data.system.value,
        particles.data.system.value,
    )
    assert md_particles.data.position_gradients.shape == (3, 3)
    assert md_particles.data.position_gradients.dtype == particles.data.positions.dtype
    npt.assert_array_equal(
        md_particles.data.position_gradients.to(FORCE),
        jnp.zeros((3, 3)),
    )
    assert md_particles.data.momenta.shape == (3, 3)
    assert md_particles.data.momenta.dtype == jnp.zeros((3, 3)).dtype
    npt.assert_array_equal(
        md_particles.data.momenta.to(AMU_A_PER_FS), jnp.zeros((3, 3))
    )
    assert md_particles.data.exclusion.keys == tuple(ExclusionId(i) for i in range(3))
    npt.assert_array_equal(md_particles.data.exclusion.value, jnp.arange(3))

    assert systems.data.cell.vectors.shape == (1, 3, 3)
    assert systems.data.cell.vectors.dtype == cell.vectors.dtype
    npt.assert_array_equal(systems.data.cell.vectors[0].to(A), cell.vectors.to(A))
    gradient_leaves, gradient_structure = units.tree_flatten(
        systems.data.cell_gradients
    )
    cell_leaves, cell_structure = units.tree_flatten(systems.data.cell)
    assert gradient_structure == cell_structure
    for gradient_leaf, cell_leaf in zip(gradient_leaves, cell_leaves, strict=True):
        assert gradient_leaf.shape == cell_leaf.shape
        assert gradient_leaf.dtype == cell_leaf.dtype
        testing.assert_allclose(
            gradient_leaf, units.zeros_like(gradient_leaf), FORCE, rtol=0, atol=0
        )
    assert systems.data.cell_momentum.shape == (1, 3, 3)
    assert systems.data.cell_momentum.dtype == jnp.zeros((1, 3, 3)).dtype
    npt.assert_array_equal(
        systems.data.cell_momentum.to(AMU_A_PER_FS), jnp.zeros((1, 3, 3))
    )
    assert systems.data.potential_energy.shape == (1,)
    assert systems.data.potential_energy.dtype == jnp.array([0.0]).dtype
    npt.assert_array_equal(systems.data.potential_energy.to(EV), jnp.array([0.0]))

    particle_leaves, particle_structure = units.tree_flatten(md_particles.data)
    system_leaves, system_structure = units.tree_flatten(systems.data)
    assert len(particle_leaves) == 9
    assert len(system_leaves) == 7
    assert (
        type(jax.tree_util.tree_unflatten(particle_structure, particle_leaves))
        is MDParticles
    )
    assert (
        type(jax.tree_util.tree_unflatten(system_structure, system_leaves)) is MDSystems
    )


@pytest.mark.parametrize(
    ("integrator", "expected_type"),
    [
        ("verlet", VerletParams),
        ("baoab_langevin", BAOABLangevinParams),
        ("csvr", CSVRParams),
        ("csvr_npt", CSVRNPTParams),
        ("csvr_npt_euler", CSVRNPTParams),
        ("baoab_npt_langevin", BAOABNPTLangevinParams),
    ],
)
def test_integrator_parameters_and_unit_conversions(
    md_config: MdParameters,
    integrator: str,
    expected_type: type[object],
) -> None:
    """Integrator parameters and unit conversions match for every base integrator."""
    config = md_config.model_copy(update={"integrator": integrator})
    particles = _particles(
        Index((SystemId(4),), jnp.zeros(3, dtype=int)),
    )

    _, systems = md_state_from_particles_and_cell(particles, _cell(), config)
    params = systems.data.integrator_params

    assert type(params) is expected_type
    testing.assert_allclose(params.time_step, config.time_step[None], T0, rtol=1e-12)
    match params:
        case VerletParams():
            pass
        case BAOABLangevinParams():
            testing.assert_allclose(params.temperature, config.temperature[None], u.K)
            testing.assert_allclose(
                params.friction_coefficient,
                config.friction_coefficient[None],
                1 / T0,
                rtol=1e-12,
            )
        case CSVRParams():
            testing.assert_allclose(params.temperature, config.temperature[None], u.K)
            testing.assert_allclose(
                params.thermostat_time_constant,
                config.thermostat_time_constant[None],
                T0,
                rtol=1e-12,
            )
        case CSVRNPTParams():
            testing.assert_allclose(params.temperature, config.temperature[None], u.K)
            testing.assert_allclose(
                params.thermostat_time_constant,
                config.thermostat_time_constant[None],
                T0,
                rtol=1e-12,
            )
            testing.assert_allclose(
                params.target_pressure,
                config.target_pressure[None],
                PRESSURE,
                rtol=1e-12,
            )
            testing.assert_allclose(
                params.pressure_coupling_time,
                config.pressure_coupling_time[None],
                T0,
                rtol=1e-12,
            )
            testing.assert_allclose(
                params.compressibility,
                config.compressibility[None],
                A**3 / EV,
                rtol=1e-12,
            )
            npt.assert_allclose(
                params.minimum_scale_factor,
                [config.minimum_scale_factor],
                rtol=1e-12,
            )
        case BAOABNPTLangevinParams():
            testing.assert_allclose(params.temperature, config.temperature[None], u.K)
            gamma = config.friction_coefficient
            tau_p = config.pressure_coupling_time
            compressibility = config.compressibility
            testing.assert_allclose(
                params.friction_coefficient,
                gamma[None],
                1 / T0,
                rtol=1e-12,
            )
            testing.assert_allclose(
                params.target_pressure,
                config.target_pressure[None],
                PRESSURE,
                rtol=1e-12,
            )
            testing.assert_allclose(
                params.pressure_coupling_time,
                tau_p[None],
                T0,
                rtol=1e-12,
            )
            testing.assert_allclose(
                params.compressibility,
                compressibility[None],
                A**3 / EV,
                rtol=1e-12,
            )
            cell_vectors = systems.data.cell.vectors
            volume = units.absolute(units.det(cell_vectors))[0]
            diagonal = cell_vectors[0].diagonal()
            per_column = (
                3.0
                * volume
                * (tau_p / (2.0 * jnp.pi)) ** 2
                / (compressibility * diagonal**2)
            )
            expected_mass = units.apply(
                jnp.tril,
                units.apply(jnp.broadcast_to, per_column[None, None, :], (1, 3, 3)),
            )
            expected_friction = units.apply(jnp.tril, units.full((1, 3, 3), gamma))
            testing.assert_allclose(
                params.barostat_mass,
                expected_mass,
                AMU,
                rtol=1e-12,
            )
            testing.assert_allclose(
                params.barostat_friction,
                expected_friction,
                1 / T0,
                rtol=1e-12,
            )
        case _:
            pytest.fail(f"Unexpected integrator parameters: {type(params).__name__}")


class TestChargeAndSpinMetadata:
    """Per-system total_charge and spin_multiplicity flow from ASE and builders."""

    def test_defaults_ase_info_overrides_and_union(
        self, md_config: MdParameters
    ) -> None:
        atoms = ase.Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]], cell=[10, 10, 10])

        p0, s0 = md_state_from_ase(atoms, md_config)
        npt.assert_array_equal(s0.data.total_charge, [0])
        npt.assert_array_equal(s0.data.spin_multiplicity, [UNSPECIFIED_SPIN])

        atoms.info.update(charge=-1, spin=2)
        p1, s1 = md_state_from_ase(atoms, md_config)
        npt.assert_array_equal(s1.data.total_charge, [-1])
        npt.assert_array_equal(s1.data.spin_multiplicity, [2])

        _, s_override = md_state_from_ase(atoms, md_config, total_charge=3)
        npt.assert_array_equal(s_override.data.total_charge, [3])
        npt.assert_array_equal(s_override.data.spin_multiplicity, [2])

        _, combined = Table.union([p0, p1], [s0, s1])
        npt.assert_array_equal(combined.data.total_charge, [0, -1])
        npt.assert_array_equal(combined.data.spin_multiplicity, [UNSPECIFIED_SPIN, 2])

    def test_validation_rejects_bad_dtype_shape_and_spin(self) -> None:
        from kups.application.utils.particles import charge_and_spin

        with pytest.raises(TypeError, match="integer"):
            charge_and_spin(1, total_charge=1.5)
        with pytest.raises(TypeError, match="integer"):
            charge_and_spin(1, spin_multiplicity=True)
        with pytest.raises(TypeError, match="integer"):
            charge_and_spin(2, spin_multiplicity=[None, True])
        with pytest.raises(ValueError, match="non-negative"):
            charge_and_spin(2, spin_multiplicity=[None, -1])
        with pytest.raises(ValueError, match="shape"):
            charge_and_spin(1, total_charge=jnp.array([0, 1]))
        with pytest.raises(ValueError, match="non-negative"):
            charge_and_spin(1, spin_multiplicity=-1)
        # FAIRChem non-molecular tasks (e.g. omat) set atoms.info["spin"] = 0.
        _, zero_spin = charge_and_spin(1, spin_multiplicity=0)
        npt.assert_array_equal(zero_spin, [0])
