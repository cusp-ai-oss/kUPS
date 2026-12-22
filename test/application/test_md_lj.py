# Copyright 2024-2026 Cusp AI
# SPDX-License-Identifier: Apache-2.0

"""End-to-end smoke test for the Lennard-Jones MD entry point."""

import dataclasses
import tempfile

import ase.build
import ase.io
import h5py
import jax
import jax.numpy as jnp
import numpy as np
import numpy.testing as npt
import pydantic
import pytest
from ase.calculators.lj import LennardJones

from kups.application.md.analysis import analyze_md_file
from kups.application.md.data import MdParameters, MdRunConfig, MdState
from kups.application.simulations import md
from kups.application.simulations.md import Config, run
from kups.application.simulations.potentials import LjPotentialConfig
from kups.application.utils.propagate import make_cycle_function
from kups.core import units
from kups.core.neighborlist import SkinList
from kups.core.propagator import LoopPropagator, Propagator, propagate_and_fix
from kups.core.units import catalog as u
from kups.core.units import testing
from test.units import AMU, EV, FORCE, A


def _ar_cif(rattle: float = 0.0, cubic: bool = False) -> str:
    """Write a small fcc-argon supercell (32 atoms, ~10.6 Å cube) as a P1 CIF.

    Labels are kept uniform (``Ar``) so they match the LJ parameter table;
    ASE's CIF writer would otherwise uniquify them to ``Ar1``, ``Ar2``, ...
    """
    atoms = ase.build.bulk("Ar", "fcc", a=5.3, cubic=cubic) * (2, 2, 2)
    if rattle:
        atoms.rattle(rattle, seed=1)
    a, b, c, al, be, ga = atoms.cell.cellpar()
    rows = "\n".join(
        f"Ar Ar {x:.6f} {y:.6f} {z:.6f}" for x, y, z in atoms.get_scaled_positions()
    )
    cif = f"""data_ar
_cell_length_a {a:.6f}
_cell_length_b {b:.6f}
_cell_length_c {c:.6f}
_cell_angle_alpha {al:.6f}
_cell_angle_beta {be:.6f}
_cell_angle_gamma {ga:.6f}
_symmetry_space_group_name_H-M 'P 1'
_symmetry_Int_Tables_number 1
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
{rows}
"""
    f = tempfile.NamedTemporaryFile(suffix=".cif", delete=False, mode="w")
    f.write(cif)
    f.close()
    return f.name


def _tmp_h5() -> str:
    f = tempfile.NamedTemporaryFile(suffix=".h5", delete=False)
    f.close()
    return f.name


def _config(
    out_file: str, inp_file: str, num_steps: int = 5, block_size: int = 1
) -> Config:
    return Config(
        run=MdRunConfig(
            out_file=out_file,
            num_steps=num_steps,
            num_warmup_steps=0,
            block_size=block_size,
            seed=42,
        ),
        md=MdParameters(
            temperature="100 K",
            time_step="2 fs",
            friction_coefficient="1 1/fs",
            thermostat_time_constant="100 fs",
            target_pressure="1 Pa",
            pressure_coupling_time="1.0e10 fs",
            compressibility="4.5e-5 1/Pa",
            minimum_scale_factor=1.0,
            integrator="baoab_langevin",
            initialize_momenta=True,
        ),
        potential=LjPotentialConfig(
            cutoff="5 angstrom",
            parameters={"Ar": ("3.405 angstrom", "0.010326 eV")},
            mixing_rule="lorentz_berthelot",
        ),
        inp_files=(inp_file,),
    )


class TestRun:
    """A short NVT MD run writes an HDF5 file the analyzer can read."""

    @pytest.fixture(scope="class")
    def out_file(self) -> str:
        out = _tmp_h5()
        run(_config(out, _ar_cif()))
        return out

    def test_analyzer_reads_back_physical_outputs(self, out_file: str) -> None:
        results = analyze_md_file(out_file, n_blocks=2)
        assert len(results) == 1
        result = next(iter(results.values()))
        assert jnp.isfinite(result.total_energy.mean.to(EV)).all().item()
        kelvin = result.temperature.mean.to(u.K)
        assert jnp.isfinite(kelvin).all().item()
        assert (kelvin >= 0.0).all().item()


def _logged_arrays(block_size: int) -> dict[str, np.ndarray]:
    """Run 11 thermostatted steps; return every numeric dataset of the output file."""
    config = _config(_tmp_h5(), _ar_cif(rattle=0.05), 11, block_size)
    run(config)
    arrays: dict[str, np.ndarray] = {}

    def collect(name: str, item: h5py.Group | h5py.Dataset) -> None:
        if isinstance(item, h5py.Dataset) and item.dtype.kind in "biuf":
            arrays[name] = item[...]

    with h5py.File(config.run.out_file) as file:
        file.visititems(collect)
    return arrays


@pytest.mark.parametrize("block_size", [7, 100])
def test_output_does_not_depend_on_block_size(block_size: int) -> None:
    """Whole blocks and a trailing partial block write what single steps write."""
    expected, actual = _logged_arrays(1), _logged_arrays(block_size)
    assert actual.keys() == expected.keys()
    for name, array in expected.items():
        if np.issubdtype(array.dtype, np.floating):
            # A block is compiled as one program, so floats may differ by rounding.
            npt.assert_allclose(
                actual[name], array, rtol=1e-12, atol=1e-12, err_msg=name
            )
        else:
            npt.assert_array_equal(actual[name], array, err_msg=name)
    assert max(len(array) for array in expected.values() if array.ndim) == 11


def test_replicas_get_independent_momenta(monkeypatch: pytest.MonkeyPatch) -> None:
    """The same input file passed twice must not start with identical momenta."""
    captured = {}
    monkeypatch.setattr(
        md, "run_md", lambda key, propagator, state, config: captured.update(s=state)
    )
    inp = _ar_cif()
    run(_config(_tmp_h5(), inp).model_copy(update={"inp_files": (inp, inp)}))
    first, second = np.split(np.asarray(captured["s"].particles.data.momenta.value), 2)
    assert not np.allclose(first, second)


def _propagator_and_state(
    monkeypatch: pytest.MonkeyPatch, skin: float = 1.0
) -> tuple[Propagator[MdState], MdState]:
    """What ``run`` hands to ``run_md`` for hot, rattled argon under NVE."""
    captured = {}
    monkeypatch.setattr(
        md,
        "run_md",
        lambda key, propagator, state, config: captured.update(p=propagator, s=state),
    )
    config = _config(_tmp_h5(), _ar_cif(rattle=0.1, cubic=True))
    hot = {
        "integrator": "verlet",
        "temperature": 300.0 * u.K,
        "skin": skin * u.angstrom,
    }
    short = {"cutoff": 4.0 * u.angstrom}
    run(
        config.model_copy(
            update={
                "md": config.md.model_copy(update=hot),
                "potential": config.potential.model_copy(update=short),
            }
        )
    )
    return captured["p"], captured["s"]


def test_skin_does_not_change_the_trajectory(monkeypatch: pytest.MonkeyPatch) -> None:
    """A list kept over many steps gives the positions of one built at every step."""
    finals = []
    for skin in (0.0, 1.0):
        propagator, state = _propagator_and_state(monkeypatch, skin)
        built_at = np.asarray(state.skin_list.reference.positions.to(u.angstrom))
        cycle = make_cycle_function(LoopPropagator(propagator, 50))
        for key in jax.random.split(jax.random.key(0), 4):
            state = propagate_and_fix(cycle, key, state)
        finals.append(np.asarray(state.particles.data.positions.to(u.angstrom)))
        reference = np.asarray(state.skin_list.reference.positions.to(u.angstrom))
        assert np.abs(reference - built_at).max() > 0, "the list was never built again"
    assert np.abs(finals[1] - reference).max() > 0, "the list was built at every step"
    np.testing.assert_allclose(finals[1], finals[0], rtol=1e-9, atol=1e-9)


def test_negative_skin_is_rejected() -> None:
    """A negative skin would list fewer pairs than the cutoff needs."""
    md = _config(_tmp_h5(), "unused").md
    with pytest.raises(pydantic.ValidationError, match="skin"):
        MdParameters(**{**md.model_dump(), "skin": "-0.5 angstrom"})


def test_step_repairs_a_skin_list_too_small_to_rebuild(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A rebuild that outgrows its capacities fails the step, which is then redone."""
    propagator, state = _propagator_and_state(monkeypatch)
    cycle = make_cycle_function(propagator)
    key = jax.random.key(0)
    # A list of the same particles three times as far apart holds few pairs.
    dilute = SkinList.create(
        state.particles.map_data(
            lambda p: dataclasses.replace(p, positions=3.0 * p.positions)
        ),
        state.systems.map_data(lambda s: dataclasses.replace(s, cell=s.cell * 3.0)),
        state.skin_list.cutoffs,
        state.skin_list.skin,
    )
    assert dilute.parameters.avg_edges < state.skin_list.parameters.avg_edges
    small = dataclasses.replace(jax.tree.map(jnp.copy, state), skin_list=dilute)
    failed = cycle(key, jax.tree.map(jnp.copy, small))
    assert failed.failed_assertions
    np.testing.assert_array_equal(
        failed.value.particles.data.positions.to(u.angstrom),
        state.particles.data.positions.to(u.angstrom),
    )
    expected = propagate_and_fix(cycle, key, jax.tree.map(jnp.copy, state))
    repaired = propagate_and_fix(cycle, key, small)
    assert repaired.skin_list.parameters.avg_edges > dilute.parameters.avg_edges
    np.testing.assert_allclose(
        repaired.particles.data.positions.to(u.angstrom),
        expected.particles.data.positions.to(u.angstrom),
        rtol=1e-12,
    )


def test_first_step_uses_initial_forces(monkeypatch: pytest.MonkeyPatch) -> None:
    """The first Verlet step of two rattled systems kicks with the forces of the
    input positions, as ASE's Lennard-Jones computes them."""
    captured = {}
    run_md = md.run_md
    monkeypatch.setattr(md, "run_md", lambda *args: captured.update(s=run_md(*args)))
    inp_files = (_ar_cif(rattle=0.1), _ar_cif(rattle=0.2))
    config = _config(_tmp_h5(), inp_files[0])
    config = config.model_copy(
        update={
            "run": config.run.model_copy(update={"num_steps": 1}),
            "md": config.md.model_copy(
                update={"integrator": "verlet", "initialize_momenta": False}
            ),
            "inp_files": inp_files,
        }
    )
    run(config)
    state = captured["s"]
    time_step = config.md.time_step
    positions, momenta = [], []
    for path in inp_files:
        atoms = ase.io.read(path)
        atoms.calc = LennardJones(sigma=3.405, epsilon=0.010326, rc=5.0)  # _config
        forces, masses = atoms.get_forces() * FORCE, atoms.get_masses()[:, None] * AMU
        atoms.positions += (forces / masses * time_step**2 / 2).to(A)
        positions.append(atoms.positions)
        momenta.append((forces + atoms.get_forces() * FORCE) * time_step / 2)
    cells = state.systems.map_data(lambda s: s.cell)[state.particles.data.system]
    delta = state.particles.data.positions - np.concatenate(positions) * A
    assert np.abs(cells.wrap(delta).to(A)).max() < 1e-10
    testing.assert_allclose(
        state.particles.data.momenta,
        units.concatenate(momenta),
        FORCE * u.fs,
        rtol=0,
        atol=1e-10,
    )


def test_seed_zero_is_a_fixed_seed(monkeypatch: pytest.MonkeyPatch) -> None:
    """``seed: 0`` seeds the run with 0, not with the clock."""

    def stop_at_key(seed: int) -> None:
        raise RuntimeError(f"seed {seed}")

    monkeypatch.setattr(jax.random, "key", stop_at_key)
    config = _config(_tmp_h5(), _ar_cif())
    seeded = config.run.model_copy(update={"seed": 0})
    with pytest.raises(RuntimeError, match="^seed 0$"):
        run(config.model_copy(update={"run": seeded}))
