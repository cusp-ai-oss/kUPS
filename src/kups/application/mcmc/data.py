# Copyright 2024-2026 Cusp AI
# SPDX-License-Identifier: Apache-2.0

"""Reusable data types and configuration for rigid-body MCMC simulations."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Any, NamedTuple, override

import ase
import ase.data
import ase.io
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from pydantic import BaseModel, Field, model_validator

from kups.application.utils.data import Scalar
from kups.application.utils.particles import Particles, particles_from_ase
from kups.core import units
from kups.core.cell import (
    AnyPeriodicity,
    Cell,
    is_3d_periodic,
    make_supercell,
    zero_gradient_cell,
)
from kups.core.data import Index, Table, WithCache
from kups.core.data.buffered import Buffered
from kups.core.data.index import SupportsSorting
from kups.core.lens import bind, lens
from kups.core.neighborlist import UniversalNeighborlistParameters
from kups.core.parameter_scheduler import ParameterSchedulerState
from kups.core.potential import EMPTY, EmptyType, PotentialOut
from kups.core.typing import (
    DTypeLike,
    ExclusionId,
    GroupId,
    HasAtomicNumbers,
    InclusionId,
    Label,
    MotifId,
    MotifParticleId,
    ParticleId,
    SystemId,
)
from kups.core.units import catalog as u
from kups.core.utils.jax import dataclass, field, jit, key_chain, tree_map
from kups.core.utils.kahan import KahanSummand
from kups.core.utils.quaternion import Quaternion
from kups.mcmc.fugacity import peng_robinson_log_fugacity
from kups.potential.classical.blocking import BlockingSpheresParameters
from kups.potential.classical.ewald import EwaldCache, EwaldParameters
from kups.potential.classical.ewald.parameters import SquaredChargePerLength
from kups.potential.classical.lennard_jones import (
    GlobalTailCorrectedLennardJonesParameters,
)


class AdsorbateConfig(BaseModel):
    """Configuration for a single adsorbate species.

    Thermodynamic parameters feed Peng-Robinson EOS for fugacity calculation.
    Molecular geometry is defined by ``positions`` and ``symbols``; charges,
    masses, and atomic numbers are auto-derived from ASE if omitted.
    """

    critical_temperature: Annotated[units.Temperature, Scalar]
    """Critical temperature for Peng-Robinson EOS."""
    critical_pressure: Annotated[units.Pressure, Scalar]
    """Critical pressure for Peng-Robinson EOS."""
    acentric_factor: float
    """Acentric factor (dimensionless)."""
    positions: units.Length
    """Atom positions within the molecule, relative to its centre of mass."""
    symbols: tuple[str, ...]
    """Element symbols for each atom in the molecule."""
    # pyrefly: ignore[bad-assignment]
    charges: units.Charge = None
    """Partial charges on each atom. Defaults to zeros."""
    # pyrefly: ignore[bad-assignment]
    masses: units.Mass = None
    """Atomic masses. Derived from ``atomic_numbers`` via ASE if omitted; an
    atomic number of 0 yields a massless virtual site."""
    atomic_numbers: tuple[int, ...] = ()
    """Atomic numbers (0 for virtual sites). Derived from symbols via ASE if
    omitted; underscore suffixes are ignored (``O_co2`` resolves as ``O``)."""

    @model_validator(mode="before")
    @classmethod
    # pyrefly: ignore[implicit-any-type-argument]
    def _fill_defaults_from_ase(cls, data: dict) -> dict:
        """Derive charges, atomic numbers, and masses from symbols when absent.

        Masses derive from ``atomic_numbers``; an explicit atomic number of 0
        marks a massless virtual site. Symbols that ASE cannot resolve
        (united-atom pseudo-symbols like ``CH4``, virtual sites like ``Mw``)
        make the derivation ambiguous, so such configs must set
        ``atomic_numbers`` (0 for virtual sites) or ``masses`` explicitly.
        """
        symbols = data.get("symbols", ())
        if data.get("charges") is None:
            data["charges"] = jnp.zeros(len(symbols)) * u.e
        explicit_numbers = bool(data.get("atomic_numbers"))
        if not explicit_numbers:
            data["atomic_numbers"] = tuple(
                ase.data.atomic_numbers.get(s.split("_")[0], 0) for s in symbols
            )
        if data.get("masses") is None:
            zs = data["atomic_numbers"]
            if not explicit_numbers and any(z == 0 for z in zs):
                unknown = [s for s, z in zip(symbols, zs, strict=True) if z == 0]
                raise ValueError(
                    f"Cannot derive masses for unrecognised symbols {unknown!r} "
                    "(ASE doesn't know these — typical for united-atom "
                    "pseudo-symbols like CH4/CH3 or virtual sites like "
                    "Mw/M_n2). Set `atomic_numbers` (0 for massless virtual "
                    "sites) or `masses` explicitly."
                )
            data["masses"] = (
                jnp.asarray(
                    [float(ase.data.atomic_masses[z]) if z > 0 else 0.0 for z in zs]
                )
                * u.amu
            )
        return data

    @model_validator(mode="after")
    def _check_per_atom_shapes(self) -> AdsorbateConfig:
        """Reject per-atom fields whose shape does not match ``symbols``."""
        n = len(self.symbols)
        for name, got, want in (
            ("positions", self.positions.shape, (n, 3)),
            ("charges", self.charges.shape, (n,)),
            ("masses", self.masses.shape, (n,)),
            ("atomic_numbers", (len(self.atomic_numbers),), (n,)),
        ):
            if got != want:
                raise ValueError(
                    f"`{name}` has shape {got}, expected {want} (one per symbol)"
                )
        return self

    @property
    def as_particles(self) -> Table[MotifParticleId, MotifParticles]:
        """Convert this adsorbate config into indexed particles with motif data."""
        n = len(self.symbols)
        # Copies keep the config's arrays alive when a run donates its state.
        return Table.arange(
            MotifParticles(
                positions=self.positions.copy(),
                masses=self.masses.copy(),
                atomic_numbers=jnp.asarray(self.atomic_numbers),
                charges=self.charges.copy(),
                labels=Index.new(list(map(Label, self.symbols))),
                motif=Index.integer(
                    jnp.zeros(n, dtype=int),
                    label=MotifId,
                    max_count=len(self.positions),
                ),
            ),
            label=MotifParticleId,
        )


class BlockingSphereConfig(BaseModel):
    """Configuration for a blocking sphere to prevent adsorbate placement in certain regions."""

    center: units.Length
    """Center of the blocking sphere in Cartesian coordinates, shape ``(3,)``."""
    radius: Annotated[units.Length, Scalar]
    """Radius of the blocking sphere."""

    @model_validator(mode="after")
    def _check_center(self) -> BlockingSphereConfig:
        """Reject a center that is not a single 3D point."""
        if self.center.shape != (3,):
            raise ValueError(f"`center` has shape {self.center.shape}, expected (3,)")
        return self


class HostConfig(BaseModel):
    """Configuration for a single host framework (e.g. zeolite, MOF).

    Each host gets its own system with unit cell, thermodynamic conditions,
    and optional initial adsorbate placement.
    """

    cif_file: str
    """Path to the host structure CIF file."""
    pressure: Annotated[units.Pressure, Scalar]
    """System pressure."""
    temperature: Annotated[units.Temperature, Scalar]
    """System temperature."""
    init_adsorbates: tuple[int, ...] = (0,)
    """Number of initial adsorbates per species to randomly insert."""
    adsorbate_composition: tuple[float, ...] = (1.0,)
    """Mole fractions for each adsorbate component (must sum to 1)."""
    adsorbate_interaction: tuple[tuple[float, ...], ...] = ((0.0,),)
    """Binary interaction parameters k_ij (n_ads x n_ads)."""
    cell_replication: int | tuple[int, int, int] | None = None
    """(nx, ny, nz) replication of the unit cell. Auto-computed if None."""
    blocking_spheres: tuple[tuple[BlockingSphereConfig, ...], ...] = ((),)
    """Blocking spheres preventing adsorbate placement in selected regions. Outer
    tuple is indexed per adsorbate species; each inner tuple lists spheres for that
    species and may have variable length."""


class RunConfig(BaseModel):
    """Run configuration for MCMC simulation."""

    out_file: str | Path
    """Path to the output HDF5 file."""
    num_cycles: int
    """Number of production cycles."""
    num_warmup_cycles: int
    """Number of warmup cycles (not written to output)."""
    min_cycle_length: int
    cycles_per_call: int = Field(default=8, ge=1)
    """Consecutive cycles per compiled call; every cycle is still saved."""
    translation_prob: float = 1 / 6
    rotation_prob: float = 1 / 6
    reinsertion_prob: float = 1 / 6
    exchange_prob: float = 1 / 2
    """Ordered move sequence for the palindrome propagator."""
    seed: int | None = None
    """Random seed. ``None`` uses a time-based seed."""


class StressResult(NamedTuple):
    """Decomposed stress tensor with potential, tail correction, and ideal gas components."""

    potential: units.Pressure
    tail_correction: units.Pressure
    ideal_gas: units.Pressure


@dataclass
class MotifParticles:
    """Template particle data for an adsorbate motif (molecule template).

    Stores the reference geometry, atomic properties, and species assignment
    for each atom in an adsorbate molecule. Used as a lookup table during
    exchange moves to populate new particle data.

    Attributes:
        positions: Reference atom positions relative to COM, shape ``(n_atoms, 3)``.
        masses: Atomic masses, shape ``(n_atoms,)``.
        atomic_numbers: Atomic numbers, shape ``(n_atoms,)``.
        charges: Partial charges, shape ``(n_atoms,)``.
        labels: Per-atom string labels.
        motif: Index mapping atoms to their species (MotifId).
    """

    positions: units.Length
    masses: units.Mass
    atomic_numbers: Array
    charges: units.Charge
    labels: Index[Label]
    motif: Index[MotifId]


@dataclass
class MCMCParticles(Particles):
    """Particle state for rigid-body MCMC with group membership.

    Attributes:
        group: Index mapping each particle to its molecular group.
        motif: Index mapping each particle to its template atom in the motif
            table.
        position_gradients: Energy gradient w.r.t. positions, shape
            ``(n_particles, 3)``; zeros unless filled by a stress evaluation.
    """

    group: Index[GroupId]
    motif: Index[MotifParticleId]
    # pyrefly: ignore[bad-assignment]
    position_gradients: units.Force = field(default=None)

    def __post_init__(self) -> None:
        if self.position_gradients is None:
            object.__setattr__(
                self,
                "position_gradients",
                units.zeros(
                    self.positions.shape, u.eV / u.angstrom, dtype=self.positions.dtype
                ),
            )

    @property
    @override
    def inclusion(self) -> Index[InclusionId]:
        """Inclusion index derived from the system index."""
        return self.system.to_cls(InclusionId)

    @property
    def exclusion(self) -> Index[ExclusionId]:
        """Exclusion index derived from the group index."""
        return self.group.to_cls(ExclusionId)

    def guest_only(self) -> MCMCParticles:
        # Buffered sanitizes the the data to only include particles with valid group membership.
        return Buffered.arange(self, view=lambda x: x.group).data


@dataclass
class MCMCGroup:
    """Molecular group state for rigid-body MCMC.

    Attributes:
        system: Index mapping each group to its parent system.
        motif: Index mapping each group to its adsorbate species.
    """

    system: Index[SystemId]
    motif: Index[MotifId]

    @property
    def labels(self) -> Index[Label]:
        """Group labels derived from motif index."""
        return self.motif.to_cls(lambda m: Label(str(m)))


@dataclass
class MCMCSystems:
    """Per-system thermodynamic state for MCMC simulations.

    Attributes:
        cell: Cell geometry, batched shape ``(n_systems,)``.
        temperature: Temperature, shape ``(n_systems,)``.
        potential_energy: Total potential energy per system as a compensated
            accumulator, each entry of shape ``(n_systems,)``. Monte Carlo folds
            per-move energy changes into it, so the compensation keeps changes
            far below ``ulp`` of the total from being lost.
        log_fugacity: Fugacity per species in the log domain, shape ``(n_systems, n_species)``.
        cell_gradients: Energy gradients w.r.t. the cell, defaults to zeros.
    """

    cell: Cell[Any]
    temperature: units.Temperature
    potential_energy: KahanSummand[units.Energy]
    log_fugacity: units.Log[units.PressureUnit]
    # pyrefly: ignore[bad-assignment]
    cell_gradients: Cell[Any] = field(default=None)

    def __post_init__(self) -> None:
        if self.cell_gradients is None:
            object.__setattr__(self, "cell_gradients", zero_gradient_cell(self.cell))

    @property
    def log_activity(self) -> units.Log[units.NumberDensityUnit]:
        """Activity ``fugacity / kT`` in the log domain, shape ``(n_systems, n_species)``.

        A pressure over an energy is a number density; the logs are measured
        against ``1/Å³``.
        """
        kT = units.constants.k_B * self.temperature
        ref = 1 / u.angstrom**3
        return units.Log(
            self.log_fugacity.log
            + jnp.log(self.log_fugacity.ref / (kT * ref))[:, None],
            ref,
        )


def _make_molecule(
    motifs: Table[MotifParticleId, MotifParticles],
    species_idx: Index[MotifId],
    cell: Cell[AnyPeriodicity],
    key: Array,
) -> tuple[Table[ParticleId, MCMCParticles], Table[GroupId, MCMCGroup]]:
    """Place one adsorbate molecule at a random position within the unit cell.

    Samples a uniform centre-of-mass position in fractional coordinates,
    then offsets the motif template positions by the Cartesian COM.

    Args:
        motifs: Concatenated motif particle templates for all species.
        species_idx: Index selecting which adsorbate species to place.
        cell: Unit cell defining the simulation box.
        key: JAX PRNG key for random placement.

    Returns:
        Tuple of ``(particles, group)`` for the new molecule.
    """
    chain = key_chain(key)
    motif_index = Index(motifs.keys, motifs.data.motif.where_flat(species_idx))
    com = jax.random.uniform(next(chain), (3,), minval=-0.5, maxval=0.5) @ cell.vectors
    rot = Quaternion.random(next(chain))
    tpl = motifs[motif_index]
    n_a = len(tpl.positions)

    def rotate(p: Array) -> Array:
        return p @ rot

    particles = Table.arange(
        MCMCParticles(
            positions=units.apply(rotate, tpl.positions) + com[None, :],
            masses=tpl.masses,
            atomic_numbers=tpl.atomic_numbers,
            charges=tpl.charges,
            labels=tpl.labels,
            system=Index.zeros(n_a, label=SystemId),
            group=Index.zeros(n_a, label=GroupId, max_count=n_a),
            motif=motif_index,
        ),
        label=ParticleId,
    )
    group = Table.arange(
        MCMCGroup(Index.zeros(1, label=SystemId), species_idx), label=GroupId
    )
    return particles, group


@jit(static_argnames="replication")
def _replicate_host[C: Cell[Any]](
    cell: C, replication: int | tuple[int, int, int], particles: Particles
) -> tuple[C, Particles]:
    """Wrap host atoms into the cell and tile it into a supercell."""
    pos_lens = lens(lambda x: x.positions, cls=Particles)
    particles = pos_lens.apply(particles, cell.wrap)
    return make_supercell(cell, replication, particles, pos_lens)


@dataclass
class PreparedSystem:
    r"""One fully prepared system — host, motifs, reservoir — awaiting adsorbate placement.

    Holds everything that does not depend on the number of adsorbates placed
    in a particular macrostate: the parsed host framework, its supercell, the
    combined adsorbate motif templates, and the reservoir log-fugacity. Callers
    that need to build multiple single-system states for the same host (e.g.
    the flat-histogram ``mcmc_nvtw`` entry point that fans out over
    macrostates $N = 0, \ldots, N_{\max}$) pay the CIF parse and
    Peng--Robinson evaluation exactly once.

    Attributes:
        motifs: Concatenated motif templates for all adsorbate species.
        cell: Simulation cell after optional supercell replication.
        host_particles: Per-atom host data with sentinel system/group indices
            (``system=Index.zeros(n_host)``).
        host_groups: Empty group table (host atoms belong to no group).
        log_fugacity: Per-species fugacity at the host's $(T, P)$ in the log
            domain, shape ``(n_species,)``.
        temperature: Host temperature, scalar.
    """

    motifs: Table[MotifParticleId, MotifParticles]
    cell: Cell[AnyPeriodicity]
    host_particles: Table[ParticleId, MCMCParticles]
    host_groups: Table[GroupId, MCMCGroup]
    log_fugacity: units.Log[units.PressureUnit]
    temperature: units.Temperature


def prepare_system(
    host: HostConfig,
    adsorbates: tuple[AdsorbateConfig, ...],
) -> PreparedSystem:
    """Perform the expensive per-host work once: CIF parse, supercell, motifs, fugacity.

    Args:
        host: Host configuration (CIF path, temperature, pressure, supercell, ...).
        adsorbates: Adsorbate species configurations.

    Returns:
        A [PreparedSystem][kups.application.mcmc.data.PreparedSystem] bundle
        ready to be fed into
        [place_adsorbates][kups.application.mcmc.data.place_adsorbates] any
        number of times.
    """
    hp, cell, _ = particles_from_ase(host.cif_file)
    assert is_3d_periodic(cell), (
        "Only 3D periodic cells are supported for MCMC simulations"
    )
    p = hp.data
    n_host = len(hp.keys)
    if host.cell_replication is not None:
        cell, p = _replicate_host(cell, replication=host.cell_replication, particles=p)
        n_host = len(p.positions)
    n_ads = len(adsorbates)

    # Build motifs: concatenate with a MotifId group to assign unique species indices
    ads_particles = [c.as_particles for c in adsorbates]
    motif_ids = [Table((MotifId(0),), jnp.zeros(1)) for _ in ads_particles]
    motifs, _ = Table.union(ads_particles, motif_ids)

    # Compute log fugacity via Peng-Robinson EOS
    crit_temps = units.stack([a.critical_temperature for a in adsorbates])
    crit_press = units.stack([a.critical_pressure for a in adsorbates])
    acentric = jnp.asarray([a.acentric_factor for a in adsorbates])
    result = peng_robinson_log_fugacity(
        host.pressure,
        host.temperature,
        crit_press,
        crit_temps,
        acentric,
        jnp.asarray(host.adsorbate_composition),
        jnp.asarray(host.adsorbate_interaction),
    )

    host_particles = Table.arange(
        MCMCParticles(
            positions=p.positions,
            masses=p.masses,
            atomic_numbers=p.atomic_numbers,
            charges=p.charges,
            labels=p.labels,
            system=Index.zeros(n_host, label=SystemId),
            group=Index.integer(jnp.zeros(n_host, dtype=int), n=0, label=GroupId),
            motif=Index.integer(
                jnp.zeros(n_host, dtype=int), n=0, label=MotifParticleId
            ),
        ),
        label=ParticleId,
    )
    host_groups = Table.arange(
        MCMCGroup(
            system=Index.zeros(0, label=SystemId),
            motif=Index.integer(jnp.full(0, n_ads, dtype=int), n=n_ads, label=MotifId),
        ),
        label=GroupId,
    )

    return PreparedSystem(
        motifs=motifs,
        cell=cell,
        host_particles=host_particles,
        host_groups=host_groups,
        log_fugacity=result.log_fugacity,
        temperature=host.temperature,
    )


def place_adsorbates(
    key: Array,
    prepared: PreparedSystem,
    init_adsorbates: tuple[int, ...],
) -> tuple[
    Table[ParticleId, MCMCParticles],
    Table[GroupId, MCMCGroup],
    Table[SystemId, MCMCSystems],
]:
    """Place ``init_adsorbates`` per species in a prepared host, yielding a single-system state.

    Args:
        key: JAX PRNG key for random adsorbate placement.
        prepared: Output of
            [prepare_system][kups.application.mcmc.data.prepare_system].
        init_adsorbates: Number of adsorbates to place per species.

    Returns:
        ``(particles, groups, system)`` for a single-system build. The caller
        is responsible for unioning multiple such triples into a batched state.
    """
    system = Table.arange(
        MCMCSystems(
            cell=prepared.cell[None],
            temperature=prepared.temperature[None],
            potential_energy=KahanSummand.init(jnp.zeros(1) * u.eV),
            log_fugacity=prepared.log_fugacity[None],
        ),
        label=SystemId,
    )

    ads_parts: list[Table[ParticleId, MCMCParticles]] = []
    ads_groups: list[Table[GroupId, MCMCGroup]] = []
    for motif_idx, n_init in enumerate(init_adsorbates):
        idx = Index.integer(np.array([motif_idx]), label=MotifId)
        for _ in range(n_init):
            key, subkey = jax.random.split(key)
            mol_p, mol_g = _make_molecule(prepared.motifs, idx, prepared.cell, subkey)
            ads_parts.append(mol_p)
            ads_groups.append(mol_g)

    particles, groups = Table.union(
        [prepared.host_particles, *ads_parts],
        [prepared.host_groups, *ads_groups],
    )
    # Store the maximum motif size
    particles = bind(
        particles, lambda x: (x.data.motif.keys, x.data.group.max_count)
    ).set((prepared.motifs.keys, prepared.motifs.data.motif.max_count))
    return particles, groups, system


def mcmc_state_from_config(
    key: Array,
    host: HostConfig,
    adsorbates: tuple[AdsorbateConfig, ...],
) -> tuple[
    Table[ParticleId, MCMCParticles],
    Table[GroupId, MCMCGroup],
    Table[SystemId, MCMCSystems],
    Table[MotifParticleId, MotifParticles],
]:
    """Build per-host MCMC state from ASE Atoms and adsorbate configs.

    Host atoms belong to no group. Initial adsorbates
    from ``host.init_adsorbates`` are placed randomly within the unit cell.
    Log fugacity is computed internally via Peng-Robinson EOS. Thin
    composition of [prepare_system][kups.application.mcmc.data.prepare_system]
    and [place_adsorbates][kups.application.mcmc.data.place_adsorbates].

    Args:
        key: JAX PRNG key for random adsorbate placement.
        host: Host configuration.
        adsorbates: Adsorbate species configurations.

    Returns:
        Tuple of ``(particles, groups, system, motifs)``.
    """
    prepared = prepare_system(host, adsorbates)
    particles, groups, system = place_adsorbates(key, prepared, host.init_adsorbates)
    return particles, groups, system, prepared.motifs


def _expected_count(activity: units.NumberDensity, free_volume: units.Volume) -> Array:
    """Ideal-gas occupancy of a free volume at a reservoir number density.

    Args:
        activity: Reservoir number density (``fugacity / kT``).
        free_volume: Volume available to the adsorbate.

    Returns:
        Expected motif count, dimensionless.
    """
    return activity * free_volume


@dataclass
class MCMCParameters:
    """Potential, neighbor-list and scheduler parameters derived from a batched state.

    Every MCMC entry point (rigid GCMC, Widom, flat-histogram NVT+W) needs the
    same derived quantities once its particle/group/system tables are unioned
    and buffered; :func:`assemble_mcmc_parameters` computes them and the entry
    point spreads them into its own state dataclass.

    Attributes:
        neighborlist_params: Sizing for the LJ/Ewald real-space neighbor list.
        blocking_spheres_neighborlist_params: Sizing for the blocking-sphere
            neighbor list (all-zero when no system defines spheres).
        lj_parameters: Lennard-Jones parameters with a zeroed energy cache.
        ewald_parameters: Ewald parameters with a zeroed reciprocal-space cache.
        blocking_spheres_parameters: Per-system blocking spheres, as passed in.
        translation_params: Translation step-width scheduler, upper-bounded by
            half the smallest perpendicular box length.
        rotation_params: Rotation step-width scheduler.
        reinsertion_params: Reinsertion step-width scheduler.
        exchange_params: Exchange (insertion/deletion) scheduler.
    """

    neighborlist_params: UniversalNeighborlistParameters
    blocking_spheres_neighborlist_params: UniversalNeighborlistParameters
    lj_parameters: WithCache[
        GlobalTailCorrectedLennardJonesParameters,
        KahanSummand[PotentialOut[EmptyType, EmptyType]],
    ]
    ewald_parameters: WithCache[EwaldParameters, EwaldCache[EmptyType, EmptyType]]
    blocking_spheres_parameters: BlockingSpheresParameters
    translation_params: Table[SystemId, ParameterSchedulerState[units.Length]]
    rotation_params: Table[SystemId, ParameterSchedulerState[Array]]
    reinsertion_params: Table[SystemId, ParameterSchedulerState[Array]]
    exchange_params: Table[SystemId, ParameterSchedulerState[Array]]


def assemble_mcmc_parameters(
    particles: Buffered[ParticleId, MCMCParticles],
    systems: Table[SystemId, MCMCSystems],
    lj_parameters: GlobalTailCorrectedLennardJonesParameters,
    blocking_spheres: BlockingSpheresParameters,
    *,
    ewald_epsilon_total: SquaredChargePerLength,
    ewald_real_cutoff: units.Length,
    buffer_particles_per_system: Table[SystemId, Array] | float,
    reciprocal_dtype: DTypeLike = jnp.float64,
) -> MCMCParameters:
    """Derive the potential, neighbor-list and scheduler parameters of a batched state.

    Args:
        particles: Buffered particle table of the assembled batch.
        systems: Per-system table (cell, temperature, fugacity).
        lj_parameters: Lennard-Jones parameters built from the run config.
        blocking_spheres: Per-system blocking spheres.
        ewald_epsilon_total: Target Ewald error tolerance.
        ewald_real_cutoff: Ewald real-space cutoff.
        buffer_particles_per_system: Buffer slots to add to each system's
            particle count when sizing neighbor lists, either per system or as
            a single value shared by all systems.
        reciprocal_dtype: Precision of Ewald structure-factor evaluations.

    Returns:
        The assembled :class:`MCMCParameters`.
    """
    n_sys = len(systems)
    ewald_parameters = EwaldParameters.make(
        particles,
        systems,
        epsilon_total=ewald_epsilon_total,
        real_cutoff=ewald_real_cutoff,
        reciprocal_dtype=reciprocal_dtype,
    )
    n_kvecs = ewald_parameters.reciprocal_lattice_shifts.data.shape[1]
    buffered_counts = particles.data.system.counts + buffer_particles_per_system
    neighborlist_params = UniversalNeighborlistParameters.estimate(
        buffered_counts,
        systems,
        tree_map(units.maximum, lj_parameters.cutoff, ewald_parameters.cutoff),
    )
    if blocking_spheres.radii.shape[0] > 0:
        # Systems without spheres have no radius to size from, so use the batch-wide max.
        max_radius = Table((SystemId(0),), blocking_spheres.radii.max(keepdims=True))
        blocking_nlist = UniversalNeighborlistParameters.estimate(
            buffered_counts,
            systems,
            Table.broadcast_to(max_radius, systems),
        )
    else:
        blocking_nlist = UniversalNeighborlistParameters(0, 0, 0, 0)
    min_half_box = units.min(systems.data.cell.perpendicular_lengths) / 2

    def scheduler() -> Table[SystemId, ParameterSchedulerState[Array]]:
        return Table.arange(
            ParameterSchedulerState.create(
                n_sys, initial_value=jnp.array(0.1), lower_bound=jnp.array(0.0)
            ),
            label=SystemId,
        )

    return MCMCParameters(
        neighborlist_params=neighborlist_params,
        blocking_spheres_neighborlist_params=blocking_nlist,
        lj_parameters=WithCache(
            lj_parameters,
            KahanSummand.init(
                PotentialOut(
                    Table.arange(units.zeros(n_sys, u.eV), label=SystemId),
                    EMPTY,
                    EMPTY,
                )
            ),
        ),
        ewald_parameters=WithCache(ewald_parameters, EwaldCache.make(n_sys, n_kvecs)),
        blocking_spheres_parameters=blocking_spheres,
        translation_params=Table.arange(
            ParameterSchedulerState.create(
                n_sys,
                initial_value=0.1 * u.angstrom,
                lower_bound=0.0 * u.angstrom,
                upper_bound=min_half_box,
            ),
            label=SystemId,
        ),
        rotation_params=scheduler(),
        reinsertion_params=scheduler(),
        exchange_params=scheduler(),
    )


@jit
def estimate_max_adsorbates(
    particles: Table[Any, MCMCParticles],
    motifs: Table[Any, MotifParticles],
    systems: Table[SystemId, MCMCSystems],
    max_enhancement: float = 1e4,
) -> Table[SystemId, Array]:
    """Estimate the maximum number of motifs that could be inserted per system.

    The estimate is ``saturation_capacity`` scaled by an approximate coverage.
    The saturation capacity is the free volume (cell volume minus the volume
    occupied by ``particles``) divided by the smallest motif's occupied volume,
    i.e. the fully-packed limit. The expected occupancy of an ideal gas at the
    system's reservoir activity, ``exp(log_activity) * free_volume``, is scaled
    by ``max_enhancement`` to bound the adsorption enrichment and clamped to the
    saturation capacity. The bound therefore tracks the simulated fugacity
    rather than always returning the fully-packed count.

    Args:
        particles: Existing particles with atomic numbers and system membership.
        motifs: Motif templates, with each motif's atoms grouped by its system index.
        systems: Per-system table providing the cell and reservoir activity.
        max_enhancement: Upper bound on the adsorption enrichment over the
            ideal-gas reservoir occupancy (Henry-factor ceiling).

    Returns:
        Table mapping each ``SystemId`` to the maximum motif count (clamped at zero).
    """
    total_volume = systems.map_data(lambda s: s.cell.volume)
    taken_volume = estimate_occupied_volume(particles, lambda s: s.system)
    free_volume = (total_volume - taken_volume).map_data(
        lambda v: units.maximum(v, units.zeros_like(v))
    )
    min_motif_volume = units.min(
        estimate_occupied_volume(motifs, lambda s: s.motif).data
    )
    capacity = free_volume.map_data(lambda v: v / min_motif_volume)
    activity = systems.map_data(lambda s: s.log_activity.exp().max(axis=-1))
    capacity, ideal = Table.broadcast(
        capacity, Table.transform(_expected_count)(activity, free_volume)
    )
    estimate = jnp.minimum(capacity.data, ideal.data * max_enhancement)
    return capacity.set_data(jnp.floor(estimate).astype(int))


def estimate_occupied_volume[T: HasAtomicNumbers, K: SupportsSorting](
    particles: Table[Any, T],
    group_index: Callable[[T], Index[K]],
    radius_scale: float = 1,
) -> Table[K, units.Volume]:
    """Estimate the volume occupied by particles, grouped by a chosen index.

    Each particle is treated as a sphere of its van der Waals radius
    (``ase.data.vdw_radii``) and the volumes are summed within each group
    selected by ``group_index``. Elements without a tabulated vdW radius
    contribute zero.

    Args:
        particles: Particle table carrying atomic numbers.
        group_index: Selects the grouping index from the particle data, e.g.
            ``lambda p: p.system`` to aggregate per system.
        radius_scale: Scale factor applied to the vdW radii (default 1.0).

    Returns:
        Table mapping each group key to its occupied volume.
    """
    # ase tabulates the radii in Angstrom.
    radii = jnp.asarray(ase.data.vdw_radii)[particles.data.atomic_numbers]
    scaled_radii = radii * radius_scale
    volumes = jnp.nan_to_num(4.0 / 3.0 * jnp.pi * scaled_radii**3) * u.angstrom**3
    return group_index(particles.data).sum_over(volumes)
