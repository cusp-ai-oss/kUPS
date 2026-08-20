# Copyright 2024-2026 Cusp AI
# SPDX-License-Identifier: Apache-2.0

"""Structural typing protocols and sentinel ID types for simulation entities.

Defines :class:`ParticleId`, :class:`SystemId`, and other sentinel ``int``/``str``
sub-types used as type-safe index labels, plus ``Has*`` protocols for structural
duck-typing of simulation data (positions, momenta, forces, etc.).
"""

from typing import Any, Generic, Protocol, TypeVar, runtime_checkable

import numpy as np
from jax import Array

from kups.core import units
from kups.core.cell import Cell
from kups.core.data import Index, Table
from kups.core.utils.kahan import KahanSummand

_P_co = TypeVar("_P_co", bound=tuple[bool, bool, bool], covariant=True)

DType = np.dtype
type PyTree = Any


class SystemId(int):
    """Sentinel type for simulation system indices."""


class ParticleId(int):
    """Sentinel type for particle indices."""


class MotifParticleId(int):
    """Sentinel type for motif particle indices."""


class MotifId(int):
    """Sentinel type for motif template indices."""


class MacrostateId(int):
    """Sentinel type for flat-histogram macrostate indices.

    Names the macrostate axis of a flat-histogram (TMMC) ladder --- the
    particle count $N = 0, \\ldots, N_\\mathrm{max}$ of the sampled species.
    That axis is **positional and trailing** throughout the flat-histogram
    post-processing pipeline, never a ``Table`` key: a ladder's rungs are
    gathered along the last axis of one row, while the leading ``Table`` axis
    stays per-system. This sentinel therefore appears only in type aliases
    and docstrings, to say *which* axis is meant.
    """


class InclusionId(int):
    """Sentinel type for inclusion group indices."""


class ExclusionId(int):
    """Sentinel type for exclusion group indices."""


class GroupId(int):
    """Sentinel type for molecular group indices."""


class Label(str):
    """Sentinel type for species/molecule string labels."""


@runtime_checkable
class SupportsDType(Protocol):
    """Object with a ``dtype``, such as ``jnp.float32``."""

    @property
    def dtype(self, /) -> DType: ...


DTypeLike = (
    str  # like 'float32', 'int32'
    | type[Any]  # like np.float32, np.int32, float, int
    | np.dtype  # like np.dtype('float32'), np.dtype('int32')
    | SupportsDType  # like jnp.float32, jnp.int32
)


@runtime_checkable
class HasGroupIndex(Protocol):
    """Protocol for entities with molecular group index.

    Attributes:
        group: Index mapping particles to molecular groups.
    """

    @property
    def group(self) -> Index[GroupId]: ...


@runtime_checkable
class HasSystemIndex(Protocol):
    """Protocol for entities with simulation system index.

    Attributes:
        system: Index mapping entities to independent simulation boxes.
    """

    @property
    def system(self) -> Index[SystemId]: ...


@runtime_checkable
class HasExclusionIndex(Protocol):
    """Protocol for entities with exclusion group index.

    Attributes:
        exclusion: Index mapping particles to exclusion groups.
    """

    @property
    def exclusion(self) -> Index[ExclusionId]: ...


@runtime_checkable
class HasInclusionIndex(Protocol):
    """Protocol for entities with inclusion group index.

    Attributes:
        inclusion: Index mapping particles to inclusion groups.
    """

    @property
    def inclusion(self) -> Index[InclusionId]: ...


@runtime_checkable
class HasMotifIndex(Protocol):
    """Protocol for entities with molecular motif index.

    Attributes:
        motif: Index mapping particles to motif templates.
    """

    @property
    def motif(self) -> Index[MotifId]: ...


@runtime_checkable
class HasPositions(Protocol):
    """Protocol for entities with position data.

    Attributes:
        positions: Array of positions for each entity (e.g., atoms).
    """

    @property
    def positions(self) -> units.Length: ...


@runtime_checkable
class HasMomenta(Protocol):
    """Protocol for entities with momentum data.

    Attributes:
        momenta: Array of momenta for each entity (e.g., atoms).
    """

    @property
    def momenta(self) -> units.Momentum: ...


@runtime_checkable
class HasVelocities(Protocol):
    """Protocol for entities with velocity data.

    Attributes:
        velocities: Array of velocities for each entity (e.g., atoms).
    """

    @property
    def velocities(self) -> units.Velocity: ...


@runtime_checkable
class HasForces(Protocol):
    """Protocol for entities with force data.

    Attributes:
        forces: Array of forces for each entity (e.g., atoms).
    """

    @property
    def forces(self) -> units.Force: ...


@runtime_checkable
class HasWeights(Protocol):
    """Protocol for entities with relative weights.

    Attributes:
        weights: Relative importance of each entity (e.g., atoms).
    """

    @property
    def weights(self) -> Array: ...


@runtime_checkable
class HasLabels(Protocol):
    """Protocol for entities with string labels.

    Attributes:
        labels: Species identifier for each group (e.g., molecule type).
    """

    @property
    def labels(self) -> Index[Label]: ...


@runtime_checkable
class HasCharges(Protocol):
    """Protocol for entities with charge data.

    Attributes:
        charges: Array of charges for each entity (e.g., atoms).
    """

    @property
    def charges(self) -> units.Charge: ...


@runtime_checkable
class HasMasses(Protocol):
    """Protocol for entities with mass data.

    Attributes:
        masses: Array of masses for each entity (e.g., atoms).
    """

    @property
    def masses(self) -> units.Mass: ...


@runtime_checkable
class HasAtomicNumbers(Protocol):
    """Protocol for entities with atomic numbers.

    Attributes:
        atomic_numbers: Array of atomic numbers for each atom.
    """

    @property
    def atomic_numbers(self) -> Array: ...


@runtime_checkable
class HasTemperature(Protocol):
    """Protocol for entities with temperature parameters.

    Attributes:
        temperature: Temperature array, shape `(n_systems,)`.
    """

    @property
    def temperature(self) -> units.Temperature: ...


@runtime_checkable
class HasLogActivity(Protocol):
    """Protocol for entities with chemical activity parameters.

    Attributes:
        log_activity: Chemical activity per species, in the log domain; a number
            density, shape `(n_systems, n_species)`.
    """

    @property
    def log_activity(self) -> units.Log[units.NumberDensityUnit]: ...


@runtime_checkable
class HasCell(Protocol, Generic[_P_co]):
    """Protocol for entities with cell parameters.

    Generic over the periodicity literal ``P``, mirroring
    [Cell][kups.core.cell.Cell]. Narrowing example:
    ``HasCell[Periodic3D]`` for systems requiring fully-periodic cells.

    Attributes:
        cell: Cell parameters for each system.
    """

    @property
    def cell(self) -> Cell[_P_co]: ...


@runtime_checkable
class HasTimeStep(Protocol):
    r"""Protocol for systems with integration time step.

    Attributes:
        time_step: Time step $\Delta t$.
    """

    @property
    def time_step(self) -> units.Time: ...


@runtime_checkable
class HasThermalEnergy(Protocol):
    r"""Protocol for systems with target thermal energy.

    Attributes:
        thermal_energy: Thermal energy $k_B T$.
    """

    @property
    def thermal_energy(self) -> units.Energy: ...


@runtime_checkable
class HasFrictionCoefficient(Protocol):
    r"""Protocol for systems with Langevin friction coefficient.

    Attributes:
        friction_coefficient: Friction coefficient $\gamma$.
    """

    @property
    def friction_coefficient(self) -> units.Frequency: ...


@runtime_checkable
class HasThermostatTimeConstant(Protocol):
    r"""Protocol for systems with thermostat coupling time constant.

    Attributes:
        thermostat_time_constant: Thermostat time constant $\tau$.
    """

    @property
    def thermostat_time_constant(self) -> units.Time: ...


@runtime_checkable
class HasStressTensor(Protocol):
    r"""Protocol for systems with computed virial stress tensor.

    Attributes:
        stress_tensor: Virial stress tensor $\boldsymbol{\sigma}$.
    """

    @property
    def stress_tensor(self) -> units.Pressure: ...


@runtime_checkable
class HasTargetPressure(Protocol):
    r"""Protocol for systems with target pressure for barostat.

    Attributes:
        target_pressure: Target pressure $P_0$.
    """

    @property
    def target_pressure(self) -> units.Pressure: ...


@runtime_checkable
class HasPressureCouplingTime(Protocol):
    r"""Protocol for systems with barostat coupling time constant.

    Attributes:
        pressure_coupling_time: Barostat time constant $\tau_P$.
    """

    @property
    def pressure_coupling_time(self) -> units.Time: ...


@runtime_checkable
class HasCompressibility(Protocol):
    r"""Protocol for systems with isothermal compressibility.

    Attributes:
        compressibility: Isothermal compressibility $\beta$.
    """

    @property
    def compressibility(self) -> units.Compressibility: ...


@runtime_checkable
class HasMinimumScaleFactor(Protocol):
    r"""Protocol for systems with minimum barostat scale factor.

    Attributes:
        minimum_scale_factor: Minimum scaling factor $\mu_{\text{min}}$ (dimensionless).
    """

    @property
    def minimum_scale_factor(self) -> Array: ...


@runtime_checkable
class HasCellMomentum(Protocol):
    r"""Protocol for systems with an extended-variable cell-momentum tensor.

    Conjugate momentum of the lower-triangular cell-vector matrix
    [`cell.vectors`][kups.core.cell.Cell.vectors]. Stored as a
    ``(..., 3, 3)`` lower-triangular array (strict-upper entries are
    zero and ignored). Used by extended-variable NPT integrators such as
    Gao–Fang–Wang BAOAB NPT Langevin.

    Attributes:
        cell_momentum: Cell momentum $p^h$,
            shape ``(..., 3, 3)``, lower-triangular.
    """

    @property
    def cell_momentum(self) -> units.Momentum: ...


@runtime_checkable
class HasBarostatMass(Protocol):
    r"""Protocol for systems with a fictitious cell mass tensor.

    Per-component mass $M_{\alpha\beta}$ of the cell DOFs, set from the
    Gao–Fang–Wang formula
    $M_{\alpha\beta} = 3\det(h_0)\,(\tau/2\pi)^2 / (\kappa (h_0)_{\alpha\alpha}^2)$
    (Eq. 14–15 of the paper) at construction time. Lower-triangular to
    match [`cell_momentum`][kups.core.typing.HasCellMomentum].

    Attributes:
        barostat_mass: Cell mass tensor $M$,
            shape ``(..., 3, 3)``, lower-triangular.
    """

    @property
    def barostat_mass(self) -> units.Mass: ...


@runtime_checkable
class HasBarostatFriction(Protocol):
    r"""Protocol for systems with Langevin friction on the cell DOFs.

    Per-component friction $\gamma_{\alpha\beta}$ governing the
    Ornstein–Uhlenbeck thermostat on [`cell_momentum`][kups.core.typing.HasCellMomentum].
    Lower-triangular.

    Attributes:
        barostat_friction: Cell friction tensor $\gamma$,
            shape ``(..., 3, 3)``, lower-triangular.
    """

    @property
    def barostat_friction(self) -> units.Frequency: ...


@runtime_checkable
class HasIntegratorParams[P](Protocol):
    r"""Protocol for systems carrying bundled integrator control parameters.

    Attributes:
        integrator_params: Control knobs consumed by the chosen integrator
            (time step, thermostat/barostat coupling parameters). Concrete shape
            of ``P`` matches one of the integrator-specific protocols defined
            in :mod:`kups.md.integrators`.
    """

    @property
    def integrator_params(self) -> P: ...


@runtime_checkable
class HasPotentialEnergy(Protocol):
    r"""Protocol for systems with a potential energy.

    Attributes:
        potential_energy: Potential energy.
    """

    @property
    def potential_energy(self) -> units.Energy: ...


@runtime_checkable
class HasCompensatedPotentialEnergy(Protocol):
    r"""Protocol for systems whose potential energy is accumulated incrementally.

    Attributes:
        potential_energy: Potential energy as a compensated accumulator, so
            that small increments survive being added to a large total.
    """

    @property
    def potential_energy(self) -> KahanSummand[units.Energy]: ...


@runtime_checkable
class HasCache[Data, Cache](Protocol):
    """Protocol for objects carrying primary data alongside a cache."""

    @property
    def data(self) -> Data: ...
    @property
    def cache(self) -> Cache: ...


type MaybeCached[P, C] = P | HasCache[P, C]


@runtime_checkable
class HasMotifAndSystemIndex(HasMotifIndex, HasSystemIndex, Protocol):
    """Protocol for entities with both motif and system indices."""


@runtime_checkable
class HasPositionsAndLabels(HasPositions, HasLabels, Protocol):
    """Protocol for entities with both position and label data."""

    ...


@runtime_checkable
class HasPositionsAndAtomicNumbers(HasPositions, HasAtomicNumbers, Protocol):
    """Protocol for entities with both position and atomic number data."""

    ...


@runtime_checkable
class HasPositionsAndSystemIndex(HasPositions, HasSystemIndex, Protocol):
    """Protocol for entities with both position data and system index."""


@runtime_checkable
class HasPositionsAndGroupIndex(HasPositions, HasGroupIndex, Protocol):
    """Protocol for entities with both position data and group index."""


@runtime_checkable
class HasCutoff(Protocol):
    """Protocol for entities with a distance cutoff.

    Attributes:
        cutoff: Cutoff distance.
    """

    @property
    def cutoff(self) -> units.Length: ...


@runtime_checkable
class HasParticles[Particles](Protocol):
    """State with a particle table keyed by ``ParticleId``."""

    @property
    def particles(self) -> Table[ParticleId, Particles]: ...


@runtime_checkable
class HasSystems[Systems](Protocol):
    """State with a system table keyed by ``SystemId``."""

    @property
    def systems(self) -> Table[SystemId, Systems]: ...


@runtime_checkable
class IsState[Particles, Systems](
    HasParticles[Particles], HasSystems[Systems], Protocol
):
    """State with both a particle table and a system table."""
