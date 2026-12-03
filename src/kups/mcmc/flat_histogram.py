# Copyright 2024-2026 Cusp AI
# SPDX-License-Identifier: Apache-2.0

r"""Flat-histogram (TMMC) post-processing (Witman, Mahynski & Smit 2018).

Turns one NVT+W simulation at a single temperature into isotherms, isosteric
heats and working capacities:

1. C-matrix $\to$ $P(N \to N \pm 1)$ (eq 7).
2. $P(N \to N \pm 1)$ $\to$ $\ln Q_c(N)$ by a prefix sum (eq 8).
3. Taylor-extrapolate $\ln Q_c$ in $\beta$ from energy cumulants (eq 9).
4. Reweight to the grand-canonical $\Pi(N)$ with a Peng--Robinson fugacity
   (eq 3).

The macrostate $N$ is always the trailing axis; leading axes are per-system.
Only a single adsorbate species is supported.

$Q_c(N)$ carries the dimension volume$^N$, so $\ln Q_c$ is stored as a plain
array measured in the active base's volume unit, like the energy cumulants.
Reconstruct and reweight under the same base; $\Pi(N)$ and every loading are
independent of it.

References:
    Witman, M., Mahynski, N. A. & Smit, B. (2018). J. Chem. Theory Comput.,
    14, 6149--6158. DOI: 10.1021/acs.jctc.8b00534
"""

from __future__ import annotations

from collections.abc import Callable
from math import factorial

import jax
import jax.numpy as jnp
from jax import Array

from kups.core import units
from kups.core.data import Table
from kups.core.typing import MotifId, SystemId
from kups.core.units import magnitudes
from kups.core.utils.jax import dataclass, field
from kups.mcmc.fugacity import peng_robinson_log_fugacity
from kups.mcmc.widom import (
    DeletionProbability,
    EnergyCumulants,
    InsertionProbability,
    TransitionStatistics,
)

# ln Q_c(N, V, beta) in the active base's volume unit, shape (..., n_max+1).
type LogPartition = Array

# Grand-canonical distribution Pi(N; mu, V, beta), shape (..., n_max+1).
type MacrostateDistribution = Array

# Expected loading <N>, shape (...) or (..., n_pressures).
type Loading = Array

# Isosteric heat q_st, shape (...) or (..., n_pressures).
type IsostericHeat = units.Energy

# Inverse thermal energy beta = 1 / (k_B T).
type InverseEnergy = units.Quantity[-2, -1, 2, 0, 0]

# Fugacity in the log domain.
type LogFugacity = units.Log[units.PressureUnit]


@dataclass
class AdsorbateEOS:
    r"""Peng-Robinson parameters per adsorbate species.

    Carried as a ``Table[MotifId, AdsorbateEOS]``.

    Attributes:
        critical_pressure: $P_c$.
        critical_temperature: $T_c$.
        acentric_factor: $\omega$, dimensionless.
    """

    critical_pressure: units.Pressure
    critical_temperature: units.Temperature
    acentric_factor: Array

    @staticmethod
    def single_species(
        critical_pressure: units.Pressure,
        critical_temperature: units.Temperature,
        acentric_factor: Array | float,
    ) -> Table[MotifId, AdsorbateEOS]:
        r"""Build a one-row EOS table from scalars."""
        return Table.arange(
            AdsorbateEOS(
                critical_pressure=units.apply(jnp.atleast_1d, critical_pressure),
                critical_temperature=units.apply(jnp.atleast_1d, critical_temperature),
                acentric_factor=jnp.atleast_1d(jnp.asarray(acentric_factor)),
            ),
            label=MotifId,
        )


def _with_macrostate_axis(per_system: Array) -> Array:
    """Append a trailing axis so a per-system value broadcasts over a ladder."""
    value = jnp.asarray(per_system)
    return value if value.ndim == 0 else value[..., None]


def _log_activity(beta: InverseEnergy, log_fugacity: LogFugacity) -> Array:
    r"""$\ln(\beta f)$ per system, in the active base's inverse volume unit."""
    return log_fugacity.log + jnp.log(magnitudes(beta * log_fugacity.ref))


def _single_species(adsorbates: Table[MotifId, AdsorbateEOS]) -> AdsorbateEOS:
    """Unwrap the only row of a single-species EOS table."""
    assert len(adsorbates) == 1, (
        f"flat-histogram post-processing supports a single adsorbate species, "
        f"got {len(adsorbates)}"
    )
    return adsorbates.data


def reconstruct_log_partition(
    insertion_probability: InsertionProbability,
    deletion_probability: DeletionProbability,
    beta: InverseEnergy,
    log_fugacity: LogFugacity,
) -> LogPartition:
    r"""$\ln Q_c(N)$ from transition probabilities (Witman 2018 eq 8).

    $$\ln \frac{Q_c(N+1)}{Q_c(N)}
        = \ln\frac{P(N \to N+1)}{P(N+1 \to N)} - \ln(\beta f)$$

    Args:
        insertion_probability: $P(N \to N+1)$, shape ``(..., n_max+1)``.
        deletion_probability: $P(N \to N-1)$, shape ``(..., n_max+1)``.
        beta: Simulation inverse temperature, per system.
        log_fugacity: Simulation $\ln f$, per system.

    Returns:
        $\ln Q_c$, shape ``(..., n_max+1)``, zero at $N = 0$.
    """
    log_ratio = jnp.log(insertion_probability[..., :-1]) - jnp.log(
        deletion_probability[..., 1:]
    )
    delta_log_qc = log_ratio - _with_macrostate_axis(_log_activity(beta, log_fugacity))
    anchor = jnp.zeros_like(delta_log_qc[..., :1])
    return jnp.concatenate([anchor, jnp.cumsum(delta_log_qc, axis=-1)], axis=-1)


def extrapolate_log_partition(
    log_partition_sim: LogPartition,
    cumulants: EnergyCumulants,
    beta_sim: InverseEnergy,
    beta_target: InverseEnergy,
    order: int = 3,
) -> LogPartition:
    r"""Taylor-extrapolate $\ln Q_c$ in $\beta$ (Witman 2018 eq 9).

    $$\ln Q_c(\beta') \approx \ln Q_c(\beta)
        + \sum_{k=1}^{K} \frac{(\beta - \beta')^k}{k!}\,\kappa_k$$

    Args:
        log_partition_sim: $\ln Q_c$ at ``beta_sim``, shape ``(..., n_max+1)``.
        cumulants: Per-macrostate energy cumulants.
        beta_sim: Simulation inverse temperature, per system.
        beta_target: Target inverse temperature.
        order: Taylor order $K \le$ ``cumulants.max_order``.

    Returns:
        $\ln Q_c$ at ``beta_target``, shape ``(..., n_max+1)``.

    Raises:
        ValueError: If ``order`` is out of range.
    """
    if not 1 <= order <= cumulants.max_order:
        raise ValueError(f"order must be in 1..{cumulants.max_order}, got {order}")

    # The cumulants are magnitudes in the active base, so take beta's too.
    db = _with_macrostate_axis(magnitudes(beta_target - beta_sim))
    result = log_partition_sim - magnitudes(cumulants.mean) * db
    for k in range(2, order + 1):
        result = result + cumulants.cumulants[..., k - 2] * (-db) ** k / factorial(k)
    return result


def macrostate_distribution(
    log_partition: LogPartition,
    beta: InverseEnergy,
    log_fugacity: LogFugacity,
) -> MacrostateDistribution:
    r"""Grand-canonical $\Pi(N) \propto (\beta f)^N Q_c(N)$ (Witman 2018 eq 3).

    Args:
        log_partition: $\ln Q_c$, shape ``(..., n_max+1)``.
        beta: Inverse temperature, per system.
        log_fugacity: Reservoir $\ln f$, per system.

    Returns:
        $\Pi(N)$, shape ``(..., n_max+1)``, normalised over $N$.
    """
    n_values = jnp.arange(log_partition.shape[-1])
    log_activity = _with_macrostate_axis(_log_activity(beta, log_fugacity))
    return jax.nn.softmax(log_activity * n_values + log_partition, axis=-1)


def average_loading(distribution: MacrostateDistribution) -> Loading:
    r"""$\langle N \rangle = \sum_N N\,\Pi(N)$ over the trailing axis."""
    n_values = jnp.arange(distribution.shape[-1])
    return jnp.sum(n_values * distribution, axis=-1)


def _log_fugacity_at_pressures(
    pressures: units.Pressure,
    temperature: units.Temperature,
    adsorbates: Table[MotifId, AdsorbateEOS],
) -> LogFugacity:
    r"""Peng-Robinson $\ln f$ of the single adsorbate at each pressure."""
    eos = _single_species(adsorbates)
    result = peng_robinson_log_fugacity(
        pressures,
        temperature,
        eos.critical_pressure,
        eos.critical_temperature,
        eos.acentric_factor,
    )
    return result.log_fugacity[..., 0]


def _isotherm(
    log_partition: LogPartition,
    beta: InverseEnergy,
    pressures: units.Pressure,
    temperature: units.Temperature,
    adsorbates: Table[MotifId, AdsorbateEOS],
) -> Loading:
    r"""$\langle N \rangle$ per pressure on a trailing axis; see :meth:`TMMCSummary.isotherm`."""
    log_fugacities = _log_fugacity_at_pressures(pressures, temperature, adsorbates)

    def loading_at(log_fugacity: LogFugacity) -> Loading:
        return average_loading(
            macrostate_distribution(log_partition, beta, log_fugacity)
        )

    return jax.vmap(loading_at, out_axes=-1)(log_fugacities)


def _loading_from_temperature_log_pressure(
    temperature: units.Temperature,
    log_pressure: units.Log[units.PressureUnit],
    log_partition_sim: LogPartition,
    cumulants: EnergyCumulants,
    beta_sim: InverseEnergy,
    order: int,
    adsorbates: Table[MotifId, AdsorbateEOS],
) -> Loading:
    r"""Differentiable $\langle N \rangle(T, \ln P)$ at one state point."""
    beta = 1.0 / (units.constants.k_B * temperature)
    log_qc = extrapolate_log_partition(
        log_partition_sim,
        cumulants,
        beta_sim,
        beta,
        order,
    )
    log_fugacity = _log_fugacity_at_pressures(
        units.apply(jnp.atleast_1d, log_pressure.exp()),
        temperature,
        adsorbates,
    )[0]
    return average_loading(macrostate_distribution(log_qc, beta, log_fugacity))


def _isosteric_heat(
    log_partition_sim: LogPartition,
    cumulants: EnergyCumulants,
    beta_sim: InverseEnergy,
    pressures: units.Pressure,
    temperature: units.Temperature,
    adsorbates: Table[MotifId, AdsorbateEOS],
    order: int = 3,
) -> IsostericHeat:
    r"""$q_\mathrm{st}$ per pressure; see :meth:`TMMCSummary.isosteric_heat`.

    $$q_\mathrm{st} = k_B T^2
        \frac{(\partial \langle N\rangle / \partial T)_P}
             {(\partial \langle N\rangle / \partial \ln P)_T}$$

    ``jacfwd`` because the inputs are scalars but the loading is batched. It
    differentiates with respect to the magnitudes of $T$ and $\ln P$, and the
    temperature unit is put back on $\partial \langle N \rangle / \partial T$.
    """
    temperature_unit = temperature.unit
    pressure_unit = pressures.unit

    def loading_fn(t: Array, log_p: Array) -> Loading:
        return _loading_from_temperature_log_pressure(
            t * temperature_unit,
            units.Log(log_p, pressure_unit),
            log_partition_sim,
            cumulants,
            beta_sim,
            order,
            adsorbates,
        )

    loading_jacobian = jax.jacfwd(loading_fn, argnums=(0, 1))

    def q_st_at(log_p: Array) -> IsostericHeat:
        dn_dt, dn_dlog_p = loading_jacobian(magnitudes(temperature), log_p)
        dn_dt = dn_dt / temperature_unit
        return units.constants.k_B * temperature**2 * dn_dt / dn_dlog_p

    return jax.vmap(q_st_at, out_axes=-1)(units.Log.of(pressures, pressure_unit).log)


def _working_capacity(
    log_partition_sim: LogPartition,
    cumulants: EnergyCumulants,
    beta_sim: InverseEnergy,
    pressure_ads: units.Pressure,
    pressure_des: units.Pressure,
    temperature: units.Temperature,
    adsorbates: Table[MotifId, AdsorbateEOS],
    order: int = 3,
) -> Loading:
    r"""Pressure-swing $n_\mathrm{wc}$; see :meth:`TMMCSummary.working_capacity`."""

    def loading(pressure: units.Pressure) -> Loading:
        return _loading_from_temperature_log_pressure(
            temperature,
            units.Log.of(pressure, pressure.unit),
            log_partition_sim,
            cumulants,
            beta_sim,
            order,
            adsorbates,
        )

    return loading(pressure_ads) - loading(pressure_des)


@dataclass
class TMMCSummary:
    r"""Reconstructed TMMC ladders, one row per system.

    Attributes:
        log_partition_sim: $\ln Q_c$ at ``beta_sim``, rows ``(n_max+1,)``.
        cumulants: Per-macrostate energy cumulants.
        beta_sim: Simulation inverse temperature.
        adsorbates: Reservoir EOS; exactly one species.
        order: Taylor order of the $\beta$-extrapolation.
    """

    log_partition_sim: Table[SystemId, LogPartition]
    cumulants: Table[SystemId, EnergyCumulants]
    beta_sim: Table[SystemId, InverseEnergy]
    adsorbates: Table[MotifId, AdsorbateEOS]
    order: int = field(static=True, default=3)

    @staticmethod
    def from_transition_statistics(
        statistics: Table[SystemId, TransitionStatistics],
        cumulants: Table[SystemId, EnergyCumulants],
        beta_sim: Table[SystemId, InverseEnergy],
        log_fugacity_sim: Table[SystemId, LogFugacity],
        adsorbates: Table[MotifId, AdsorbateEOS],
        order: int = 3,
    ) -> TMMCSummary:
        r"""Build a summary from accumulated C-matrices (rows indexed by $N$)."""

        def reconstruct(
            statistics: TransitionStatistics,
            beta: InverseEnergy,
            log_fugacity: LogFugacity,
        ) -> LogPartition:
            probabilities = statistics.probabilities()
            return reconstruct_log_partition(
                probabilities.insertion,
                probabilities.deletion,
                beta,
                log_fugacity,
            )

        return TMMCSummary(
            log_partition_sim=Table.transform(reconstruct)(
                statistics, beta_sim, log_fugacity_sim
            ),
            cumulants=cumulants,
            beta_sim=beta_sim,
            adsorbates=adsorbates,
            order=order,
        )

    def _per_ladder[R](
        self, fn: Callable[[LogPartition, EnergyCumulants, InverseEnergy], R]
    ) -> Table[SystemId, R]:
        r"""Apply ``fn`` to each system's $\ln Q_c$, cumulants and $\beta_\mathrm{sim}$."""
        return Table.transform(fn)(
            self.log_partition_sim, self.cumulants, self.beta_sim
        )

    def extrapolate(self, beta_target: InverseEnergy) -> Table[SystemId, LogPartition]:
        r"""$\ln Q_c$ at a target inverse temperature via Taylor expansion."""
        return self._per_ladder(
            lambda log_partition, cumulants, beta_sim: extrapolate_log_partition(
                log_partition, cumulants, beta_sim, beta_target, self.order
            )
        )

    def isotherm(
        self, pressures: units.Pressure, temperature: units.Temperature
    ) -> Table[SystemId, Loading]:
        r"""$\langle N \rangle$ at each pressure and the temperature."""
        beta = 1.0 / (units.constants.k_B * temperature)
        return self.extrapolate(beta).map_data(
            lambda log_partition: _isotherm(
                log_partition, beta, pressures, temperature, self.adsorbates
            )
        )

    def isosteric_heat(
        self, pressures: units.Pressure, temperature: units.Temperature
    ) -> Table[SystemId, IsostericHeat]:
        r"""Isosteric heat at each pressure and the temperature."""
        return self._per_ladder(
            lambda log_partition, cumulants, beta_sim: _isosteric_heat(
                log_partition,
                cumulants,
                beta_sim,
                pressures,
                temperature,
                self.adsorbates,
                self.order,
            )
        )

    def working_capacity(
        self,
        pressure_ads: units.Pressure,
        pressure_des: units.Pressure,
        temperature: units.Temperature,
    ) -> Table[SystemId, Loading]:
        r"""Pressure-swing capacity $\langle N\rangle(P_\mathrm{ads}) - \langle N\rangle(P_\mathrm{des})$ (eq 20)."""
        return self._per_ladder(
            lambda log_partition, cumulants, beta_sim: _working_capacity(
                log_partition,
                cumulants,
                beta_sim,
                pressure_ads,
                pressure_des,
                temperature,
                self.adsorbates,
                self.order,
            )
        )
