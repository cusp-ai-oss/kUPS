# Copyright 2024-2026 Cusp AI
# SPDX-License-Identifier: Apache-2.0

"""Jaxified machine learning interatomic potential interface.

This module provides integration with generic JAX-exported MLFF models
via the ``AtomGraphInput`` / ``EnergyFn`` protocol.  Supports periodic
systems with graph-based atomic representations.
"""

import json
import zipfile
from pathlib import Path
from typing import Any, Literal, Protocol

import jax
import jax.numpy as jnp
from jax import Array, export

from kups.core import units
from kups.core.cell import AnyPeriodicity
from kups.core.data import Table
from kups.core.lens import Lens, View, const_lens
from kups.core.neighborlist import (
    NeighborList,
)
from kups.core.patch import IdPatch, Patch, WithPatch
from kups.core.potential import PotentialOut
from kups.core.typing import (
    HasCell,
    ParticleId,
    SystemId,
)
from kups.core.units import catalog as u
from kups.core.utils.jax import dataclass, field, sequential_vmap_with_vjp
from kups.core.utils.kahan import KahanSummand
from kups.core.utils.msgpack import deserialize as msgpack_deserialize
from kups.potential.common.energy import FullSumComposer, PotentialFromEnergy
from kups.potential.common.graph import (
    GraphConstructor,
    GraphInputConstructor,
    GraphPotentialInput,
)
from kups.potential.mliap.inputs import (
    AtomGraphInput,
    UMATaskName,
    atom_graph_input,
)
from kups.potential.mliap.inputs import IsAtomGraphParticle as IsTojaxedParticles


class EnergyFn(Protocol):
    """Protocol for a jaxified energy function."""

    def call(self, params: list[Array], data: AtomGraphInput) -> Array: ...


@dataclass
class TojaxedMliap:
    """Jaxified model container.

    Attributes:
        cutoff: Model cutoff radius.
        params: Model parameters as a list of arrays.
        model: Exported JAX model.
        task_name: UMA task shared by all systems in the call, or ``None``.
            Set it to the task used at export. It does not select a new task.
            Missing spin defaults to 1 for ``omol`` and 0 for other tasks.
    """

    cutoff: Table[SystemId, units.Length]
    params: list[Array]
    model: export.Exported = field(static=True)
    task_name: UMATaskName | None = field(static=True, default=None)

    @staticmethod
    def from_zip_file(
        zip_file: str | Path, *, task_name: UMATaskName | None = None
    ) -> "TojaxedMliap":
        """Load a jaxified model from a zip archive.

        Expects the archive to contain ``model.jax``, ``metadata.json``
        (with a ``cutoff`` key), and ``params.msgpack``.

        Args:
            zip_file: Path to the ``.zip`` archive.
            task_name: UMA task the archive was exported for, or ``None``.

        Returns:
            Loaded jaxified model.
        """
        with zipfile.ZipFile(zip_file, "r") as zf:
            with zf.open("model.jax") as f:
                # pyrefly: ignore[bad-argument-type]
                model = export.deserialize(f.read())
            with zf.open("metadata.json") as f:
                cutoff = json.loads(f.read().decode())["cutoff"]
            with zf.open("params.msgpack") as f:
                params = list(msgpack_deserialize(f.read()))
        return TojaxedMliap(
            cutoff=Table((SystemId(0),), jnp.array([cutoff], float) * u.angstrom),
            params=params,
            model=model,
            task_name=task_name,
        )

    def call(self, input: AtomGraphInput) -> Array:
        """Call the jaxified model on the given input."""
        args = (self.params, input)
        kwargs: dict[str, Any] = {}
        leafes = self.model.in_tree.flatten_up_to((args, kwargs))

        def aval_dtype(x: jax.core.ShapedArray) -> jnp.dtype:
            return x.dtype

        leafes = jax.tree.map(
            jax.lax.convert_element_type,
            leafes,
            jax.tree.map(aval_dtype, list(self.model.in_avals)),
        )
        args, kwargs = self.model.in_tree.unflatten(leafes)
        return self.model.call(*args, **kwargs)


type JaxifiedInput = GraphPotentialInput[
    TojaxedMliap, IsTojaxedParticles, HasCell[AnyPeriodicity], Literal[2]
]


def tojaxed_energy(
    inp: JaxifiedInput,
) -> WithPatch[Table[SystemId, units.Energy], IdPatch[Any]]:
    """Compute energy using a jaxified model.

    Prepares graph data and calls the exported model, which runs in its own
    precision; energies come back in the dtype of the positions.

    Args:
        inp: Graph potential input containing the jaxified model and graph data.

    Returns:
        Per-system energies.
    """
    graph = inp.graph.sorted_by_system(sort_edges=True)

    task = inp.parameters.task_name
    default_spin = int(task == "omol") if task is not None else None
    input_dict = atom_graph_input(graph, default_spin)
    # Exported models use an extra atom and system for out-of-bounds indices.
    input_dict["pos"] = jnp.pad(input_dict["pos"], ((0, 1), (0, 0)))
    input_dict["atomic_numbers"] = jnp.append(input_dict["atomic_numbers"], 0)
    input_dict["batch"] = jnp.append(input_dict["batch"], graph.systems.size)
    input_dict["cell"] = jnp.pad(input_dict["cell"], ((0, 1), (0, 0), (0, 0)))
    input_dict["pbc"] = jnp.ones((graph.systems.size + 1, 3), dtype=bool)
    input_dict["charge"] = jnp.append(input_dict["charge"], 0)
    input_dict["spin"] = jnp.append(input_dict["spin"], default_spin or 0)
    energy = sequential_vmap_with_vjp(inp.parameters.call)(input_dict) * u.eV
    energy = energy.astype(graph.particles.data.positions.dtype)
    return WithPatch(
        graph.systems.set_data(energy[:-1]), IdPatch[Any]()
    )  # Remove padding


def make_tojaxed_potential[State, Gradients, Hessians](
    particles_view: View[State, Table[ParticleId, IsTojaxedParticles]],
    systems_view: View[State, Table[SystemId, HasCell[AnyPeriodicity]]],
    neighborlist_view: View[State, NeighborList[Literal[2]]],
    model: View[State, TojaxedMliap] | TojaxedMliap,
    gradient_lens: Lens[JaxifiedInput, Gradients],
    hessian_lens: Lens[Gradients, Hessians],
    hessian_idx_view: View[State, Hessians],
    patch_idx_view: View[State, PotentialOut[Gradients, Hessians]] | None = None,
    out_cache_lens: Lens[State, KahanSummand[PotentialOut[Gradients, Hessians]]]
    | None = None,
) -> PotentialFromEnergy[State, JaxifiedInput, Gradients, Hessians, Patch[Any]]:
    """Create a jaxified machine learning potential.

    Args:
        particles_view: Extracts particle data (positions, species).
        systems_view: Extracts system data (cell).
        neighborlist_view: Extracts a cutoff-bound neighbor list.
        model: Jaxified model instance or view to model in state.
        gradient_lens: Lens specifying which gradients to compute.
        hessian_lens: Lens specifying which Hessians to compute.
        hessian_idx_view: View to hessian index structure.
        patch_idx_view: View to cached output index structure.
        out_cache_lens: Lens to cache location.

    Returns:
        Jaxified potential.
    """
    model_view = const_lens(model) if isinstance(model, TojaxedMliap) else model
    radius_graph_fn = GraphConstructor(
        particles=particles_view,
        systems=systems_view,
        neighborlist=neighborlist_view,
        probe=None,
    )
    composer = FullSumComposer(GraphInputConstructor(radius_graph_fn, model_view))
    return PotentialFromEnergy(
        composer=composer,
        energy_fn=tojaxed_energy,
        gradient_lens=gradient_lens,
        hessian_lens=hessian_lens,
        hessian_idx_view=hessian_idx_view,
        cache_lens=out_cache_lens,
        patch_idx_view=patch_idx_view,
    )
