# Copyright 2024-2026 Cusp AI
# SPDX-License-Identifier: Apache-2.0

"""Graph construction from atomic coordinates for potential evaluation.

This module builds molecular graphs (point clouds, hypergraphs) from
``Indexed`` particle data for potential energy evaluation. Graphs honor the
cell's per-axis ``periodic`` mask via the neighbor list, support multiple
independent systems, and allow efficient incremental construction for Monte
Carlo via probes.

Key components:

- **[PointCloud][kups.potential.common.graph.PointCloud]**: Indexed particles and systems
- **[HyperGraph][kups.potential.common.graph.HyperGraph]**: Point cloud with typed edges
- **[GraphConstructor][kups.potential.common.graph.GraphConstructor]**: Builds graphs from a degree-parametrized neighbor list
- **[GraphInputConstructor][kups.potential.common.graph.GraphInputConstructor]**: Full or incremental potential inputs
- **[merge_graph_pair_potentials][kups.potential.common.graph.merge_graph_pair_potentials]**: One pass over the neighbors for the pair terms of a sum
"""

from __future__ import annotations

from operator import itemgetter
from typing import (
    Any,
    Generic,
    Literal,
    NamedTuple,
    Protocol,
    TypeVar,
    overload,
    runtime_checkable,
)

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from kups.core import units
from kups.core.cell import AnyPeriodicity
from kups.core.data import Index, Table, WithIndices
from kups.core.data.index import SupportsSorting
from kups.core.geometry import Geometry, PositionsAndSystemIndex
from kups.core.lens import Lens, View, bind, lens
from kups.core.neighborlist import Edges, NeighborList, NeighborListPoints
from kups.core.patch import IdPatch, Patch, Probe, WithPatch
from kups.core.potential import Potential, sum_potentials, summed_terms
from kups.core.typing import (
    ExclusionId,
    HasCell,
    HasPositionsAndSystemIndex,
    InclusionId,
    ParticleId,
    SystemId,
)
from kups.core.utils.jax import astype_floating, dataclass, field, jit, tree_map
from kups.potential.common.energy import (
    FullSumComposer,
    InputConstructor,
    LocalSumComposer,
    PotentialFromEnergy,
)
from kups.potential.common.pair import PairBatch, PairEnergy, PairEnergySum, PairTerm

Params = TypeVar("Params", covariant=True)
Part = TypeVar("Part", covariant=True, bound=HasPositionsAndSystemIndex)
Sys = TypeVar("Sys", covariant=True, bound=HasCell[AnyPeriodicity])
Degree = TypeVar("Degree", bound=int)


@dataclass
class PointCloud(Generic[Part, Sys]):
    """Indexed particles and systems, the base for all graph representations.

    Generic in ``Part`` (particle data with positions and system assignment)
    and ``Sys`` (system data with cell).

    Attributes:
        particles: Indexed particle data with positions and system assignment.
        systems: Indexed system data with cell information.
    """

    particles: Table[ParticleId, Part]
    systems: Table[SystemId, Sys]

    @property
    def batch_size(self) -> int:
        return self.particles.data.system.num_labels


@dataclass
class HyperGraph(PointCloud[Part, Sys], Generic[Part, Sys, Degree]):
    """Point cloud with edges representing particle interactions.

    Generic in ``Part`` (particle data), ``Sys`` (system data), and
    ``Degree`` (number of particles per edge: 2=pairs, 3=triplets).

    Attributes:
        particles: Inherited -- indexed particle data.
        systems: Inherited -- indexed system data.
        edges: Edge connectivity with ``Index[ParticleId]`` indices and periodic shifts.
    """

    edges: Edges[Degree]

    @property
    def edge_offsets(self) -> Array:
        return self.edges.shifts

    @property
    def edge_shifts(self) -> units.Length:
        return self.edges.difference_vectors(self.particles, self.systems)

    @property
    def edge_batch_mask(self) -> Index[SystemId]:
        return self.particles[self.edges.indices[:, 0]].system

    @overload
    def sorted_by_system(
        self,
        sort_edges: bool = ...,
        *,
        return_sort_order: Literal[False] = ...,
    ) -> HyperGraph[Part, Sys, Degree]: ...
    @overload
    def sorted_by_system(
        self,
        sort_edges: bool = ...,
        *,
        return_sort_order: Literal[True],
    ) -> tuple[HyperGraph[Part, Sys, Degree], Array]: ...
    def sorted_by_system(
        self,
        sort_edges: bool = False,
        *,
        return_sort_order: bool = False,
    ) -> HyperGraph[Part, Sys, Degree] | tuple[HyperGraph[Part, Sys, Degree], Array]:
        """Sort particles by system index and remap edges accordingly.

        Args:
            sort_edges: If True, also sort edges by the system of their first
                particle.
            return_sort_order: If True, also return the sort permutation.
        """
        n = len(self.particles)
        sort_order = jnp.argsort(self.particles.data.system.raw_indices, stable=True)
        sorted_data = bind(self.particles.data).at((sort_order,)).get()
        sorted_particles = Table(
            self.particles.keys, sorted_data, _cls=self.particles.cls
        )
        # Each particle's new row, so edges follow their endpoints.
        inverse_order = Table(
            self.particles.keys,
            Index(
                self.particles.keys,
                jnp.zeros_like(sort_order).at[sort_order].set(jnp.arange(n)),
                max_count=self.edges.indices.max_count,
                _cls=self.particles.cls,
            ),
        )
        remapped_indices = inverse_order[self.edges.indices]
        sorted_edges = Edges(indices=remapped_indices, shifts=self.edges.shifts)
        if sort_edges:
            edge_systems = sorted_particles[remapped_indices[:, 0]].system
            edge_order = jnp.argsort(edge_systems.raw_indices, stable=True)
            sorted_edges = Edges(
                indices=remapped_indices[edge_order],
                shifts=sorted_edges.shifts[edge_order],
            )
        result = HyperGraph(sorted_particles, self.systems, sorted_edges)
        if return_sort_order:
            return result, sort_order
        return result


class IsParticleProbe[P: NeighborListPoints](Protocol):
    """Probe result identifying changed particles."""

    @property
    def particles(self) -> WithIndices[ParticleId, P]: ...


@runtime_checkable
class IsGraphProbe[P: NeighborListPoints, Degree: int](IsParticleProbe[P], Protocol):
    """Particle probe supplying neighbor lists for incremental graph construction."""

    @property
    def neighborlist_after(self) -> NeighborList[Degree]: ...
    @property
    def neighborlist_before(self) -> NeighborList[Degree]: ...


@dataclass
class GraphConstructor[
    State,
    Ptch: Patch[Any],
    P: NeighborListPoints,
    S: HasCell[AnyPeriodicity],
    Degree: int,
]:
    """Constructs graphs from a degree-parametrized neighbor list.

    Attributes:
        particles: View extracting ``Indexed[ParticleId, P]``.
        systems: View extracting ``Indexed[SystemId, S]`` (cell).
        neighborlist: View extracting the neighbor list implementation for the state.
        probe: Optional particle probe, which may also supply neighbor lists.
    """

    particles: View[State, Table[ParticleId, P]] = field(static=True)
    systems: View[State, Table[SystemId, S]] = field(static=True)
    neighborlist: View[State, NeighborList[Degree]] = field(static=True)
    probe: Probe[State, Ptch, IsParticleProbe[P]] | None = field(static=True)

    @jit(static_argnames=("old_graph",))
    def __call__(
        self, state: State, patch: Ptch | None, old_graph: bool = False
    ) -> HyperGraph[P, S, Degree]:
        keys = self.particles(state)
        systems = self.systems(state)

        if patch is not None and self.probe is None:
            if old_graph:
                return self(state, None, old_graph=True)
            new_state: State = patch(
                state, systems.set_data(jnp.ones(len(systems), dtype=jnp.bool_))
            )
            return self(new_state, None, old_graph=True)

        if patch is None:
            nnlist = self.neighborlist(state)
            edges = nnlist(keys, systems)
        else:
            assert self.probe is not None, "Expected probe to be set."
            probe = self.probe(state, patch)
            update = probe.particles
            indices = update.indices
            if not old_graph:
                keys = keys.update(indices, update.data)
            if isinstance(probe, IsGraphProbe):
                nnlist = (
                    probe.neighborlist_before if old_graph else probe.neighborlist_after
                )
            else:
                nnlist = self.neighborlist(state)
            edges = nnlist(keys, systems, queried_keys=indices)
        return HyperGraph(keys, systems, edges)


class GraphPotentialInput(NamedTuple, Generic[Params, Part, Sys, Degree]):
    """Input bundle for graph-based potential energy functions."""

    parameters: Params
    graph: HyperGraph[Part, Sys, Degree]


def graph_pair_energies[Params, Part: HasPositionsAndSystemIndex, Feat](
    pair: PairTerm[Params, Part, Feat],
    parameters: Params,
    graph: HyperGraph[Part, HasCell[AnyPeriodicity], Literal[2]],
    inclusion: Array,
    exclusion: Array,
) -> units.Energy:
    """Evaluate pair terms on compacted edges with their remaining group masks.

    Pairs are evaluated in the dtype of the positions.
    """
    particles = graph.particles[graph.edges.indices]
    system = particles.system[:, 0]
    valid = (
        graph.edges.indices.indices_in(graph.particles.keys) < graph.particles.size
    ).all(-1)
    valid &= system.valid_mask & jnp.equal(*Index.match(system, particles.system[:, 1]))
    shifts = graph.edge_shifts[:, 0]
    rij = units.where(valid[:, None], shifts, units.zeros_like(shifts))
    # Combining periodic geometry with pair algebra can crash the CUDA MLIR
    # fusion compiler in CSE. Preserve this boundary without changing autodiff.
    rij, r2 = jax.lax.optimization_barrier((rij, (rij**2).sum(-1)))
    pairs = PairBatch(rij, r2, system, valid, inclusion, exclusion)
    features = graph.particles.map_data(pair.features)[graph.edges.indices]

    def first(x: Array) -> Array:
        return x[:, 0]

    def second(x: Array) -> Array:
        return x[:, 1]

    return pair.evaluate(
        astype_floating(parameters, graph.particles.data.positions.dtype),
        tree_map(first, features),
        tree_map(second, features),
        pairs,
    )


@dataclass
class GraphPairEnergy[
    Params,
    Part: HasPositionsAndSystemIndex,
    Feat,
]:
    """Derive edge energies and per-system totals from a pair term.

    Graph edges already encode inclusion, exclusion and periodic-image rules.
    The pair term supplies the features, cutoff and kernel. Directed edges
    contribute half their energy to each system's total. ``fuse_pair_potentials``
    can collect the same term to share geometry and neighbor traversal with
    other pair terms.

    Attributes:
        pair: Pair term evaluated on each directed edge, one energy or a sum.
    """

    pair: PairTerm[Params, Part, Feat] = field(static=True)

    @jit
    def edge_energies(
        self,
        inp: GraphPotentialInput[Params, Part, HasCell[AnyPeriodicity], Literal[2]],
    ) -> units.Energy:
        """Evaluate the pair term on each directed edge, ignoring padded edges."""
        keep = jnp.ones(len(inp.graph.edges), dtype=bool)
        return graph_pair_energies(self.pair, inp.parameters, inp.graph, keep, keep)

    def __call__[State](
        self,
        inp: GraphPotentialInput[Params, Part, HasCell[AnyPeriodicity], Literal[2]],
    ) -> WithPatch[Table[SystemId, units.Energy], IdPatch[State]]:
        graph = inp.graph
        energies, owner = self.edge_energies(inp), graph.edge_batch_mask
        if graph.systems.size > 1:
            # Summed per particle first, so no scatter piles all edges on a few rows.
            energies = graph.edges.indices[:, 0].sum_over(energies).data
            owner = graph.particles.data.system
        system = owner.update_labels(graph.systems.keys).to_cls(graph.systems.cls)
        energies = system.sum_over(energies) / 2
        return WithPatch(energies, IdPatch[State]())


class IsGraphInput(Protocol):
    """A potential input exposing a ``graph`` of particles and systems."""

    @property
    def graph(
        self,
    ) -> PointCloud[HasPositionsAndSystemIndex, HasCell[AnyPeriodicity]]: ...


def _pointcloud_geometry(
    cloud: PointCloud[HasPositionsAndSystemIndex, HasCell[AnyPeriodicity]],
) -> Geometry:
    return Geometry(
        cloud.particles.map_data(
            lambda p: PositionsAndSystemIndex(p.positions, p.system)
        ),
        cloud.systems.map_data(lambda s: s.cell),
    )


POINTCLOUD_GEOMETRY = lens(_pointcloud_geometry)
"""Geometry adapter shared by graph, fused, and reciprocal-space inputs."""


GRAPH_GEOMETRY: Lens[IsGraphInput, Geometry] = lens(
    lambda inp: inp.graph, cls=IsGraphInput
).nest(POINTCLOUD_GEOMETRY)
"""Adapter from a graph-bearing potential input to ``Geometry``."""


@dataclass
class GraphInputConstructor[
    State,
    Ptch: Patch[Any],
    P: NeighborListPoints,
    S: HasCell[AnyPeriodicity],
    Degree: int,
    Params,
](InputConstructor[State, GraphPotentialInput[Params, P, S, Degree], Ptch]):
    """Construct full or affected graph inputs for the shared sum composers.

    A graph probe restricts proposals to affected interactions, keeping
    parameters from the current state. Without a probe, apply the patch to
    the full state before reading parameters and constructing the graph.
    ``old_input`` selects the current state in either case.

    Attributes:
        graph_constructor: Builds the full or affected graph from state and patch.
        parameter_view: View of the potential parameters.
    """

    graph_constructor: GraphConstructor[State, Ptch, P, S, Degree] = field(static=True)
    parameter_view: View[State, Params] = field(static=True)

    def __call__(
        self,
        state: State,
        patch: Ptch | None,
        old_input: bool = False,
    ) -> GraphPotentialInput[Params, P, S, Degree]:
        if patch is not None and self.graph_constructor.probe is None:
            if not old_input:
                systems = self.graph_constructor.systems(state)
                state = patch(
                    state, systems.set_data(jnp.ones(len(systems), dtype=jnp.bool_))
                )
            patch = None
        return GraphPotentialInput(
            self.parameter_view(state),
            self.graph_constructor(state, patch, old_graph=old_input),
        )


@dataclass
class _SharedPoints:
    """Neighbor-list fields of merged pair terms, with each term's own particles."""

    positions: units.Length
    system: Index[SystemId]
    inclusion: Index[InclusionId]
    exclusion: Index[ExclusionId]
    parts: tuple[NeighborListPoints, ...]


class _GraphPair[State, Gradients, Hessians, Ptch: Patch[Any]](NamedTuple):
    """A summed term that evaluates one pair energy on a full graph."""

    potential: PotentialFromEnergy[State, Any, Gradients, Hessians, Ptch]
    composer: LocalSumComposer[State, Any, Ptch] | FullSumComposer[State, Any, Ptch]
    constructor: GraphInputConstructor[State, Ptch, Any, Any, Literal[2], Any]
    pair: PairEnergy[Any, Any, Any]


def _graph_pair[State, Gradients, Hessians, Ptch: Patch[Any]](
    term: Potential[State, Gradients, Hessians, Ptch],
) -> _GraphPair[State, Gradients, Hessians, Ptch] | None:
    """Read ``term`` as a graph pair energy without probe, cache or difference."""
    if not isinstance(term, PotentialFromEnergy) or term.cache_lens is not None:
        return None
    energy, composer = term.energy_fn, term.composer
    if not isinstance(energy, GraphPairEnergy) or not isinstance(
        energy.pair, PairEnergy
    ):
        return None
    if isinstance(composer, LocalSumComposer):
        if composer.difference is not None:
            return None
    elif not isinstance(composer, FullSumComposer):
        return None
    constructor = composer.constructor
    if (
        not isinstance(constructor, GraphInputConstructor)
        or constructor.graph_constructor.probe is not None
    ):
        return None
    return _GraphPair(term, composer, constructor, energy.pair)


def _equal(a: object, b: object) -> bool:
    return jax.tree.structure(a) == jax.tree.structure(b) and all(
        bool(jnp.array_equal(x, y))
        for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True)
    )


def _groups_in_systems[K: SupportsSorting](
    system: Index[SystemId], group: Index[K]
) -> np.ndarray:
    """Number the (system, group) pairs of the particles."""
    pairs = np.stack(
        [system.indices_in(system.keys), group.indices_in(group.keys)], axis=1
    )
    return np.unique(pairs, axis=0, return_inverse=True)[1].reshape(-1)


def _same_partition(a: np.ndarray, b: np.ndarray) -> bool:
    """Whether two labelings put the same particles together."""
    joint = len(np.unique(np.stack([a, b], axis=1), axis=0))
    return joint == len(np.unique(a)) == len(np.unique(b))


def _reads_same_graph[State, Gradients, Hessians, Ptch: Patch[Any]](
    a: _GraphPair[State, Gradients, Hessians, Ptch],
    b: _GraphPair[State, Gradients, Hessians, Ptch],
    state: State,
) -> bool:
    """Whether two pair terms see the same edges and differentiate the same input."""
    if type(a.composer) is not type(b.composer):
        return False
    idx_views = a.potential.patch_idx_view, b.potential.patch_idx_view
    if (idx_views[0] is None) != (idx_views[1] is None):
        return False
    inputs: list[GraphPotentialInput[Any, Any, Any, Literal[2]]] = []
    for term in (a, b):
        graph = term.constructor.graph_constructor
        particles = graph.particles(state)
        no_edges = Edges[Literal[2]](
            Index(particles.keys, jnp.zeros((0, 2), dtype=int)), jnp.zeros((0, 1, 3))
        )
        inputs.append(
            GraphPotentialInput(
                term.constructor.parameter_view(state),
                HyperGraph(particles, graph.systems(state), no_edges),
            )
        )
    graph_a, graph_b = inputs[0].graph, inputs[1].graph
    points_a, points_b = graph_a.particles.data, graph_b.particles.data
    if graph_a.particles.keys != graph_b.particles.keys:
        return False
    for group_a, group_b in (
        (points_a.inclusion, points_b.inclusion),
        (points_a.exclusion, points_b.exclusion),
    ):
        if not _same_partition(
            _groups_in_systems(points_a.system, group_a),
            _groups_in_systems(points_b.system, group_b),
        ):
            return False
    gradients_a = a.potential.gradient_lens.get(inputs[0])
    gradients_b = b.potential.gradient_lens.get(inputs[1])
    return (
        _equal(points_a.positions, points_b.positions)
        and _equal(points_a.system, points_b.system)
        and _equal(
            graph_a.systems.map_data(lambda s: s.cell),
            graph_b.systems.map_data(lambda s: s.cell),
        )
        and _equal(gradients_a, gradients_b)
        and _equal(
            a.potential.hessian_lens.get(gradients_a),
            b.potential.hessian_lens.get(gradients_b),
        )
        and _equal(
            a.potential.hessian_idx_view(state), b.potential.hessian_idx_view(state)
        )
        and (
            idx_views[0] is None
            or idx_views[1] is None
            or _equal(idx_views[0](state), idx_views[1](state))
        )
    )


def _merge[State, Gradients, Hessians, Ptch: Patch[Any]](
    terms: list[_GraphPair[State, Gradients, Hessians, Ptch]], state: State
) -> Potential[State, Gradients, Hessians, Ptch] | None:
    """One pair pass for ``terms``, or ``None`` if no term's cutoff covers the others."""
    first = terms[0].potential
    systems_view = terms[0].constructor.graph_constructor.systems
    systems = systems_view(state)
    cutoffs = [
        Table.broadcast_to(
            term.pair.cutoffs(term.constructor.parameter_view(state)), systems
        ).data
        for term in terms
    ]
    widest = [
        term
        for term, cutoff in zip(terms, cutoffs, strict=True)
        if all(bool(jnp.all(cutoff >= other)) for other in cutoffs)
    ]
    if not widest:
        return None

    def particles(s: State) -> Table[ParticleId, _SharedPoints]:
        tables = [term.constructor.graph_constructor.particles(s) for term in terms]
        data = tables[0].data
        return tables[0].set_data(
            _SharedPoints(
                data.positions,
                data.system,
                data.inclusion,
                data.exclusion,
                tuple(table.data for table in tables),
            )
        )

    def part(k: int) -> View[_SharedPoints, NeighborListPoints]:
        # Features read the differentiated positions, as in the term's own pass.
        return lambda shared: bind(shared.parts[k], lambda p: p.positions).set(
            shared.positions
        )

    constructor = GraphInputConstructor(
        GraphConstructor(
            particles,
            systems_view,
            widest[0].constructor.graph_constructor.neighborlist,
            None,
        ),
        lambda s: tuple(term.constructor.parameter_view(s) for term in terms),
    )
    pair_sum = PairEnergySum(
        tuple(
            term.pair.with_particles(part(k)).with_parameters(itemgetter(k))
            for k, term in enumerate(terms)
        )
    )
    return PotentialFromEnergy(
        energy_fn=GraphPairEnergy(pair_sum),
        composer=bind(terms[0].composer, lambda c: c.constructor).set(constructor),
        gradient_lens=first.gradient_lens,
        hessian_lens=first.hessian_lens,
        hessian_idx_view=first.hessian_idx_view,
        cache_lens=None,
        patch_idx_view=first.patch_idx_view,
    )


def merge_graph_pair_potentials[State, Gradients, Hessians, Ptch: Patch[Any]](
    potential: Potential[State, Gradients, Hessians, Ptch], state: State
) -> Potential[State, Gradients, Hessians, Ptch]:
    """Evaluate the graph pair terms of a sum in one pass over the neighbors.

    Collects ``GraphPairEnergy`` terms from nested sums and replaces those that
    read the same graph by one ``PairEnergySum``. It uses the neighbor list of
    the term with the largest cutoff; each term keeps its own cutoff and
    parameters. The sum, its gradients and its Hessians do not change.

    Terms read the same graph if, on ``state``, their particles have the same
    positions and systems, the same inclusion and exclusion groups within each
    system, equal cells, and they differentiate the same values. A term with
    other groups keeps its own pass, as do terms with a probe or a cache and
    terms of which none has the largest cutoff in every system. The groups
    must not change after this call.

    Args:
        potential: A potential, usually a sum.
        state: A state the potential can be evaluated on.

    Returns:
        The sum with merged pair terms, or ``potential`` if nothing merges.
    """
    terms = summed_terms(potential)
    groups: list[list[tuple[int, _GraphPair[State, Gradients, Hessians, Ptch]]]] = []
    for i, term in enumerate(terms):
        pair = _graph_pair(term)
        if pair is None:
            continue
        for group in groups:
            if _reads_same_graph(group[0][1], pair, state):
                group.append((i, pair))
                break
        else:
            groups.append([(i, pair)])
    merged: dict[int, Potential[State, Gradients, Hessians, Ptch]] = {}
    dropped: set[int] = set()
    for group in groups:
        if len(group) < 2:
            continue
        one_pass = _merge([pair for _, pair in group], state)
        if one_pass is not None:
            merged[group[0][0]] = one_pass
            dropped.update(i for i, _ in group[1:])
    if not merged:
        return potential
    return sum_potentials(
        *(merged.get(i, term) for i, term in enumerate(terms) if i not in dropped)
    )
