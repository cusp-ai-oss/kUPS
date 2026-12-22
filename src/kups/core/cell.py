# Copyright 2024-2026 Cusp AI
# SPDX-License-Identifier: Apache-2.0

"""Simulation cell representations.

This module separates two concepts that other simulation codes usually
conflate into one "cell" object:

1. **[Frame][kups.core.cell.Frame]** — pure geometry. A 3D parallelepiped
   defined by three basis vectors. No periodicity, no boundary semantics.
   What ASE calls ``cell``, OpenMM calls ``boxVectors``, LAMMPS calls the
   simulation box; in crystallography the basis vectors of a periodic
   structure are conventionally called *lattice vectors*. ``Frame``
   subsumes all of these — a Frame just describes a parallelepiped, and
   the meaning (periodic-translation vector vs bounding-box edge) is
   supplied by the cell type that wraps it.

2. **[Cell][kups.core.cell.Cell]** — frame plus per-axis boundary
   semantics. Decides whether the frame is interpreted as a periodic
   unit cell or a bounding domain on each axis.

Why split: the same parallelepiped means different things in different
contexts. A 30 Å cubic frame inside a [PeriodicCell][kups.core.cell.PeriodicCell]
is a periodic unit cell — particles wrap, neighbor searches honour minimum
image. The same frame inside a [VacuumCell][kups.core.cell.VacuumCell] is
the bounding box of a finite domain — no wrapping, neighbor searches treat
it as a spatial-partitioning hint. Naming the geometry "Lattice" or "Cell"
would prejudice the reading toward the periodic case; ``Frame`` is
boundary-condition-agnostic and reads equally honestly in both.

## Frame implementations

- [OrthogonalFrame][kups.core.cell.OrthogonalFrame] — 3 DOF, axes-aligned
  parallelepiped parameterized by side lengths. Diagonal fast paths for
  volume, inverse, and coordinate transforms.
- [TriclinicFrame][kups.core.cell.TriclinicFrame] — 6 DOF, general
  parallelepiped parameterized by the lower-triangular elements of the
  basis matrix.
- [MaterializedFrame][kups.core.cell.MaterializedFrame] — caches
  ``vectors``, ``inverse_vectors``, and ``volume`` as concrete arrays.
  Produced by [`Frame.materialize`][kups.core.cell.Frame.materialize];
  useful when the same frame is queried many times or when the inverse
  needs to be cached across a JIT boundary.

Both expose [`vectors`][kups.core.cell.Frame.vectors] (the basis matrix —
this is what crystallography calls *lattice vectors*),
[`inverse_vectors`][kups.core.cell.Frame.inverse_vectors],
[`volume`][kups.core.cell.Frame.volume],
[`perpendicular_lengths`][kups.core.cell.Frame.perpendicular_lengths],
[`to_fractional`][kups.core.cell.Frame.to_fractional] /
[`to_real`][kups.core.cell.Frame.to_real] coordinate transforms, plus
[`tile`][kups.core.cell.Frame.tile] for per-axis multiplicity tiling and
``__mul__`` for uniform scaling.

## Cell implementations

- [PeriodicCell][kups.core.cell.PeriodicCell] — all three axes periodic
  (literal ``(True, True, True)``). The frame is the unit cell of a
  periodic crystal or fluid.
- [VacuumCell][kups.core.cell.VacuumCell] — all three axes open (literal
  ``(False, False, False)``). The frame is the bounding parallelepiped
  of a finite simulation domain.

[Cell][kups.core.cell.Cell] is generic over the periodicity literal ``P``
so consumers can narrow statically on the boundary axis. An Ewald path
that requires periodic boundaries declares ``Cell[Periodic3D]`` and
pyright rejects ``VacuumCell`` at the call site:

```python
def ewald(cell: Cell[Periodic3D]) -> Energy: ...
ewald(PeriodicCell(frame))   # OK
ewald(VacuumCell(frame))     # pyright: "Vacuum is not assignable to Periodic3D"
```

Cell re-exposes the frame's geometric properties as passthrough so callers
can write ``cell.volume``, ``cell.vectors`` etc. without going through
``cell.frame``. For frame-specific fields (``OrthogonalFrame.lengths``,
``TriclinicFrame.tril`` / ``angles``), narrow with isinstance:

```python
frame = cell.frame
assert isinstance(frame, OrthogonalFrame)
side_lengths = frame.lengths
```

The same Frame instance can be wrapped in either cell type:

```python
frame = OrthogonalFrame(lengths=jnp.array([20., 20., 20.]) * u.angstrom)
PeriodicCell(frame)   # 20 Å cubic crystal — particles wrap
VacuumCell(frame)     # 20 Å bounding box of a cluster — no wrap
```

## Convention

Frame vectors follow the row convention: ``r_real = r_frac @ frame.vectors``.
"""

from __future__ import annotations

import abc
import functools
import math
from collections.abc import Callable
from enum import Enum
from functools import partial
from typing import (
    Any,
    Generic,
    Literal,
    Protocol,
    Self,
    TypeGuard,
    TypeVar,
    cast,
    overload,
    override,
)

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.flatten_util import ravel_pytree

from kups.core import units
from kups.core.data import Sliceable
from kups.core.lens import Lens, bind
from kups.core.units import magnitudes
from kups.core.utils.jax import (
    dataclass,
    field,
    jit,
    no_post_init,
    skip_post_init_if_disabled,
)
from kups.core.utils.math import (
    DiagonalSquareMatrix,
    GeneralSquareMatrix,
    LowerTriangularSquareMatrix,
    SquareMatrix,
    logm,
    triangular_3x3_expm,
    triangular_3x3_from_tril,
    triangular_3x3_logm,
)

_P = TypeVar("_P", bound=tuple[bool, bool, bool], covariant=True)


class CoordinateSpace(Enum):
    """Enumeration for coordinate systems.

    Attributes:
        REAL: Cartesian coordinates (a length quantity).
        FRACTIONAL: Scaled coordinates in [0, 1) relative to frame vectors.
    """

    REAL = "real"
    FRACTIONAL = "fractional"


type Periodic3D = tuple[Literal[True], Literal[True], Literal[True]]
type Vacuum = tuple[Literal[False], Literal[False], Literal[False]]

type SlabXY = tuple[Literal[True], Literal[True], Literal[False]]
type SlabXZ = tuple[Literal[True], Literal[False], Literal[True]]
type SlabYZ = tuple[Literal[False], Literal[True], Literal[True]]
type Slab2D = SlabXY | SlabXZ | SlabYZ

type WireX = tuple[Literal[True], Literal[False], Literal[False]]
type WireY = tuple[Literal[False], Literal[True], Literal[False]]
type WireZ = tuple[Literal[False], Literal[False], Literal[True]]
type Wire1D = WireX | WireY | WireZ

type AnyPeriodicity = tuple[bool, bool, bool]


class TriclinicMap(Protocol):
    """Mapping that takes positions in an arbitrary frame and returns them
    in the lower-triangular triclinic frame produced by
    [to_lower_triangular][kups.core.cell.to_lower_triangular]."""

    def __call__(self, r: units.Length, /) -> units.Length: ...


class Frame(Protocol):
    """3D parallelepiped geometry, no periodicity attached.

    A Frame is a pure geometric container — three basis vectors that span
    a parallelepiped in 3D space. It does not commit to whether those
    vectors represent periodic translations or just bounding-box edges;
    that distinction is supplied by the [Cell][kups.core.cell.Cell] type
    that wraps a Frame.

    In crystallography these basis vectors are conventionally called
    "lattice vectors". They are exposed here under the name
    [`vectors`][kups.core.cell.Frame.vectors] because the crystallographic
    label implies a periodic interpretation that does not apply to all
    Frame uses (e.g. the bounding box of a vacuum simulation).

    The parameterised implementations subclass
    [BaseFrame][kups.core.cell.BaseFrame], which implements every operation
    derivable from [`vectors`][kups.core.cell.Frame.vectors]:

    - [OrthogonalFrame][kups.core.cell.OrthogonalFrame]: 3 DOF (lengths).
    - [TriclinicFrame][kups.core.cell.TriclinicFrame]: 6 DOF (lower-triangular).

    [MaterializedFrame][kups.core.cell.MaterializedFrame] stores the basis
    matrix, inverse and volume directly and implements this interface without
    going through ``BaseFrame``.

    A *gradient frame* is a frame of the same type whose parameters hold
    ``dE/dθ`` rather than ``θ``, as differentiating an energy with respect to a
    frame returns it. Its leaves carry their true dimensions at runtime, while
    the static field types still name the primal's; reading one as ``dE/dh``
    goes through [`vectors_gradient`][kups.core.cell.Frame.vectors_gradient],
    which holds the casts that reconcile the two.
    """

    @property
    def vectors(self) -> units.Length:
        """Basis vectors of the parallelepiped, shape ``(..., 3, 3)``.

        Rows are the basis vectors. Lower-triangular by convention so that
        ``v[0]`` lies along x, ``v[1]`` in the xy-plane, ``v[2]`` general.
        Crystallography calls this matrix the *lattice vectors*.
        """
        ...

    @property
    def inverse_vectors(self) -> units.Wavenumber:
        """Matrix inverse of [`vectors`][kups.core.cell.Frame.vectors],
        used to convert real-space coordinates to fractional, shape
        ``(..., 3, 3)``."""
        ...

    @property
    def matrix(self) -> SquareMatrix:
        """Static structure of [`vectors`][kups.core.cell.Frame.vectors] used to
        dispatch the geometric primitives (inverse, volume, transforms) onto the
        matching fast path. ``LOWER_TRIANGULAR`` / ``DIAGONAL`` keep the triangular
        and diagonal forms; ``GENERAL`` falls back to dense ``3x3`` algebra."""
        ...

    @property
    def unit(self) -> units.LengthUnit:
        """The length unit [`matrix`][kups.core.cell.Frame.matrix] holds magnitudes in."""
        ...

    @property
    def reference_vectors(self) -> units.Length:
        """Fixed reference basis for deformation-relative atom coordinates,
        shape ``(..., 3, 3)``. The identity for directly-parameterised frames
        (so atom DOFs are fractional); a frame that parameterises a deformation
        of a stored reference (e.g. [DeformedFrame][kups.core.cell.DeformedFrame])
        returns that reference, conditioning the DOFs against it."""
        ...

    @property
    def volume(self) -> units.Volume:
        """Volume of the parallelepiped, shape ``(...)``."""
        ...

    @property
    def perpendicular_lengths(self) -> units.Length:
        """Perpendicular distance between opposing faces, per axis,
        shape ``(..., 3)``. Used by neighbor-list cutoff checks and by
        [min_multiplicity][kups.core.cell.min_multiplicity]."""
        ...

    def to_fractional(self, r: units.Length) -> Array:
        """Convert real-space coordinates to fractional, shape ``(..., 3)``."""
        ...

    def to_real(self, r_frac: Array) -> units.Length:
        """Convert fractional coordinates to real-space, shape ``(..., 3)``."""
        ...

    def __mul__(self, other: Array | float | int) -> Self:
        """Uniformly scale all basis vectors by ``other``."""
        ...

    def tile(self, multiplicities: tuple[int, int, int]) -> Self:
        """Per-axis integer scaling. Used by
        [make_supercell][kups.core.cell.make_supercell] to build supercells."""
        ...

    @classmethod
    def from_matrix(cls, vecs: units.Length) -> Self:
        """Construct from a ``(..., 3, 3)`` basis matrix.

        Projects the input onto the frame's parameter space — entries
        not represented by the parameterisation are discarded
        (``OrthogonalFrame`` keeps the diagonal; ``TriclinicFrame``
        keeps the lower-triangular block). Used to wrap a generic
        ``∂E/∂h`` matrix back into the same frame type as an input cell.
        """
        ...

    def materialize(self) -> MaterializedFrame:
        """Return a [MaterializedFrame][kups.core.cell.MaterializedFrame]
        with ``vectors``, ``inverse_vectors`` and ``volume`` evaluated
        and stored as concrete arrays.

        Use this to avoid recomputing the inverse and determinant when
        the same frame is queried many times, or to lift these arrays
        across a JIT boundary so downstream callers don't need to know
        the frame's parametrisation.

        Requires at least one leading batch dim so that ``vectors``
        ``(B, ..., 3, 3)``, ``inverse_vectors`` ``(B, ..., 3, 3)`` and
        ``volume`` ``(B, ...)`` share a leading axis (see
        [MaterializedFrame][kups.core.cell.MaterializedFrame]).
        """
        ...

    def parameter_gradient(self, vectors_grad: units.Force) -> Self:
        """Pull a cartesian ``∂E/∂h`` matrix back onto the frame's parameter
        space, returning a same-type frame whose parameter leaves hold
        ``∂E/∂θ``.

        Implements ``∂E/∂θ = Jᵀ·∂E/∂h`` with ``J = ∂vectors/∂θ`` via the
        vector-Jacobian product of [`vectors`][kups.core.cell.Frame.vectors].
        General for any parameterisation — the vjp linearises at the current
        parameters, so it is correct even when ``vectors`` is a nonlinear
        function of the parameters. Inverse of
        [`vectors_gradient`][kups.core.cell.Frame.vectors_gradient].
        """
        ...

    def vectors_gradient(self, parameter_grad: Frame) -> units.Force:
        """Map a parameter-space gradient frame (``parameter_grad`` holding
        ``∂E/∂θ`` in its parameter leaves) to the cartesian ``∂E/∂h`` matrix,
        shape ``(..., 3, 3)``.

        Implements ``vec(∂E/∂h) = (Jᵀ)⁺·∂E/∂θ`` with ``J = ∂vectors/∂θ`` — the
        pseudo-inverse of the Jacobian, evaluated at this frame's parameters.
        For a parameterisation whose ``vectors`` map is linear with orthonormal
        Jacobian (``TriclinicFrame``, ``OrthogonalFrame``) this reduces to
        reconstructing the matrix from the gradient frame; the general path
        covers nonlinear parameterisations. Inverse of
        [`parameter_gradient`][kups.core.cell.Frame.parameter_gradient].
        """
        ...


class BaseFrame(Frame, abc.ABC):
    """Abstract base implementing every [Frame][kups.core.cell.Frame]
    operation that derives purely from
    [`vectors`][kups.core.cell.Frame.vectors].

    Concrete frames subclass ``BaseFrame`` and supply only their
    parameterisation — the ``vectors`` primitive plus
    [`from_matrix`][kups.core.cell.Frame.from_matrix],
    [`tile`][kups.core.cell.Frame.tile] and ``__mul__``. The lower-triangular
    convention shared by all frames lets the basis inverse, volume,
    perpendicular lengths, and coordinate transforms be computed here once via
    the triangular fast paths in
    [kups.core.utils.math][kups.core.utils.math]. Subclasses may override any
    of these with cheaper specialised forms (e.g. ``OrthogonalFrame``'s
    diagonal paths).

    Mirrors the [Lens][kups.core.lens.Lens] /
    [BaseLens][kups.core.lens.BaseLens] split: ``Frame`` is the structural
    interface, ``BaseFrame`` the shared implementation.
    """

    @property
    @override
    def unit(self) -> units.LengthUnit:
        return _length_unit(self.vectors)

    @classmethod
    @abc.abstractmethod
    @override
    def from_matrix(cls, vecs: units.Length) -> Self: ...

    @abc.abstractmethod
    @override
    def tile(self, multiplicities: tuple[int, int, int]) -> Self: ...

    @abc.abstractmethod
    @override
    def __mul__(self, other: Array | float | int) -> Self: ...

    @property
    @override
    def matrix(self) -> SquareMatrix:
        # Conservative default: any frame without an explicit structure is
        # correct (just not fast) under the general dense paths.
        return GeneralSquareMatrix(magnitudes(self.vectors))

    @property
    @override
    def inverse_vectors(self) -> units.Wavenumber:
        return self.matrix.inverse().array / self.unit

    @property
    @override
    def reference_vectors(self) -> units.Length:
        # No stored reference: atom DOFs are fractional. DeformedFrame overrides.
        return (
            jnp.broadcast_to(jnp.eye(3, dtype=self.vectors.dtype), self.vectors.shape)
            * self.unit
        )

    @property
    @override
    def volume(self) -> units.Volume:
        return jnp.abs(self.matrix.det()) * self.unit**3

    @property
    @override
    @jit
    def perpendicular_lengths(self) -> units.Length:
        v = self.vectors
        a, b, c = v[..., 0, :], v[..., 1, :], v[..., 2, :]
        vol = self.volume
        Lx = vol / units.norm(units.cross(b, c), axis=-1)
        Ly = vol / units.norm(units.cross(a, c), axis=-1)
        Lz = vol / units.norm(units.cross(a, b), axis=-1)
        return units.stack([Lx, Ly, Lz], axis=-1)

    @override
    def to_fractional(self, r: units.Length) -> Array:
        return self.matrix.inverse().matmul(r / self.unit)

    @override
    def to_real(self, r_frac: Array) -> units.Length:
        return self.matrix.matmul(r_frac) * self.unit

    @override
    @jit
    def materialize(self) -> MaterializedFrame:
        matrix = self.matrix
        # Otherwise XLA recomputes them inside every consumer, such as a
        # per-particle gather.
        det, inv = jax.lax.optimization_barrier((matrix.det(), matrix.inverse()))
        return MaterializedFrame(
            self.matrix, inv, jnp.abs(det) * self.unit**3, self.unit
        )

    @override
    @jit
    def parameter_gradient(self, vectors_grad: units.Force) -> Self:
        return _pull_back(self, vectors_grad)

    @override
    @jit
    def vectors_gradient(self, parameter_grad: Frame) -> units.Force:
        def single(frame: Frame, grad: Frame) -> Array:
            theta, unravel = ravel_pytree(frame)
            g_theta, _ = ravel_pytree(grad)

            # ``vectors`` labels its result, and jacfwd differentiates magnitudes.
            def vector_magnitudes(p: Array) -> Array:
                return magnitudes(unravel(p).vectors.rebase())

            jac = jax.jacfwd(vector_magnitudes)(theta)
            # vec(∂E/∂h) = (Jᵀ)⁺·∂E/∂θ; lstsq on the wide ``Jᵀ`` gives the
            # min-norm solution, i.e. the pseudo-inverse.
            vec_grad = jnp.linalg.lstsq(jac.reshape(9, theta.shape[0]).T, g_theta)[0]
            return vec_grad.reshape(3, 3)

        fn = single
        for _ in range(self.vectors.ndim - 2):
            fn = jax.vmap(fn)
        with no_post_init():
            # ravel_pytree, jacfwd and lstsq act on magnitudes, so both frames are
            # expressed in the active base and the result is read in it: dE/dh is
            # a force.
            return units.from_dim(
                fn(_active_base(self), _active_base(parameter_grad)), units.FORCE
            )


class LinearFrame(BaseFrame, abc.ABC):
    """Abstract base for frames whose ``vectors`` map is linear with orthonormal
    Jacobian (e.g. ``OrthogonalFrame``, ``TriclinicFrame``).

    For these frames, the parameter-space gradient to cartesian gradient map
    reduces to reconstructing the matrix from the parameter leaves, so we
    can skip the general pseudo-inverse path in
    [BaseFrame.vectors_gradient][kups.core.cell.BaseFrame.vectors_gradient] and
    just return the reconstructed matrix directly.
    """

    @override
    def vectors_gradient(self, parameter_grad: Frame) -> units.Force:
        # The gradient frame's matrix is dE/dh itself; its static type names the
        # primal's lengths.
        return cast(units.Force, parameter_grad.vectors)


def _active_base[T](tree: T) -> T:
    """``tree`` with every quantity leaf re-expressed in the active base.

    Args:
        tree: A pytree whose leaves may carry dimensions.

    Returns:
        The same structure; plain leaves pass through.
    """

    def rebase_leaf(x: object) -> object:
        return x.rebase() if units.is_quantity(x) else x

    return units.tree_map(rebase_leaf, tree)


def _require_length(name: str, value: units.Length) -> None:
    """Reject anything but a length, or a gradient frame's ``dE/dh``.

    Args:
        name: The field, for the error message.
        value: The value the frame was built with.

    Raises:
        TypeError: If ``value`` is not a quantity.
        units.DimensionError: If ``value`` is neither a length nor a force.
    """
    if not units.is_quantity(value):
        raise TypeError(
            f"{name} must be a length quantity; multiply plain magnitudes by "
            "their unit, e.g. u.angstrom."
        )
    if (dim := units.dim_of(value)) not in (units.LENGTH, units.FORCE):
        raise units.DimensionError(
            f"{name}: expected a length, got one in {units.base_of(value).symbol(dim)}"
        )


def _unchecked(frame: object) -> None:
    """Accept a frame a pytree transform rebuilt, whatever its leaves hold.

    Transforms map leaves freely, e.g. to the magnitudes an optimizer state
    keeps, so only direct construction requires quantities.
    """
    del frame


@functools.cache
def _base_length_unit(base: units.BaseSystem) -> units.LengthUnit:
    """The unit of length ``base`` stores magnitudes in.

    Args:
        base: The base system.

    Returns:
        One unit of length sized by ``base``.
    """
    return units.from_dim(1.0, units.LENGTH, base).unit


def _active_length_unit() -> units.LengthUnit:
    """The length unit of the active base.

    Returns:
        The base's length unit, which plain magnitudes are read in.
    """
    return _base_length_unit(units.active_base())


def _pull_back[F: Frame | MaterializedFrame](frame: F, vectors_grad: units.Force) -> F:
    """dE/dθ for each parameter, from differentiating ⟨dE/dh, h(θ)⟩.

    Each gradient carries its parameter's own dimension. Systems are
    independent, so summing over a batched frame leaves each one's untouched.
    """

    def contracted(f: F) -> units.Energy:
        return units.sum(f.vectors * vectors_grad)

    return units.grad(contracted)(frame)


def _length_unit(vectors: units.Length) -> units.LengthUnit:
    """The base length unit of ``vectors``, readable inside ``jit``.

    The unit is derived from the quantity's static base, so a traced quantity
    yields it too.

    Args:
        vectors: A length-dimensioned quantity.

    Returns:
        The length unit its magnitudes are expressed in.
    """
    return _base_length_unit(units.base_of(vectors))


def _build_vectors(lengths: units.Length, angles: Array) -> units.Length:
    """Construct a lower-triangular 3x3 matrix from crystallographic parameters.

    Uses the standard convention where the first vector lies along x, the
    second in the xy-plane, and the third completes the cell.
    """
    a, b, c = lengths[..., 0], lengths[..., 1], lengths[..., 2]
    alpha_rad, beta_rad, gamma_rad = (
        jnp.radians(angles[..., 0]),
        jnp.radians(angles[..., 1]),
        jnp.radians(angles[..., 2]),
    )

    cos_a, cos_b, cos_g = jnp.cos(alpha_rad), jnp.cos(beta_rad), jnp.cos(gamma_rad)
    sin_g = jnp.sin(gamma_rad)

    c2z = (
        c
        * jnp.sqrt(1 - cos_a**2 - cos_b**2 - cos_g**2 + 2 * cos_a * cos_b * cos_g)
        / sin_g
    )

    zero = units.zeros_like(a)
    return units.stack(
        [
            units.stack([a, zero, zero], axis=-1),
            units.stack([b * cos_g, b * sin_g, zero], axis=-1),
            units.stack([c * cos_b, c * (cos_a - cos_b * cos_g) / sin_g, c2z], axis=-1),
        ],
        axis=-2,
    )


@dataclass
class TriclinicFrame(LinearFrame, Sliceable):
    """General triclinic [Frame][kups.core.cell.Frame] with 6 degrees of freedom.

    Stores the 6 independent elements of the lower-triangular basis matrix.
    Vectors are a linear function of these parameters, making them suitable
    for gradient-based optimization (e.g. NPT cell-vector relaxation).

    Use this when the simulation domain has non-orthogonal axes
    (monoclinic / triclinic crystals, sheared MD boxes). For axis-aligned
    domains, [OrthogonalFrame][kups.core.cell.OrthogonalFrame] is cheaper.

    Inherits the basis inverse, perpendicular lengths, coordinate transforms,
    and ``materialize`` from [BaseFrame][kups.core.cell.BaseFrame]; supplies
    the ``vectors`` map, a cheap diagonal-product ``volume``, and the
    crystallographic readouts.

    Attributes:
        tril: Lower-triangular elements ``[L00, L10, L11, L20, L21, L22]``,
            shape ``(..., 6)``. The basis matrix is::

                [[L00,   0,   0],
                 [L10, L11,   0],
                 [L20, L21, L22]]
    """

    tril: units.Length

    _unflatten_post_init = _unchecked

    @skip_post_init_if_disabled
    def __post_init__(self) -> None:
        _require_length("TriclinicFrame.tril", self.tril)

    @property
    @override
    def unit(self) -> units.LengthUnit:
        return _length_unit(self.tril)

    @classmethod
    @override
    def from_matrix(cls, vecs: units.Length) -> TriclinicFrame:
        """Construct from a lower-triangular basis matrix, shape ``(..., 3, 3)``.

        Projects the input onto the 6-parameter lower-triangular space by
        keeping its lower triangle. Distinct from
        [`parameter_gradient`][kups.core.cell.Frame.parameter_gradient], which
        pulls a gradient cotangent back rather than a primal matrix.
        """
        return cls(vecs[..., *np.tril_indices(3)])

    @classmethod
    def from_lengths_and_angles(
        cls, lengths: units.Length, angles: Array
    ) -> TriclinicFrame:
        """Construct from crystallographic parameters.

        Args:
            lengths: Lattice lengths ``[a, b, c]``, shape ``(..., 3)``.
            angles: Lattice angles ``[alpha, beta, gamma]`` in degrees, shape ``(..., 3)``.
                alpha = angle(b, c), beta = angle(a, c), gamma = angle(a, b).
        """
        return cls.from_matrix(_build_vectors(lengths, angles))

    @property
    @override
    def matrix(self) -> SquareMatrix:
        return LowerTriangularSquareMatrix(magnitudes(self.vectors))

    @property
    @override
    def vectors(self) -> units.Length:
        return units.apply(triangular_3x3_from_tril, self.tril)

    @property
    @override
    def volume(self) -> units.Volume:
        return units.absolute(self.tril[..., 0] * self.tril[..., 2] * self.tril[..., 5])

    @property
    def lengths(self) -> units.Length:
        return units.norm(self.vectors, axis=-1)

    @property
    def angles(self) -> Array:
        v = self.vectors
        a, b, c = v[..., 0, :], v[..., 1, :], v[..., 2, :]
        la, lb, lc = (
            units.norm(a, axis=-1),
            units.norm(b, axis=-1),
            units.norm(c, axis=-1),
        )
        cos_alpha = jnp.clip(units.sum(b * c, axis=-1) / (lb * lc), -1.0, 1.0)
        cos_beta = jnp.clip(units.sum(a * c, axis=-1) / (la * lc), -1.0, 1.0)
        cos_gamma = jnp.clip(units.sum(a * b, axis=-1) / (la * lb), -1.0, 1.0)
        return jnp.degrees(
            jnp.stack(
                [jnp.arccos(cos_alpha), jnp.arccos(cos_beta), jnp.arccos(cos_gamma)],
                axis=-1,
            )
        )

    @override
    def tile(self, multiplicities: tuple[int, int, int]) -> Self:
        m = jnp.asarray(multiplicities)
        scale = jnp.array([m[0], m[1], m[1], m[2], m[2], m[2]])
        return type(self)(self.tril * scale)

    @override
    def __mul__(self, other: Array | float | int) -> Self:
        return type(self)(self.tril * jnp.asarray(other)[..., None])


def _broadcast_cell_factor(
    cell_factor: float | units.Measured, like: Array
) -> units.Measured:
    """Align a scalar / per-system ``cell_factor`` with ``like``'s axes.

    Appends trailing singleton axes so a per-system ``(B,)`` value lines up with
    ``like``'s leading axis (not its last) and broadcasts against the trailing axes
    in arithmetic. The result is left at this minimal shape rather than materialised
    to ``like.shape``, so ``cell_factor`` stays a small leaf instead of inflating
    into ``like``'s trailing dimensions.
    """

    def align(cf: Array) -> Array:
        cf = jnp.asarray(cf, like.dtype)
        cf = cf.reshape(cf.shape + (1,) * (like.ndim - cf.ndim))
        return jnp.broadcast_to(cf, (like.shape[0], *cf.shape[1:]))

    return units.apply(align, cell_factor)


@dataclass
class LogTriclinicFrame(BaseFrame, Sliceable):
    """Triclinic [Frame][kups.core.cell.Frame] parameterised in the matrix log.

    Stores the 6 lower-triangular elements of a matrix ``A``; the basis vectors
    are ``expm(A)``. Because ``A`` is lower-triangular, ``expm(A)`` is too (its
    diagonal is ``exp`` of ``A``'s diagonal), so the lower-triangular convention
    shared by every other frame is preserved.

    The exponential map is unconstrained: any ``A`` yields a basis with strictly
    positive volume ``exp(tr A)``, so gradient-based cell relaxation in ``A`` never
    has to guard against a collapsing or inverting cell. Unlike
    [TriclinicFrame][kups.core.cell.TriclinicFrame], ``vectors`` is a *nonlinear*
    function of the parameters, so the parameter/cartesian gradient maps use the
    general inverse-Jacobian path on [BaseFrame][kups.core.cell.BaseFrame] rather
    than a constant-Jacobian shortcut.

    Attributes:
        tril: Lower-triangular elements ``[A00, A10, A11, A20, A21, A22]`` of
            ``A``, shape ``(..., 6)``.
        cell_factor: Stiffening factor (ASE's ``exp_cell_factor``) so that
            ``vectors = expm(A / cell_factor)`` and the gradient w.r.t. ``A``
            carries a ``1 / cell_factor`` factor. ``A`` takes its dimension: a
            length makes ``A`` a length and its gradient a force. A stop-gradient
            leaf that shares ``tril``'s leading axis and broadcasts against it,
            ``(B, 1)`` for ``B`` systems.
        length_unit: Unit the logarithm was taken in, which is what ``vectors``
            multiplies back in. Defaults to the length the active base pins.
    """

    tril: units.Measured
    cell_factor: units.Measured
    length_unit: units.LengthUnit = field(
        static=True, default_factory=_active_length_unit
    )

    @property
    @override
    def unit(self) -> units.LengthUnit:
        """The length unit the logarithm was taken in."""
        return self.length_unit

    @classmethod
    def from_frame(
        cls, frame: Frame, *, cell_factor: float | units.Measured = 1.0
    ) -> Self:
        return cls.from_matrix(frame.vectors, cell_factor=cell_factor)

    @classmethod
    @override
    def from_matrix(
        cls, vecs: units.Length, *, cell_factor: float | units.Measured = 1.0
    ) -> Self:
        """Construct from a lower-triangular basis matrix ``L`` (positive
        diagonal), shape ``(..., 3, 3)``, storing ``A = cell_factor * logm(L)`` so
        that ``vectors == expm(A / cell_factor) == L``."""
        v = magnitudes(vecs)
        tril = triangular_3x3_logm(v)[..., *np.tril_indices(3)]
        cf = _broadcast_cell_factor(cell_factor, tril)
        return cls(tril * cf, cf, _length_unit(vecs))

    @property
    def generator(self) -> Array:
        """``A / cell_factor``, dimensionless; ``cell_factor`` is held fixed."""
        return units.magnitudes(self.tril / jax.lax.stop_gradient(self.cell_factor))

    @property
    @override
    def matrix(self) -> SquareMatrix:
        # expm of a lower-triangular A is lower-triangular.
        A = triangular_3x3_from_tril(self.generator)
        return LowerTriangularSquareMatrix(triangular_3x3_expm(A=A))

    @property
    @override
    def vectors(self) -> units.Length:
        return self.matrix.array * self.unit

    @property
    @override
    def volume(self) -> units.Volume:
        # det(expm(B)) = exp(tr B); B's diagonal is at tril indices 0, 2, 5.
        B = self.generator
        return jnp.exp(B[..., 0] + B[..., 2] + B[..., 5]) * self.unit**3

    @override
    def tile(self, multiplicities: tuple[int, int, int]) -> Self:
        # Per-axis row scaling has no closed form in A (diag(m) does not commute
        # with A), so scale the basis matrix and re-take the log.
        m = jnp.asarray(multiplicities)
        return type(self).from_matrix(
            self.vectors * m[:, None], cell_factor=self.cell_factor
        )

    @override
    def __mul__(self, other: Array | float | int) -> Self:
        # Uniform scaling commutes: expm(B + log(s) I) = s * expm(B) for B = A / cf,
        # so add log(s) to B's diagonal elements (tril indices 0, 2, 5).
        log_scale = jnp.log(jnp.asarray(other))[..., None]
        diagonal = jnp.array([1.0, 0.0, 1.0, 0.0, 0.0, 1.0])
        return type(self)(
            self.cell_factor * (self.generator + log_scale * diagonal),
            self.cell_factor,
            self.length_unit,
        )


@dataclass
class MatrixLogFrame(BaseFrame, Sliceable):
    """Full-3×3 matrix-log [Frame][kups.core.cell.Frame]: ``vectors = expm(A / cf)``.

    The ``GENERAL`` sibling of [LogTriclinicFrame][kups.core.cell.LogTriclinicFrame]:
    stores a full ``(..., 3, 3)`` generator ``A`` and exponentiates the *whole*
    matrix (not just a lower-triangular block), so ``vectors`` can be a rotated /
    sheared cell. The matrix exponential is the principal one; its vjp is the
    ``expm_frechet`` adjoint, so the inherited
    [`parameter_gradient`][kups.core.cell.Frame.parameter_gradient] /
    [`vectors_gradient`][kups.core.cell.Frame.vectors_gradient] are exact with no
    custom rule.

    Used as the deformation of a [DeformedFrame][kups.core.cell.DeformedFrame]
    (build with [from_frame][kups.core.cell.DeformedFrame.from_frame] passing
    ``deformation=MatrixLogFrame``) to express the full-``3x3`` Frechet basis.

    Attributes:
        log_matrix: Generator ``A``, shape ``(..., 3, 3)``.
        cell_factor: Stiffening factor (ASE's ``exp_cell_factor``) so that
            ``vectors = expm(A / cell_factor)``. ``A`` takes its dimension: a
            length makes ``A`` a length and its gradient a force. A stop-gradient
            leaf that shares ``log_matrix``'s leading axis and broadcasts against
            it, ``(B, 1, 1)`` for ``B`` systems.
        length_unit: Unit the logarithm was taken in, which is what ``vectors``
            multiplies back in. Defaults to the length the active base pins.
    """

    log_matrix: units.Measured
    cell_factor: units.Measured
    length_unit: units.LengthUnit = field(
        static=True, default_factory=_active_length_unit
    )

    @property
    @override
    def unit(self) -> units.LengthUnit:
        """The length unit the logarithm was taken in."""
        return self.length_unit

    @classmethod
    @override
    def from_matrix(
        cls, vecs: units.Length, *, cell_factor: float | units.Measured = 1.0
    ) -> Self:
        """Construct from an arbitrary basis matrix via the general (eig-based)
        [logm][kups.core.utils.math.logm], shape ``(..., 3, 3)``.

        For an *arbitrary* matrix; inaccurate for repeated eigenvalues (defective
        matrices). Use [from_lower_triangular][kups.core.cell.MatrixLogFrame.from_lower_triangular]
        for the reference cell, whose diagonal can repeat.
        """
        log_matrix = logm(magnitudes(vecs)).real
        cf = _broadcast_cell_factor(cell_factor, log_matrix)
        return cls(log_matrix * cf, cf, _length_unit(vecs))

    @classmethod
    def from_lower_triangular(
        cls, vecs: units.Length, *, cell_factor: float | units.Measured = 1.0
    ) -> Self:
        """Construct from a lower-triangular basis matrix (positive diagonal) via the
        exact [triangular_3x3_logm][kups.core.utils.math.triangular_3x3_logm].

        The closed-form triangular log is exact even for repeated diagonal entries
        (cubic / tetragonal cells), unlike the eig-based
        [from_matrix][kups.core.cell.MatrixLogFrame.from_matrix].
        """
        log_matrix = triangular_3x3_logm(magnitudes(vecs))
        cf = _broadcast_cell_factor(cell_factor, log_matrix)
        return cls(log_matrix * cf, cf, _length_unit(vecs))

    @property
    def generator(self) -> Array:
        """``A / cell_factor``, dimensionless; ``cell_factor`` is held fixed."""
        return units.magnitudes(
            self.log_matrix / jax.lax.stop_gradient(self.cell_factor)
        )

    @property
    @override
    def matrix(self) -> SquareMatrix:
        fn = jax.scipy.linalg.expm
        for _ in range(self.log_matrix.ndim - 2):
            fn = jax.vmap(fn)
        return GeneralSquareMatrix(fn(self.generator))

    @property
    @override
    def vectors(self) -> units.Length:
        return self.matrix.array * self.unit

    @override
    def tile(self, multiplicities: tuple[int, int, int]) -> Self:
        m = jnp.asarray(multiplicities)
        return type(self).from_matrix(
            self.vectors * m[:, None], cell_factor=self.cell_factor
        )

    @override
    def __mul__(self, other: Array | float | int) -> Self:
        return type(self).from_matrix(
            self.vectors * jnp.asarray(other)[..., None, None],
            cell_factor=self.cell_factor,
        )


@dataclass
class DeformedFrame(BaseFrame, Sliceable):
    """[Frame][kups.core.cell.Frame] parameterised as a differentiable deformation
    of a fixed reference frame: ``vectors = base @ deformation``.

    ``base`` is held fixed (stop-gradient); only ``deformation``'s parameters are
    optimised. Right-multiplication deforms Cartesian space, so atoms at fixed
    fractional coordinates ride the cell; ``vectors`` stays lower-triangular for a
    lower-triangular deformation. The
    deformation frame chooses the parameterisation: a
    [LogTriclinicFrame][kups.core.cell.LogTriclinicFrame] gives the unconstrained
    matrix-exponential map of ASE's ``FrechetCellFilter`` (build with
    [from_frame][kups.core.cell.DeformedFrame.from_frame]); a
    [TriclinicFrame][kups.core.cell.TriclinicFrame] gives the linear deformation
    gradient of ASE's ``UnitCellFilter``. ``vectors`` is generally nonlinear in the
    parameters, so the gradient maps use the general inverse-Jacobian path on
    [BaseFrame][kups.core.cell.BaseFrame].

    The leaves share the leading system axis but need not share their trailing
    shapes: a log deformation stores its ``cell_factor`` as ``(B, 1)`` or
    ``(B, 1, 1)`` next to a ``(B, 6)`` triclinic base. System ``i`` is therefore
    the one-row slice ``frame[i : i + 1]``; with a log deformation, an integer
    index drops the system axis unevenly and fails the
    [Batched][kups.core.data.batched.Batched] shape check.

    Attributes:
        base: Reference frame, held fixed (stop-gradient); the identity
            deformation reproduces it.
        deformation: Differentiable deformation gradient (the optimised frame).
    """

    base: Frame
    deformation: Frame

    @classmethod
    def from_frame(
        cls,
        frame: Frame,
        *,
        cell_factor: float | units.Measured = 1.0,
        deformation: type[LogTriclinicFrame | MatrixLogFrame] = LogTriclinicFrame,
    ) -> Self:
        """ASE ``FrechetCellFilter``-style: an exponential-map deformation anchored
        at ``frame`` (identity deformation, so ``vectors == frame.vectors``).

        ``base = frame``; ``deformation`` selects the deformation parameterisation:
        [LogTriclinicFrame][kups.core.cell.LogTriclinicFrame] (default) gives a
        lower-triangular ``(6,)`` matrix-log deformation;
        [MatrixLogFrame][kups.core.cell.MatrixLogFrame] gives a full-``3x3``
        deformation, so the resulting frame represents rotated / sheared cells.
        """
        eye = jnp.broadcast_to(
            jnp.eye(3, dtype=frame.vectors.dtype), frame.vectors.shape
        )
        deform = deformation.from_matrix(
            units.from_dim(eye, units.LENGTH), cell_factor=cell_factor
        )
        return cls(frame, deform)

    @classmethod
    @override
    def from_matrix(cls, vecs: units.Length) -> Self:
        return cls.from_frame(TriclinicFrame.from_matrix(vecs))

    @property
    @override
    def unit(self) -> units.LengthUnit:
        return self.base.unit

    @property
    @override
    def matrix(self) -> SquareMatrix:
        return self._base.matmul(self.deformation.matrix)

    @property
    def _base(self) -> SquareMatrix:
        return jax.lax.stop_gradient(self.base.matrix)

    @property
    @override
    def reference_vectors(self) -> units.Length:
        return self._base.array * self.unit

    @property
    @override
    def vectors(self) -> units.Length:
        # Right-multiply: deform Cartesian space (v -> v @ deformation), so atoms at
        # fixed fractional coordinates ride the cell.
        return self.matrix.array * self.unit

    @override
    def tile(self, multiplicities: tuple[int, int, int]) -> Self:
        # Per-axis row scaling acts on the left of ``vectors`` with no closed form
        # in the right deformation factor, so apply it to the reference base.
        return type(self)(self.base.tile(multiplicities), self.deformation)

    @override
    def __mul__(self, other: Array | float | int) -> Self:
        # Uniform scaling commutes with the right factor: scale the base.
        return type(self)(self.base * other, self.deformation)


@dataclass
class OrthogonalFrame(LinearFrame, Sliceable):
    """Axis-aligned [Frame][kups.core.cell.Frame] with 3 degrees of freedom.

    Parameterized by the three side lengths. Overrides every
    [BaseFrame][kups.core.cell.BaseFrame] operation with a cheaper diagonal
    form (volume, inverse, coordinate transforms) than the general triclinic
    path. Use this when the simulation domain has perpendicular axes (cubic,
    tetragonal, or orthorhombic crystals; standard rectangular MD boxes).

    Attributes:
        lengths: Box side lengths ``[Lx, Ly, Lz]``, shape ``(..., 3)``.
    """

    lengths: units.Length

    _unflatten_post_init = _unchecked

    @skip_post_init_if_disabled
    def __post_init__(self) -> None:
        _require_length("OrthogonalFrame.lengths", self.lengths)

    @property
    @override
    def unit(self) -> units.LengthUnit:
        return _length_unit(self.lengths)

    @classmethod
    @override
    def from_matrix(cls, vecs: units.Length) -> Self:
        """Construct from a diagonal basis matrix, shape ``(..., 3, 3)``.

        Projects the input matrix onto the orthogonal subspace by taking
        its diagonal — off-diagonal entries are discarded, matching the
        3-parameter ``(Lx, Ly, Lz)`` representation.
        """
        return cls(vecs.diagonal(axis1=-2, axis2=-1))

    @property
    @override
    def matrix(self) -> SquareMatrix:
        return DiagonalSquareMatrix(magnitudes(self.vectors))

    @property
    @override
    def vectors(self) -> units.Length:
        return self.lengths[..., :, None] * jnp.eye(3, dtype=self.lengths.dtype)

    @property
    @override
    def inverse_vectors(self) -> units.Wavenumber:
        return (1.0 / self.lengths)[..., :, None] * jnp.eye(3, dtype=self.lengths.dtype)

    @property
    @override
    def volume(self) -> units.Volume:
        return units.prod(self.lengths, axis=-1)

    @property
    @override
    def perpendicular_lengths(self) -> units.Length:
        return self.lengths

    @override
    def to_fractional(self, r: units.Length) -> Array:
        return r / self.lengths

    @override
    def to_real(self, r_frac: Array) -> units.Length:
        return r_frac * self.lengths

    @override
    def tile(self, multiplicities: tuple[int, int, int]) -> Self:
        return type(self)(self.lengths * jnp.asarray(multiplicities))

    @override
    def __mul__(self, other: Array | float | int) -> Self:
        return type(self)(self.lengths * jnp.asarray(other)[..., None])


@dataclass
class MaterializedFrame(Sliceable):
    """[Frame][kups.core.cell.Frame] that stores its basis matrix, inverse,
    and volume as concrete arrays.

    Produced by [`Frame.materialize`][kups.core.cell.Frame.materialize].
    Useful when the same frame is queried repeatedly (no recomputation
    of the inverse or determinant) or when the arrays need to cross a
    JIT boundary independently of the frame's original parametrisation.

    Coordinate transforms dispatch on the stored
    [`structure`][kups.core.cell.MaterializedFrame.structure] (default
    ``GENERAL``, so manually-constructed frames with arbitrary vectors are
    correct); [`materialize`][kups.core.cell.Frame.materialize] propagates the
    source frame's structure so triangular / diagonal sources keep the fast path.

    The three array fields are pytree leaves and must share a leading batch
    dim ``B`` to satisfy the [Sliceable][kups.core.data.Sliceable]
    contract — unbatched single-frame inputs must be wrapped with an
    explicit ``[None]`` axis before being passed in.

    Attributes:
        matrix: Basis matrix with its structure, array shape ``(B, 3, 3)``.
        inverse_matrix: Inverse of ``matrix``, array shape ``(B, 3, 3)``.
        vectors: Basis matrix, shape ``(B, 3, 3)``.
        inverse_vectors: Matrix inverse of ``vectors``, shape ``(B, 3, 3)``.
        volume: Absolute determinant of ``vectors``, shape ``(B,)``.
        unit: Length unit the stored matrices are expressed in.
    """

    matrix: SquareMatrix
    inverse_matrix: SquareMatrix
    volume: units.Volume
    unit: units.LengthUnit = field(static=True)

    @property
    def vectors(self) -> units.Length:
        return self.matrix.array * self.unit

    @property
    def inverse_vectors(self) -> units.Wavenumber:
        return self.inverse_matrix.array / self.unit

    @classmethod
    def from_matrix(
        cls,
        vecs: units.Length,
        *,
        structure: Callable[[Array], SquareMatrix] = GeneralSquareMatrix,
    ) -> Self:
        matrix = structure(magnitudes(vecs))
        det, inv = matrix.det(), matrix.inverse()
        unit = _length_unit(vecs)
        return cls(matrix, inv, jnp.abs(det) * unit**3, unit)

    @property
    def reference_vectors(self) -> units.Length:
        return (
            jnp.broadcast_to(jnp.eye(3, dtype=self.vectors.dtype), self.vectors.shape)
            * self.unit
        )

    @property
    def perpendicular_lengths(self) -> units.Length:
        v = self.vectors
        a, b, c = v[..., 0, :], v[..., 1, :], v[..., 2, :]
        Lx = self.volume / units.norm(units.cross(b, c), axis=-1)
        Ly = self.volume / units.norm(units.cross(a, c), axis=-1)
        Lz = self.volume / units.norm(units.cross(a, b), axis=-1)
        return units.stack([Lx, Ly, Lz], axis=-1)

    def to_fractional(self, r: units.Length) -> Array:
        return self.inverse_matrix.matmul(r / self.unit)

    def to_real(self, r_frac: Array) -> units.Length:
        return self.matrix.matmul(r_frac) * self.unit

    def tile(self, multiplicities: tuple[int, int, int]) -> Self:
        m = jnp.asarray(multiplicities)
        return type(self)(
            matrix=self.matrix.scale(m[:, None]),
            inverse_matrix=self.inverse_matrix.scale(1 / m[None, :]),
            volume=self.volume * jnp.prod(m),
            unit=self.unit,
        )

    def __mul__(self, other: Array | float | int) -> Self:
        scale = jnp.asarray(other)
        factor = scale[..., None, None]
        return type(self)(
            matrix=self.matrix.scale(factor),
            inverse_matrix=self.inverse_matrix.scale(1 / factor),
            volume=self.volume * scale**3,
            unit=self.unit,
        )

    def materialize(self) -> Self:
        return self

    def parameter_gradient(self, vectors_grad: units.Force) -> Self:
        return _pull_back(self, vectors_grad)

    def vectors_gradient(self, parameter_grad: Frame) -> units.Force:
        # Stored ``matrix`` is the parameterisation (identity Jacobian), so its
        # gradient is the energy per ``unit`` of each entry, i.e. dE/dh; the
        # static type names the primal's plain magnitudes.
        return cast(units.Energy, parameter_grad.matrix.array) / self.unit


def _wrap(
    frame: Frame,
    periodic: tuple[bool, bool, bool],
    r: units.Length | Array,
    input_space: CoordinateSpace,
    output_space: CoordinateSpace,
) -> units.Length | Array:
    """Fold coordinates into ``[-0.5, 0.5)`` along periodic axes.

    The integer image shift is subtracted, so coordinates inside come back unchanged.
    """
    frac = (
        frame.to_fractional(cast(units.Length, r))
        if input_space is CoordinateSpace.REAL
        else cast(Array, r)
    )
    shift = jnp.where(jnp.array(periodic), jnp.floor(frac + 0.5), 0.0)
    if output_space is CoordinateSpace.FRACTIONAL:
        return frac - shift
    if input_space is CoordinateSpace.FRACTIONAL:
        return frame.to_real(frac - shift)
    return cast(units.Length, r) - frame.to_real(shift)


@dataclass
class Cell(Sliceable, Generic[_P]):
    """A [Frame][kups.core.cell.Frame] plus per-axis boundary semantics.

    Generic over the periodicity literal ``P`` (a length-3 tuple of
    booleans). [PeriodicCell][kups.core.cell.PeriodicCell] and
    [VacuumCell][kups.core.cell.VacuumCell] are subclasses that pin ``P``
    to a literal-typed default; for slab and wire geometries, construct
    ``Cell(frame, periodic=mask)`` directly — the literal tuple narrows
    ``P`` to the corresponding [Slab2D][kups.core.cell.Slab2D] or
    [Wire1D][kups.core.cell.Wire1D] alias.

    The cell delegates geometry queries (``volume``, ``vectors``, etc.) to
    its frame. Periodic-mask-aware operations
    ([`wrap`][kups.core.cell.Cell.wrap], [`fold`][kups.core.cell.Cell.fold],
    [`minimum_image_shifts`][kups.core.cell.Cell.minimum_image_shifts])
    live on the cell so callers don't need to access ``cell.periodic``
    directly.

    Attributes:
        frame: Geometry of the cell.
        periodic: Static per-axis flags; ``True`` marks a periodic axis.
    """

    frame: Frame
    periodic: _P = field(static=True)

    @property
    def vectors(self) -> units.Length:
        return self.frame.vectors

    @property
    def inverse_vectors(self) -> units.Wavenumber:
        return self.frame.inverse_vectors

    @property
    def volume(self) -> units.Volume:
        return self.frame.volume

    @property
    def perpendicular_lengths(self) -> units.Length:
        return self.frame.perpendicular_lengths

    @overload
    def wrap(
        self,
        r: units.Length,
        *,
        input_space: Literal[CoordinateSpace.REAL] = ...,
        output_space: Literal[CoordinateSpace.REAL] = ...,
    ) -> units.Length: ...
    @overload
    def wrap(
        self,
        r: units.Length,
        *,
        input_space: Literal[CoordinateSpace.REAL] = ...,
        output_space: Literal[CoordinateSpace.FRACTIONAL],
    ) -> Array: ...
    @overload
    def wrap(
        self,
        r: Array,
        *,
        input_space: Literal[CoordinateSpace.FRACTIONAL],
        output_space: Literal[CoordinateSpace.REAL] = ...,
    ) -> units.Length: ...
    @overload
    def wrap(
        self,
        r: Array,
        *,
        input_space: Literal[CoordinateSpace.FRACTIONAL],
        output_space: Literal[CoordinateSpace.FRACTIONAL],
    ) -> Array: ...
    def wrap(
        self,
        r: units.Length | Array,
        *,
        input_space: CoordinateSpace = CoordinateSpace.REAL,
        output_space: CoordinateSpace = CoordinateSpace.REAL,
    ) -> units.Length | Array:
        """Fold fractional coordinates into ``[-0.5, 0.5)`` along periodic axes.

        Args:
            r: Coordinates in ``input_space``: a length quantity when that
                space is real, plain fractional coordinates otherwise.
            input_space: Space ``r`` is expressed in.
            output_space: Space to return the folded coordinates in.

        Returns:
            The folded coordinates, a length quantity when ``output_space``
            is real and plain fractional coordinates otherwise. Non-periodic
            axes pass through unchanged.
        """
        return _wrap(self.frame, self.periodic, r, input_space, output_space)

    def fold(self, r_frac: Array) -> tuple[Array, Array]:
        """Fold fractional coords into ``[0, 1)`` on periodic axes; non-periodic
        axes pass through unchanged.

        Returns ``(folded, in_cell)`` where ``in_cell`` is a per-particle
        mask, ``True`` where the folded coords lie in ``[0, 1)`` on every
        axis. For fully-periodic cells, ``in_cell`` is trivially ``True``
        after folding; for cells with non-periodic axes, particles that
        leaked out of the box on those axes are flagged ``False``.

        Used by neighbor-list spatial hashing; complementary to
        [`wrap`][kups.core.cell.Cell.wrap] which uses the ``[-0.5, 0.5)``
        convention.
        """
        wrapped = r_frac % 1
        # Tiny negative values can round to 1. Subtracting that integer shift
        # keeps the result in [0, 1) and preserves the coordinate derivative.
        wrapped -= wrapped == 1
        folded = jnp.where(jnp.array(self.periodic), wrapped, r_frac)
        in_cell = jnp.all((folded >= 0) & (folded < 1), axis=-1)
        return folded, in_cell

    def minimum_image_shifts(self, deltas: Array) -> Array:
        """Per-axis minimum-image shifts for fractional separations.

        Returns ``round(deltas)`` on periodic axes (the closest integer
        cell offset that wraps the separation to its minimum image) and
        ``0`` on non-periodic axes.
        """
        return jnp.where(jnp.array(self.periodic), jnp.round(deltas), 0.0)

    def __mul__(self, other: Array | float | int) -> Self:
        return bind(self, lambda c: c.frame).set(self.frame * other)

    def materialize(self) -> Self:
        return bind(self, lambda c: c.frame).set(self.frame.materialize())

    @overload
    @staticmethod
    def from_pbc(frame: Frame, pbc: Periodic3D) -> PeriodicCell: ...
    @overload
    @staticmethod
    def from_pbc(frame: Frame, pbc: Vacuum) -> VacuumCell: ...
    @overload
    @staticmethod
    def from_pbc[Q: tuple[bool, bool, bool]](frame: Frame, pbc: Q) -> Cell[Q]: ...
    @staticmethod
    def from_pbc(frame: Frame, pbc: tuple[bool, bool, bool]) -> Cell[Any]:
        """Construct the cell flavor matching ``pbc``.

        Returns [`PeriodicCell`][kups.core.cell.PeriodicCell] for
        ``(True, True, True)``, [`VacuumCell`][kups.core.cell.VacuumCell]
        for ``(False, False, False)``, and a generic ``Cell[P]`` carrying
        the runtime mask for slab and wire geometries (``P`` is inferred
        from the literal tuple).
        """
        match pbc:
            case (True, True, True):
                return PeriodicCell(frame)
            case (False, False, False):
                return VacuumCell(frame)
            case _:
                return Cell(frame, periodic=pbc)


@dataclass
class PeriodicCell(Cell[Periodic3D]):
    """Cell that is periodic along all three axes.

    The frame is interpreted as a *unit cell* — a tile of a periodic
    crystal or fluid. ``wrap`` folds coordinates into the primary unit
    cell; the neighbor list applies the minimum-image convention; the
    Ewald summation requires this cell type.

    Attributes:
        periodic: Always ``(True, True, True)``.
    """

    periodic: Periodic3D = field(default=(True, True, True), init=False, static=True)


@dataclass
class VacuumCell(Cell[Vacuum]):
    """Cell with all three axes open.

    The frame is interpreted as the *bounding parallelepiped* of a finite
    simulation domain — a cluster, an isolated molecule, a gas-phase
    sample. ``wrap`` is a no-op; long-range electrostatics use direct
    pairwise sums (no Ewald). The frame is still required because the
    neighbor-list machinery needs a spatial-partitioning hint.

    Attributes:
        periodic: Always ``(False, False, False)``.
    """

    periodic: Vacuum = field(default=(False, False, False), init=False, static=True)


def min_multiplicity[P: AnyPeriodicity](cell: Cell[P], cutoff: units.Length) -> Array:
    """Minimum supercell replication per axis for a given cutoff.

    Returns 1 for non-periodic axes (no replication needed).
    """
    computed = jnp.ceil(2 * cutoff / cell.perpendicular_lengths).astype(int)
    mask = jnp.array(cell.periodic)
    return jnp.where(mask, computed, 1)


def zero_gradient_frame[F: Frame](frame: F) -> F:
    """A gradient frame for ``frame`` whose parameters are a zero ``dE/dθ``.

    A gradient frame's parameters hold ``dE/dθ`` rather than ``θ``, so zeros made
    with ``tree_zeros_like`` would carry the primal's own labels. Pulling a zero
    ``dE/dh`` back through the parameterisation labels every parameter the way
    [`parameter_gradient`][kups.core.cell.Frame.parameter_gradient] does.

    Args:
        frame: The frame whose parameterisation the gradient follows.

    Returns:
        A frame of the same type holding a zero parameter gradient.
    """
    zero = units.relabel(units.zeros_like(frame.vectors), units.FORCE)
    return frame.parameter_gradient(zero)


def zero_gradient_cell[C: Cell[AnyPeriodicity]](cell: C) -> C:
    """A gradient cell for ``cell``, holding a zero ``dE/dθ`` in its frame.

    Args:
        cell: The cell whose parameterisation the gradient follows.

    Returns:
        A cell of the same type whose frame holds a zero parameter gradient.
    """
    return bind(cell, lambda c: c.frame).set(zero_gradient_frame(cell.frame))


def make_supercell[T, T2, C: Cell[Any]](
    cell: C,
    multiplicities: tuple[int, int, int] | int,
    to_replicate: T,
    to_shift: Lens[T, T2],
) -> tuple[C, T]:
    """Replicate a cell along each periodic axis.

    Tiles the cell according to ``multiplicities`` (clamped to 1 on
    non-periodic axes), replicates the data, and shifts coordinates into
    the expanded cell using periodic wrapping. The returned cell has the
    same concrete type as the input.
    """
    if isinstance(multiplicities, int):
        multiplicities = (multiplicities, multiplicities, multiplicities)
    assert len(multiplicities) == 3
    assert all(m > 0 for m in multiplicities)

    clamped: tuple[int, int, int] = (
        multiplicities[0] if cell.periodic[0] else 1,
        multiplicities[1] if cell.periodic[1] else 1,
        multiplicities[2] if cell.periodic[2] else 1,
    )

    n_reps = math.prod(clamped)
    shifts = jnp.stack(
        jnp.meshgrid(*[jnp.arange(m) for m in clamped]), axis=-1
    ).reshape(-1, 3)
    real_shifts = cell.frame.to_real(shifts)

    new_cell: C = bind(cell, lambda c: c.frame).set(cell.frame.tile(clamped))

    def repeat_leaf(x: Array) -> Array:
        return jnp.repeat(x[None], n_reps, axis=0).reshape(-1, *x.shape[1:])

    replicated = jax.tree.map(repeat_leaf, to_replicate)

    def shift_leaf(x: units.Length) -> units.Length:
        return new_cell.wrap(
            x + real_shifts.repeat(x.shape[0] // n_reps, axis=0).reshape((-1, 3))
        )

    replicated = to_shift.apply(
        replicated,
        lambda y: units.tree_map(shift_leaf, y),
    )
    return new_cell, replicated


def is_vacuum[P: tuple[bool, bool, bool]](
    cell: Cell[P],
) -> TypeGuard[VacuumCell]:
    """``True`` iff ``cell`` is a [VacuumCell][kups.core.cell.VacuumCell]."""
    return isinstance(cell, VacuumCell)


def is_3d_periodic[P: tuple[bool, bool, bool]](
    cell: Cell[P],
) -> TypeGuard[Cell[Periodic3D]]:
    """``True`` iff ``cell`` is periodic on all three axes."""
    return all(cell.periodic)


def require_periodic_3d[P: AnyPeriodicity](cell: Cell[P]) -> None:
    """Raise ``TypeError`` unless ``cell`` is fully 3D-periodic.

    Equivalent to asserting ``isinstance(cell, PeriodicCell)`` but with a
    helpful message.
    """
    if not isinstance(cell, PeriodicCell):
        raise TypeError(
            f"Expected a PeriodicCell (3D-periodic boundaries); got "
            f"{type(cell).__name__} with periodic={cell.periodic}."
        )


def require_triclinic_frame[P: AnyPeriodicity](cell: Cell[P]) -> None:
    """Raise ``TypeError`` unless ``cell.frame`` is a
    [TriclinicFrame][kups.core.cell.TriclinicFrame].

    Some integrators (e.g. fully-flexible-cell NPT Langevin) drift the cell
    matrix to a general lower-triangular state at every step, which an
    [OrthogonalFrame][kups.core.cell.OrthogonalFrame] (3-DOF) cannot represent.
    Use [TriclinicFrame.from_matrix][kups.core.cell.TriclinicFrame.from_matrix]
    to auto-promote ``cell.frame`` before constructing such an integrator.
    """
    if not isinstance(cell.frame, TriclinicFrame):
        raise TypeError(
            f"Expected cell.frame to be TriclinicFrame (6 DOF, lower-triangular); "
            f"got {type(cell.frame).__name__}. Use "
            f"TriclinicFrame.from_matrix(cell.vectors) to promote an "
            f"orthogonal cell."
        )


def require_periodic_3d_triclinic[P: AnyPeriodicity](cell: Cell[P]) -> None:
    """Shorthand for ``require_periodic_3d(cell); require_triclinic_frame(cell)``."""
    require_periodic_3d(cell)
    require_triclinic_frame(cell)


def to_lower_triangular(vecs: units.Length) -> tuple[units.Length, TriclinicMap]:
    """Convert arbitrary basis vectors to lower-triangular form via QR.

    The returned basis has a positive diagonal. The coordinate mapper applies
    the same rigid rotation to positions, preserving fractional coordinates.

    Args:
        vecs: Basis vectors as rows of a 3x3 matrix, shape ``(3, 3)``.

    Returns:
        Tuple of (lower_triangular_vectors, coordinate_rotation_fn).
    """
    vecs = units.apply(jnp.asarray, vecs)
    Q, R = units.qr(vecs.T)

    def diagonal_sign(r: Array) -> Array:
        return jnp.sign(jnp.diagonal(r))

    signs = units.apply(diagonal_sign, R, dim=units.ONE)
    signs = jnp.where(signs == 0, 1.0, signs)
    R = R * signs[:, None]
    Q = Q * signs[None, :]
    L = R.T
    return L, partial(units.einsum, "...ij,...i->...j", Q)
