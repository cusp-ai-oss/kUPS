# Copyright 2024-2026 Cusp AI
# SPDX-License-Identifier: Apache-2.0

import dataclasses
import importlib
import types
import warnings
from typing import Any

import jax
import jax.numpy as jnp
import numpy.testing as npt
import pytest
from jax.extend.random import threefry_2x32

import kups.core.utils.jax as jax_utils
from kups.core.utils.jax import (
    NotJaxCompatibleError,
    dataclass,
    field,
    isin,
    kahan_summation,
    no_jax_tracing,
    no_post_init,
    non_differentiable,
    sequential_vmap_with_vjp,
    skip_on_cpu,
    skip_post_init_if_disabled,
    tree_concat,
    tree_stack,
    tree_zeros_like,
)


def test_threefry_lowers_unrolled_on_cpu() -> None:
    jax_utils.enable_unrolled_threefry()
    lowered = jax.jit(lambda k: jax.random.uniform(k, (4,))).lower(jax.random.key(0))
    assert "stablehlo.while" not in lowered.as_text()


@pytest.mark.parametrize(
    "key, count, expected",
    [
        ((0, 0), (0, 0), (0x6B200159, 0x99BA4EFE)),
        ((0xFFFFFFFF,) * 2, (0xFFFFFFFF,) * 2, (0x1CB996FC, 0xBB002BE7)),
        ((0x13198A2E, 0x03707344), (0x243F6A88, 0x85A308D3), (0xC4923A9C, 0x483DF7A0)),
    ],
)
def test_threefry_matches_random123_known_answer(
    key: tuple[int, int], count: tuple[int, int], expected: tuple[int, int]
) -> None:
    jax_utils.enable_unrolled_threefry()
    out = jax.jit(threefry_2x32)(
        jnp.array(key, dtype=jnp.uint32), jnp.array(count, dtype=jnp.uint32)
    )
    npt.assert_array_equal(out, jnp.array(expected, dtype=jnp.uint32))


def _threefry_internals() -> Any:
    try:
        return importlib.import_module("jax._src.random.threefry2x32")
    except ImportError:
        return importlib.import_module("jax._src.prng")


@pytest.mark.parametrize(
    "modules, warns",
    [
        ({"jax._src.random.threefry2x32": _threefry_internals()}, False),
        ({"jax._src.prng": _threefry_internals()}, False),
        ({"jax._src.prng": types.SimpleNamespace()}, True),
        ({}, True),
    ],
    ids=["jax>=0.11", "jax<0.11", "symbols-moved", "module-moved"],
)
def test_enable_unrolled_threefry_resolves_or_warns(
    modules: dict[str, Any], warns: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    def import_module(name: str) -> Any:
        if name not in modules:
            raise ImportError(name)
        return modules[name]

    monkeypatch.setattr(
        jax_utils, "importlib", types.SimpleNamespace(import_module=import_module)
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        jax_utils.enable_unrolled_threefry()
    assert len(caught) == warns


@pytest.mark.parametrize("shape", [(), (3,), (2, 3), (0,)])
def test_key_chain_preserves_counter_sequence(
    shape: tuple[int, ...], monkeypatch: pytest.MonkeyPatch
) -> None:
    counters = (0, 1, 255, 256, 2**31 - 1, 2**31, 2**32 - 1, 2**32)
    monkeypatch.setattr(jax_utils, "count", lambda: iter(counters))
    previous_x64 = jax.config.x64_enabled
    jax.config.update("jax_enable_x64", False)
    try:
        key = jax.random.key(42)
        chain = jax_utils.key_chain(key, shape)
        keys = jax.random.split(key, shape)
        for counter in (*counters[:-1], 0):
            actual = next(chain)
            expected = jax.vmap(jax.random.fold_in, in_axes=(0, None))(
                keys.reshape(-1), jnp.asarray(counter, jnp.uint32)
            ).reshape(shape)
            npt.assert_array_equal(
                jax.random.key_data(actual), jax.random.key_data(expected)
            )
    finally:
        jax.config.update("jax_enable_x64", previous_x64)


def test_scalar_key_chain_preserves_key_data() -> None:
    key = jax.random.PRNGKey(42)
    chain = jax_utils.key_chain(key)
    seed = jax.random.split(key, 1)[0]
    for counter in range(3):
        npt.assert_array_equal(next(chain), jax.random.fold_in(seed, counter))


def test_key_chains_share_one_fold_program(monkeypatch: pytest.MonkeyPatch) -> None:
    traces = []
    fold_in = jax.random.fold_in

    def counted(key, data):
        traces.append(key.shape)
        return fold_in(key, data)

    monkeypatch.setattr(jax.random, "fold_in", counted)
    for seed in range(3):
        chain = jax_utils.key_chain(jax.random.key(seed), (5, 1))
        assert next(chain).shape == next(chain).shape == (5, 1)
    assert len(traces) <= 1


@dataclass
class _Point:
    x: float
    y: float


class TestDataclass:
    """Tests for the custom jax dataclass decorator."""

    def test_dataclass_basic_properties(self):
        """Test frozen, equality, repr, hash, marker, kwargs_passed_through."""
        p1 = _Point(1.0, 2.0)
        p2 = _Point(1.0, 2.0)
        p3 = _Point(2.0, 1.0)

        # Creation
        assert p1.x == 1.0 and p1.y == 2.0

        # Frozen
        with pytest.raises(dataclasses.FrozenInstanceError):
            p1.x = 3.0  # type: ignore

        # Equality
        assert p1 == p2 and p1 != p3

        # Repr
        repr_str = repr(p1)
        assert "Point" in repr_str and "1.0" in repr_str

        # Hash
        assert len({p1, p2, p3}) == 2

        # Marker
        assert _Point._jax_dataclass is True

    def test_dataclass_pytree_operations(self):
        """Test is_jax_pytree, complex_types, empty, idempotent."""
        # Basic pytree
        v = _Point(1.0, 2.0)
        leaves, treedef = jax.tree_util.tree_flatten(v)
        assert len(leaves) == 2 and 1.0 in leaves
        v_r = jax.tree_util.tree_unflatten(treedef, leaves)
        assert v_r.x == v.x and v_r.y == v.y

        # Complex types
        @dataclass
        class NestedData:
            values: list[float]
            metadata: dict[str, Any]

        data = NestedData([1.0, 2.0], {"source": "test"})
        leaves, treedef = jax.tree_util.tree_flatten(data)
        reconstructed = jax.tree_util.tree_unflatten(treedef, leaves)
        assert reconstructed.values == data.values
        assert reconstructed.metadata == data.metadata

        # Empty
        @dataclass
        class EmptyClass:
            pass

        leaves, treedef = jax.tree_util.tree_flatten(EmptyClass())
        assert len(leaves) == 0
        assert isinstance(jax.tree_util.tree_unflatten(treedef, leaves), EmptyClass)

        # Idempotent
        @dataclass
        class TestClass:
            value: int

        leaves, _ = jax.tree_util.tree_flatten(TestClass(42))
        assert 42 in leaves

    def test_distinct_types_keep_distinct_tree_structures(self):
        @dataclass
        class A:
            value: float

        @dataclass
        class B:
            value: float

        a, b = A(1.0), B(1.0)
        assert jax.tree.structure(a) != jax.tree.structure(b)
        with pytest.raises(TypeError, match="pytree structure"):
            jax.lax.cond(True, lambda: a, lambda: b)

    def test_keyed_and_unkeyed_flattening_agree(self):
        @dataclass
        class Data:
            points: list[_Point]
            name: str = field(static=True, default="points")

        value = Data([_Point(1.0, 2.0), _Point(3.0, 4.0)])
        leaves, tree = jax.tree.flatten(value)
        paths_and_leaves, keyed_tree = jax.tree.flatten_with_path(value)
        assert tree == keyed_tree
        assert leaves == [leaf for _, leaf in paths_and_leaves] == [1.0, 2.0, 3.0, 4.0]
        assert [jax.tree_util.keystr(path) for path, _ in paths_and_leaves] == [
            ".points[0].x",
            ".points[0].y",
            ".points[1].x",
            ".points[1].y",
        ]
        assert jax.tree.unflatten(tree, leaves) == value

    def test_dataclass_fields_and_defaults(self):
        """Test default values, custom field, optional fields."""

        # Defaults
        @dataclass
        class Settings:
            name: str
            debug: bool = False
            max_iter: int = 100

        s = Settings("test")
        assert s.debug is False and s.max_iter == 100
        s2 = Settings("t", debug=True)
        assert s2.debug is True

        # Custom field
        @dataclass
        class Model:
            weights: jax.Array
            bias: jax.Array = field(default_factory=lambda: jnp.zeros(10))
            training: bool = field(default=True, static=True)

        m = Model(jnp.ones((10, 5)))
        assert m.bias.shape == (10,) and m.training is True

        # Optional
        @dataclass
        class OptionalFields:
            required: int
            optional: int | None = None
            with_default: str = "default"

        obj = OptionalFields(42)
        assert obj.optional is None and obj.with_default == "default"
        leaves, treedef = jax.tree_util.tree_flatten(obj)
        r = jax.tree_util.tree_unflatten(treedef, leaves)
        assert r.required == 42

    def test_dataclass_jax_transformations(self):
        """Test jit, grad, and complex JAX transforms (all through JIT)."""

        # JIT with arrays
        @dataclass
        class ArrayContainer:
            data: jax.Array
            scale: float

        container = ArrayContainer(jnp.array([1.0, 2.0, 3.0]), 2.0)
        result = jax.jit(lambda c: ArrayContainer(c.data * 2, c.scale))(container)
        assert jnp.allclose(result.data, jnp.array([2.0, 4.0, 6.0]))

        # Grad
        @dataclass
        class Params:
            w: jax.Array
            b: jax.Array

        def loss_fn(params, x, y):
            return jnp.mean((params.w * x + params.b - y) ** 2)

        params = Params(jnp.array(2.0), jnp.array(0.5))
        x, y = jnp.array([1.0, 2.0, 3.0]), jnp.array([2.0, 4.0, 6.0])
        grads = jax.jit(jax.grad(loss_fn))(params, x, y)
        assert isinstance(grads, Params)
        assert grads.w.shape == params.w.shape

        # Complex: jit(grad) update loop
        @dataclass
        class ModelState:
            weights: jax.Array
            bias: jax.Array
            step: int = field(default=0, static=True)

        def update_fn(state, x, y):
            g = jax.grad(
                lambda s, x, y: jnp.mean((jnp.dot(x, s.weights) + s.bias - y) ** 2)
            )(state, x, y)
            return ModelState(
                state.weights - 0.01 * g.weights,
                state.bias - 0.01 * g.bias,
                state.step + 1,
            )

        state = ModelState(weights=jnp.array([1.0, 2.0]), bias=jnp.array(0.0))
        new_state = jax.jit(update_fn)(
            state, jnp.array([[1.0, 2.0], [3.0, 4.0]]), jnp.array([1.0, 2.0])
        )
        assert new_state.step == 1
        assert not jnp.allclose(new_state.weights, state.weights)

    def test_dataclass_static_and_nested(self):
        """Test static fields and nested dataclasses."""

        # Static
        @dataclass
        class Config:
            learning_rate: float
            model_name: str = field(default="default", static=True)

        leaves, treedef = jax.tree_util.tree_flatten(Config(0.01))
        assert len(leaves) == 1 and 0.01 in leaves
        r = jax.tree_util.tree_unflatten(treedef, leaves)
        assert r.model_name == "default"

        # Nested
        @dataclass
        class Circle:
            center: _Point
            radius: float

        circle = Circle(_Point(1.0, 2.0), 5.0)
        leaves, treedef = jax.tree_util.tree_flatten(circle)
        assert len(leaves) == 3
        r = jax.tree_util.tree_unflatten(treedef, leaves)
        assert r.center.x == 1.0 and r.radius == 5.0

    def test_dataclass_inheritance(self):
        """Test that dataclass works with inheritance."""

        @dataclass
        class BaseModel:
            name: str

        @dataclass
        class LinearModel(BaseModel):
            weights: jax.Array
            bias: jax.Array

        model = LinearModel("linear", jnp.ones((5, 3)), jnp.zeros(3))
        assert model.name == "linear"
        leaves, _ = jax.tree_util.tree_flatten(model)
        assert len(leaves) == 3


class TestDataclassInitStaticMatrix:
    """The (init, static) combinations partition into JAX (data, meta, drop)
    field groups. Downstream consumers — jit, tree.map, flatten/unflatten —
    must respect the partition so that:
      - data leaves get traced and updated
      - meta aux is preserved across pytree roundtrips
      - drop fields take their default after roundtrip and are not part of
        the constructor surface
    """

    @staticmethod
    def _matrix_class():
        @dataclass
        class Mix:
            data: jax.Array  # init=T, static=F → data field
            meta: str = field(
                default="m0", static=True
            )  # init=T, static=T → meta field
            init_false_default: int = field(
                default=99, init=False
            )  # init=F → drop field
            init_false_static: str = field(
                default="s0", init=False, static=True
            )  # init=F (static moot) → drop field

        return Mix

    def test_constructor_rejects_init_false_kwargs(self):
        Mix = self._matrix_class()
        with pytest.raises(TypeError, match="init_false_default"):
            Mix(jnp.zeros(3), init_false_default=1)  # type: ignore[call-arg]
        with pytest.raises(TypeError, match="init_false_static"):
            Mix(jnp.zeros(3), init_false_static="bad")  # type: ignore[call-arg]

    def test_only_data_fields_are_pytree_leaves(self):
        m = self._matrix_class()(jnp.array([1.0, 2.0]))
        leaves = jax.tree.leaves(m)
        assert len(leaves) == 1
        npt.assert_allclose(leaves[0], jnp.array([1.0, 2.0]))

    def test_tree_map_preserves_all_field_kinds(self):
        Mix = self._matrix_class()
        m = Mix(jnp.array([1.0, 2.0]), meta="custom")
        m2 = jax.tree.map(lambda x: x * 2, m)
        npt.assert_allclose(m2.data, jnp.array([2.0, 4.0]))
        # meta is carried in the treedef
        assert m2.meta == "custom"
        # drop fields restored from default on unflatten
        assert m2.init_false_default == 99
        assert m2.init_false_static == "s0"

    def test_jit_traces_through_all_field_kinds(self):
        Mix = self._matrix_class()
        m = Mix(jnp.array([1.0, 2.0, 3.0]), meta="x")

        @jax.jit
        def square_data(mm):
            return Mix(mm.data**2, meta=mm.meta)

        m2 = square_data(m)
        npt.assert_allclose(m2.data, jnp.array([1.0, 4.0, 9.0]))
        assert m2.meta == "x"
        assert m2.init_false_default == 99


class TestDataclassPostInitWithInitFalse:
    """``__post_init__`` runs at Python construction and observes the
    init=False fields after their defaults are assigned, so validation that
    depends on those fields works."""

    def test_post_init_sees_default_assigned_init_false_field(self):
        seen = []

        @dataclass
        class T:
            x: jax.Array
            cache: int = field(default=42, init=False)

            @skip_post_init_if_disabled
            def __post_init__(self):
                seen.append((self.x.shape, self.cache))

        T(jnp.zeros(3))
        assert seen == [((3,), 42)]


class TestDataclassSubclassPinsInheritedField:
    """Subclass redeclares an inherited field with ``init=False`` to lock it
    to a fixed default. This is the ``PeriodicCell`` / ``VacuumCell`` pattern:
    the parent ``Cell`` exposes ``periodic`` as a constructor arg; the
    subclass pins it and removes it from the constructor surface."""

    def test_pinned_field_default_and_constructor_rejection(self):
        @dataclass
        class Parent:
            data: jax.Array
            mask: tuple[bool, bool] = field(static=True)

        @dataclass
        class Pinned(Parent):
            mask: tuple[bool, bool] = field(
                default=(True, True), init=False, static=True
            )

        p = Pinned(jnp.zeros(3))
        assert p.mask == (True, True)

        with pytest.raises(TypeError, match="mask"):
            Pinned(jnp.zeros(3), mask=(False, True))  # type: ignore[call-arg]

        # Roundtrip preserves the concrete subclass and the pinned default.
        p2 = jax.tree.map(lambda x: x * 2, p)
        assert isinstance(p2, Pinned)
        assert p2.mask == (True, True)

    @staticmethod
    def _pinned_pair():
        # `PeriodicCell` / `VacuumCell` pattern: a parent with a static
        # `mask` field, two subclasses pinning it to different `init=False`
        # defaults.
        @dataclass
        class Parent:
            data: jax.Array
            mask: tuple[bool, bool] = field(static=True)

        @dataclass
        class A(Parent):
            mask: tuple[bool, bool] = field(
                default=(True, True), init=False, static=True
            )

        @dataclass
        class B(Parent):
            mask: tuple[bool, bool] = field(
                default=(False, False), init=False, static=True
            )

        return A, B

    def test_lax_cond_rejects_mismatched_sibling_subclass_branches(self):
        # `lax.cond` compares branch output treedefs by eq during tracing.
        # If sibling subclasses with distinct pinned defaults produce
        # eq-equal treedefs, cond silently accepts mismatched branches and
        # returns the wrong concrete type (`cond(False, ..., ...)`
        # producing an A instance when the false branch was picked).
        A, B = self._pinned_pair()
        a, b = A(jnp.zeros(3)), B(jnp.zeros(3))
        with pytest.raises(TypeError, match="pytree structure"):
            jax.lax.cond(True, lambda: a, lambda: b)

    def test_lax_scan_rejects_mismatched_carry_subclass(self):
        # Same surface as cond: `scan` compares the init carry's treedef
        # against the body's output carry. With eq-equal treedefs, scan
        # silently accepts and produces a final carry of the wrong type.
        A, B = self._pinned_pair()
        a, b = A(jnp.zeros(3)), B(jnp.zeros(3))
        with pytest.raises(TypeError, match="(carry|pytree structure)"):
            jax.lax.scan(lambda _c, _x: (a, None), b, None, length=2)  # type: ignore[arg-type]


class TestSequentialVmapWithVjp:
    """Tests for sequential_vmap_with_vjp function."""

    _seq_square = staticmethod(jax.jit(sequential_vmap_with_vjp(lambda x: x**2)))
    _seq_add_scaled = staticmethod(
        jax.jit(sequential_vmap_with_vjp(lambda x, y: x + 2 * y))
    )
    _seq_split = staticmethod(jax.jit(sequential_vmap_with_vjp(lambda x: (x**2, x**3))))

    def test_forward(self):
        """Test forward: basic, multi_args, pytree_output."""
        x = jnp.array([1.0, 2.0, 3.0])
        y = jnp.array([0.5, 1.0, 1.5])

        # Basic
        assert jnp.allclose(self._seq_square(x), jax.vmap(lambda x: x**2)(x))

        # Multi args
        assert jnp.allclose(
            self._seq_add_scaled(x, y), jax.vmap(lambda x, y: x + 2 * y)(x, y)
        )

        # Pytree output
        sq, cube = self._seq_split(x)
        assert jnp.allclose(sq, x**2) and jnp.allclose(cube, x**3)

    def test_gradients(self):
        """Test gradients: single, multi, matches_vmap, pytree_output."""
        x = jnp.array([1.0, 2.0, 3.0])

        # Single arg grad
        grad = jax.jit(jax.grad(lambda x: jnp.sum(self._seq_square(x))))(x)
        assert jnp.allclose(grad, 2 * x)

        # Multi arg grad
        seq_product = jax.jit(sequential_vmap_with_vjp(lambda x, y: x * y))
        y = jnp.array([4.0, 5.0, 6.0])
        grad_x, grad_y = jax.jit(
            jax.grad(lambda x, y: jnp.sum(seq_product(x, y)), argnums=(0, 1))
        )(x, y)
        assert jnp.allclose(grad_x, y) and jnp.allclose(grad_y, x)

        # Matches vmap grad
        seq_cubic = sequential_vmap_with_vjp(lambda x: x**3)
        vmap_cubic = jax.vmap(lambda x: x**3)
        seq_g = jax.jit(jax.grad(lambda x: jnp.sum(seq_cubic(x))))(x)
        vmap_g = jax.jit(jax.grad(lambda x: jnp.sum(vmap_cubic(x))))(x)
        assert jnp.allclose(seq_g, vmap_g)

        # Pytree output grad
        grad = jax.jit(
            jax.grad(
                lambda x: (
                    jnp.sum(self._seq_split(x)[0]) + jnp.sum(self._seq_split(x)[1])
                )
            )
        )(x)
        assert jnp.allclose(grad, 2 * x + 3 * x**2)

    def test_outer_vmap(self):
        """Test with explicit outer vmap: forward + gradient."""
        seq_row_sum = jax.jit(sequential_vmap_with_vjp(lambda x: jnp.sum(x)))
        x = jnp.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])

        # Forward
        result = jax.jit(jax.vmap(seq_row_sum))(x)
        assert jnp.allclose(result, jnp.array([3.0, 7.0, 11.0]))

        # Gradient
        seq_row_sum_sq = jax.jit(sequential_vmap_with_vjp(lambda x: jnp.sum(x) ** 2))
        x2 = jnp.array([[1.0, 2.0], [3.0, 4.0]])
        grad = jax.jit(jax.grad(lambda x: jnp.sum(jax.vmap(seq_row_sum_sq)(x))))(x2)
        row_sums = jnp.sum(x2, axis=1, keepdims=True)
        assert jnp.allclose(grad, 2 * jnp.broadcast_to(row_sums, x2.shape))


class TestIsin:
    """Tests for the isin function."""

    def test_isin(self):
        # Basic membership
        assert jnp.array_equal(
            isin(jnp.array([1, 3, 5, 7]), jnp.array([3, 5]), max_item=10),
            jnp.array([False, True, True, False]),
        )
        # Empty reference
        assert not jnp.any(
            isin(jnp.array([0, 1, 2]), jnp.array([], dtype=jnp.int32), max_item=5)
        )
        # All present
        assert jnp.all(isin(jnp.array([0, 1, 2]), jnp.array([0, 1, 2, 3]), max_item=5))


class TestKahanSummation:
    """Tests for kahan_summation."""

    @pytest.fixture(autouse=True)
    def _disable_x64(self):
        """Force float32 so rounding is coarse enough to lose an addend."""
        prev = jax.config.read("jax_enable_x64")
        jax.config.update("jax_enable_x64", False)
        try:
            yield
        finally:
            jax.config.update("jax_enable_x64", prev)

    def test_kahan_summation(self):
        # Basic sum
        result, comp = kahan_summation(jnp.array([1.0, 2.0]), jnp.array([3.0, 4.0]))
        npt.assert_allclose(result, jnp.array([4.0, 6.0]))

        # Chained with compensation
        total, comp = kahan_summation(jnp.array([1.0]), jnp.array([2.0]))
        total, comp = kahan_summation(total, jnp.array([3.0]), compensate=comp)
        npt.assert_allclose(total, jnp.array([6.0]))

    def test_compensation_tracks_lost_bits(self):
        """The addend rounded away by the sum is returned as compensation."""
        # Half an ulp of `big`, so the sum is unchanged and all of `small`
        # survives in the compensation, which the true total subtracts.
        big, small = jnp.array(2.0**20), jnp.array(2.0**-4)
        total, comp = kahan_summation(big, small)
        npt.assert_array_equal(total, big)
        npt.assert_array_equal(total - comp, big + small)

        # Feeding it back recovers the increment the running sum cannot hold.
        total, comp = kahan_summation(total, small, compensate=comp)
        npt.assert_array_equal(total - big, 2.0**-3)


class TestTreeOps:
    """Tests for tree_concat, tree_stack, tree_zeros_like."""

    def test_tree_ops(self):
        a, b = jnp.array([1.0, 2.0]), jnp.array([3.0, 4.0])
        npt.assert_array_equal(tree_concat(a, b), [1, 2, 3, 4])

        result = tree_stack(a, b)
        assert result.shape == (2, 2)
        npt.assert_array_equal(result[0], [1, 2])

        tree = {"a": jnp.ones(3), "b": jnp.ones((2, 2))}
        z = tree_zeros_like(tree)
        npt.assert_array_equal(z["a"], jnp.zeros(3))
        npt.assert_array_equal(z["b"], jnp.zeros((2, 2)))


class TestNonDifferentiable:
    """Tests for non_differentiable."""

    def test_identity_behavior(self):
        x = jnp.array([1.0, 2.0])
        npt.assert_array_equal(non_differentiable(x), x)

    def test_raises_on_grad(self):
        with pytest.raises(NotImplementedError, match="not differentiable"):
            jax.grad(lambda x: jnp.sum(non_differentiable(x)))(jnp.array(1.0))


class TestNoJaxTracing:
    """Tests for no_jax_tracing decorator."""

    def test_raises_inside_jax_transforms(self):
        """Test jit, vmap, grad, pytree_tracer, kwarg_tracer all raise."""

        @no_jax_tracing
        def protected(x):
            return x * 2

        # jit
        with pytest.raises(NotJaxCompatibleError):
            jax.jit(protected)(jnp.array([1, 2, 3]))

        # vmap
        with pytest.raises(NotJaxCompatibleError):
            jax.vmap(protected)(jnp.array([[1, 2], [3, 4]]))

        # grad
        @no_jax_tracing
        def protected_sum(x):
            return jnp.sum(x**2)

        with pytest.raises(NotJaxCompatibleError):
            jax.grad(protected_sum)(jnp.array([1.0, 2.0]))

        # pytree tracer
        @dataclass
        class Data:
            x: jax.Array
            y: jax.Array

        @no_jax_tracing
        def process(data: Data):
            return data.x + data.y

        with pytest.raises(NotJaxCompatibleError):
            jax.jit(lambda x, y: process(Data(x, y)))(
                jnp.array([1, 2]), jnp.array([3, 4])
            )

        # kwarg tracer
        @no_jax_tracing
        def kw_func(x, scale):
            return x * scale

        with pytest.raises(NotJaxCompatibleError):
            jax.jit(lambda x, s: kw_func(x, scale=s))(
                jnp.array([1, 2, 3]), jnp.array(2.0)
            )

    def test_direct_calls_work(self):
        """Test basic, pytree, kwargs, non_array direct calls."""

        @no_jax_tracing
        def multiply(x, scale=2):
            return x * scale

        # Basic
        assert jnp.allclose(multiply(jnp.array([1, 2, 3])), jnp.array([2, 4, 6]))

        # Kwargs
        assert jnp.allclose(
            multiply(jnp.array([1, 2, 3]), scale=3), jnp.array([3, 6, 9])
        )

        # Pytree
        @dataclass
        class Data:
            x: jax.Array
            y: jax.Array

        @no_jax_tracing
        def process(data: Data):
            return data.x + data.y

        assert jnp.allclose(
            process(Data(jnp.array([1, 2]), jnp.array([3, 4]))), jnp.array([4, 6])
        )

        # Non-array
        @no_jax_tracing
        def format_val(x, message):
            return f"{message}: {x}"

        assert format_val(42, "value") == "value: 42"

    def test_preserves_name_and_error_message(self):
        """Test function name preservation and error message content."""

        @no_jax_tracing
        def my_named_function(x):
            return x * 2

        assert my_named_function.__name__ == "my_named_function"

        with pytest.raises(NotJaxCompatibleError, match="my_named_function"):
            jax.jit(my_named_function)(jnp.array([1, 2, 3]))


class TestSkipIfDisabled:
    """Tests for skip_if_disabled / no_post_init."""

    def test_skip_if_disabled(self):
        @dataclass
        class Validated:
            x: int

            @skip_post_init_if_disabled
            def __post_init__(self):
                if self.x < 0:
                    raise ValueError("x must be non-negative")

        # Runs by default
        Validated(x=1)
        with pytest.raises(ValueError, match="non-negative"):
            Validated(x=-1)

        # Suppressed inside context
        with no_post_init():
            obj = Validated(x=-1)
        assert obj.x == -1

        # Restored after context
        with pytest.raises(ValueError, match="non-negative"):
            Validated(x=-1)


@pytest.mark.parametrize("backend, expected", [("cpu", 0), ("gpu", 2)])
def test_skip_on_cpu_skips_only_on_cpu(
    monkeypatch: pytest.MonkeyPatch, backend: str, expected: int
) -> None:
    monkeypatch.setattr(jax, "default_backend", lambda: backend)
    out = skip_on_cpu(jnp.array(False), lambda x: x + 1, lambda x: x - 1, 1)
    assert out == expected


@dataclass
class _Strict:
    values: jax.Array

    @skip_post_init_if_disabled
    def __post_init__(self) -> None:
        assert isinstance(self.values, jax.Array) or hasattr(self.values, "dtype")
        assert self.values.ndim == 1, "values must be 1-D"


@dataclass
class _StrictOuter:
    inner: _Strict

    @skip_post_init_if_disabled
    def __post_init__(self) -> None:
        assert self.inner.values.ndim == 1, "inner values must be 1-D"


class TestPlaceholderUnflatten:
    """Unflatten skips validation for placeholder leaves and keeps it for arrays."""

    def test_object_sentinels_skip_validation(self) -> None:
        _, treedef = jax.tree.flatten(_Strict(jnp.arange(3.0)))
        rebuilt = jax.tree.unflatten(treedef, [object()])
        assert not isinstance(rebuilt.values, jax.Array)

    def test_none_erasure_skips_validation(self) -> None:
        _, treedef = jax.tree.flatten(_Strict(jnp.arange(3.0)))
        rebuilt = jax.tree.unflatten(treedef, [None])
        assert rebuilt.values is None

    def test_shape_placeholders_skip_validation(self) -> None:
        rebuilt = jax.tree.map(lambda x: x.shape, _Strict(jnp.arange(3.0)))
        assert rebuilt.values == (3,)

    def test_real_leaves_still_validate(self) -> None:
        _, treedef = jax.tree.flatten(_Strict(jnp.arange(3.0)))
        with pytest.raises(AssertionError, match="1-D"):
            jax.tree.unflatten(treedef, [jnp.zeros((2, 2))])
        ok = jax.tree.unflatten(treedef, [jnp.arange(5.0)])
        assert ok.values.shape == (5,)

    def test_nested_placeholders_skip_outer_validation(self) -> None:
        _, treedef = jax.tree.flatten(_StrictOuter(_Strict(jnp.arange(3.0))))
        rebuilt = jax.tree.unflatten(treedef, [object()])
        assert not isinstance(rebuilt.inner.values, jax.Array)
