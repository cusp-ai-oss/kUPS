# Copyright 2024-2026 Cusp AI
# SPDX-License-Identifier: Apache-2.0

"""Tests for propagator functionality."""

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from functools import partial

import jax
import jax.numpy as jnp
import numpy.testing as npt
import pytest
from jax import Array

from kups.core.assertion import runtime_assert
from kups.core.data.table import Table
from kups.core.lens import SimpleLens, bind, lens, view
from kups.core.parameter_scheduler import (
    AcceptanceHistory,
    Correlation,
    ParameterSchedulerState,
    acceptance_target_schedule,
)
from kups.core.patch import Accept, IdPatch, WithPatch
from kups.core.propagator import (
    BakeConstantsPropagator,
    CachePropagator,
    LoopPropagator,
    MCMCPropagator,
    PalindromePropagator,
    ResetOnErrorPropagator,
    ScheduledPropertyPropagator,
    SequentialPropagator,
    StatePropertySum,
    SwitchPropagator,
    _apply_selected,
    _cond_or_zeros,
    _weighted_choice,
    compose_propagators,
    propagate_and_fix,
    propagator_with_assertions,
    propose_mixed,
)
from kups.core.result import Result, as_result_function
from kups.core.schedule import (
    ExponentialSchedule,
    LinearSchedule,
    PropertyScheduler,
)
from kups.core.typing import SystemId
from kups.core.utils.jax import dataclass, field, key_chain


# Test fixtures and helpers
@contextmanager
def _enable_x64(enabled: bool) -> Iterator[None]:
    """Scoped precision; `jax.enable_x64` only exists from jax 0.8."""
    prev = jax.config.read("jax_enable_x64")
    jax.config.update("jax_enable_x64", enabled)
    try:
        yield
    finally:
        jax.config.update("jax_enable_x64", prev)


@dataclass
class ExampleState:
    """Simple test state for propagator testing."""

    value: float = field(default=1.0)
    array_data: Array = field(default_factory=lambda: jnp.array([1.0, 2.0, 3.0]))
    cached_result: float = field(default=0.0)
    switch_probabilities: Array = field(
        default_factory=lambda: jnp.array([0.5, 0.3, 0.2])
    )
    scheduler_params: Table[SystemId, ParameterSchedulerState[Array]] = field(
        default_factory=lambda: Table.arange(
            ParameterSchedulerState(
                value=jnp.array([1.0, 2.0]),
                multiplicity=jnp.array([1.1, 1.1]),
                target=jnp.array([0.5, 0.5]),
                tolerance=jnp.array([0.1, 0.1]),
                correlation=Correlation.NEGATIVE,
                bounds=(None, None),
                history=AcceptanceHistory(
                    values=jnp.zeros((2, 5)),  # 2 systems, 5 history length
                    index=jnp.array([0, 0]),
                ),
            ),
            label=SystemId,
        )
    )
    step: Array = field(default_factory=lambda: jnp.array(0))
    num_systems: int = field(default=2, static=True)


@dataclass
class ArrayPatch:
    """Patch that modifies array data in the state."""

    increment: jax.Array = field(default_factory=lambda: jnp.ones(()))

    def __call__(self, state: ExampleState, accept: Accept) -> ExampleState:
        # Apply increment only where accept is True
        sys_idx = accept.index
        new_value = jnp.where(
            accept[sys_idx][0], state.array_data + self.increment, state.array_data
        )
        new_state = bind(state).focus(lambda s: s.array_data).set(new_value)
        return new_state


@dataclass
class ExamplePatch:
    """Test patch that adds a value to the state."""

    increment: jax.Array = field(default_factory=lambda: jnp.ones(()))

    def __call__(self, state: ExampleState, accept: Accept) -> ExampleState:
        # Apply increment only where accept is True
        sys_idx = accept.index
        new_value = jnp.where(
            accept[sys_idx][0], state.value + self.increment, state.value
        )
        new_state = bind(state).focus(lambda s: s.value).set(new_value)
        return new_state


@dataclass
class AddableProperty:
    """Test property that implements the Addable protocol."""

    magnitude: float = field(default=1.0)

    def __add__(self, other):
        return AddableProperty(magnitude=self.magnitude + other.magnitude)


@dataclass
class ExtendedTestPatch:
    """Extended test patch for propagator testing."""

    increment: float = field(default=1.0)

    def __call__(self, state: ExampleState, accept: Array) -> ExampleState:
        # Apply increment where accept is True
        new_value = jnp.where(accept, state.value + self.increment, state.value)
        new_state = bind(state).focus(lambda s: s.value).set(new_value)
        return new_state


# Helper functions for lens creation
def get_schedule_params(
    state: ExampleState,
) -> Table[SystemId, ParameterSchedulerState[Array]]:
    """Get parameter scheduler parameters from test state."""
    return state.scheduler_params


def get_num_systems(state: ExampleState) -> int:
    """Get number of systems from test state."""
    return state.num_systems


# Helper functions for extended test state access
def get_array_data(state: ExampleState) -> Array:
    """Get array data from test state."""
    return state.array_data


def get_cached_result(state: ExampleState) -> float:
    """Get cached result from test state."""
    return state.cached_result


def get_switch_probabilities(state: ExampleState) -> Array:
    """Get switch probabilities from test state."""
    return state.switch_probabilities


def get_step(state: ExampleState) -> Array:
    """Get step number from test state."""
    return state.step


def get_value(state: ExampleState) -> float:
    """Get value from test state."""
    return state.value


def get_extended_scheduler_params(
    state: ExampleState,
) -> ParameterSchedulerState[Array]:
    return state.scheduler_params


@pytest.fixture
def simple_state():
    """Create a simple test state."""
    return ExampleState()


@pytest.fixture
def rng_key():
    """Create a JAX random key."""
    return jax.random.key(42)


@pytest.fixture
def test_state():
    """Create an extended test state."""
    return ExampleState()


class TestComposePropagators:
    """Tests for compose_propagators function."""

    def test_compose_propagators(self, simple_state, rng_key):
        """Test composing single and multiple propagators."""

        def increment_propagator(key: Array, state: ExampleState) -> ExampleState:
            return bind(state).focus(lambda s: s.value).set(state.value + 1.0)

        def multiply_propagator(key: Array, state: ExampleState) -> ExampleState:
            return bind(state).focus(lambda s: s.value).set(state.value * 2.0)

        # Single propagator
        composed = compose_propagators(increment_propagator)
        result = composed(rng_key, simple_state)
        assert result.value == 2.0

        # Multiple propagators: (1.0 + 1.0) * 2.0 = 4.0
        composed = compose_propagators(increment_propagator, multiply_propagator)
        result = composed(rng_key, simple_state)
        assert result.value == 4.0

        # Also serves as simple propagator protocol test
        result = increment_propagator(rng_key, simple_state)
        assert result.value == 2.0

    def test_empty_propagators_assertion(self, simple_state, rng_key):
        """Test that composing no propagators raises an assertion error."""

        with pytest.raises(
            AssertionError, match="At least one propagator must be provided"
        ):
            compose_propagators()


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_weighted_choice_keeps_first_bin_on_tie(rng_key, dtype):
    u = jax.random.uniform(rng_key, dtype=dtype)
    probabilities = jnp.array([1 - u, 0, u], dtype=dtype)
    assert jax.random.choice(rng_key, 3, p=probabilities) == 0
    assert jax.jit(_weighted_choice)(rng_key, probabilities) == 0


def test_weighted_choice_adds_no_loop_to_random_draw(rng_key):
    draw = jax.jit(jax.random.uniform).lower(rng_key).as_text()
    choice = jax.jit(_weighted_choice).lower(rng_key, jnp.ones(3) / 3).as_text()
    assert choice.count("stablehlo.while") == draw.count("stablehlo.while")


def _scale_move(key, x, scale=1):
    return scale * x, Table.arange(jnp.zeros(1), label=SystemId)


@pytest.mark.parametrize("weights", [(1.0,), (1.0, 2.0, 3.0), (0.0, 3.0, 0.0, 2.0)])
@pytest.mark.parametrize("x64", [False, True])
def test_weighted_proposal_matches_choice(rng_key, weights, x64):
    moves = tuple(partial(_scale_move, scale=i + 1) for i in range(len(weights)))

    def draw(key, x):
        chain = key_chain(key)
        next(chain)
        probs = jnp.array(weights) / sum(weights)
        expected = jax.random.choice(next(chain), len(weights), p=probs)
        with jax.disable_jit():
            value, _, which = propose_mixed(key, x, moves, weights)
        return value, (which, expected)

    with _enable_x64(x64):
        keys = jax.random.split(rng_key, 256)
        sample = jax.value_and_grad(draw, argnums=1, has_aux=True)
        (values, (indices, expected)), slopes = jax.jit(jax.vmap(sample, (0, None)))(
            keys, 2.0
        )
        npt.assert_array_equal(indices, expected, strict=True)
        npt.assert_array_equal(values, 2 * (expected + 1))
        npt.assert_array_equal(slopes, expected + 1)


def test_weighted_proposal_rejects_missing_weight(rng_key):
    with pytest.raises(ValueError, match="one weight per proposal"):
        propose_mixed(rng_key, 0, (_scale_move, _scale_move), (1.0,))


class TestMCMCPropagator:
    """Tests for MCMCPropagator class."""

    @pytest.fixture
    def schedule_param_lens(self):
        return SimpleLens(get_schedule_params)

    @pytest.fixture
    def parameter_scheduler(self, schedule_param_lens):
        return PropertyScheduler(
            lens=schedule_param_lens,
            schedule=Table.transform(acceptance_target_schedule),
        )

    @staticmethod
    def _changes_fn(key: Array, state: ExampleState, /):
        """ChangesFn: returns (increment, log_ratio)."""
        increment = jax.random.normal(key) * 0.1
        log_ratio = Table.arange(jnp.array([1.0, 1.0]), label=SystemId)
        return increment, log_ratio

    @staticmethod
    def _patch_fn(key: Array, state: ExampleState, proposal: float):
        """PatchFn: converts increment to ExamplePatch."""
        return ExamplePatch(increment=proposal)

    @staticmethod
    def _probability_ratio_fn(state: ExampleState, patch: ExamplePatch):
        log_ratio = -jnp.abs(patch.increment) * 10.0
        ratio = jnp.exp(log_ratio)
        return WithPatch(Table.arange(jnp.array([ratio, ratio]), label=SystemId), patch)

    def test_mcmc_propagator_basic(
        self,
        simple_state,
        rng_key,
        schedule_param_lens,
        parameter_scheduler,
    ):
        """Test MCMC propagator init, call, multiple schedulers."""
        propagator = MCMCPropagator(
            patch_fn=self._patch_fn,
            propose_fns=(self._changes_fn,),
            log_probability_ratio_fn=self._probability_ratio_fn,
            parameter_schedulers=(parameter_scheduler,),
        )
        assert len(propagator.parameter_schedulers) == 1

        result = propagator(rng_key, simple_state)
        assert isinstance(result, ExampleState)
        assert hasattr(result, "value")
        assert hasattr(result, "scheduler_params")

        # Multiple schedulers (same scheduler twice)
        scheduler2 = PropertyScheduler(
            lens=schedule_param_lens,
            schedule=Table.transform(acceptance_target_schedule),
        )
        propagator_multi = MCMCPropagator(
            patch_fn=self._patch_fn,
            propose_fns=(self._changes_fn, self._changes_fn),
            log_probability_ratio_fn=self._probability_ratio_fn,
            parameter_schedulers=(parameter_scheduler, scheduler2),
        )
        result = propagator_multi(rng_key, simple_state)
        assert isinstance(result, ExampleState)

    def test_mcmc_propagator_acceptance_and_determinism(
        self, simple_state, parameter_scheduler
    ):
        """Test acceptance logic and deterministic behavior with same seed."""

        def fixed_changes(key: Array, state: ExampleState, /):
            log_ratio = Table.arange(jnp.array([1.0, 1.0]), label=SystemId)
            return jnp.array(0.5), log_ratio

        def always_accept(state: ExampleState, patch: ExamplePatch):
            return WithPatch(
                Table.arange(jnp.log(jnp.array([1.0, 1.0])), label=SystemId),
                IdPatch(),
            )

        propagator = MCMCPropagator(
            patch_fn=self._patch_fn,
            propose_fns=(fixed_changes,),
            log_probability_ratio_fn=always_accept,
            parameter_schedulers=(parameter_scheduler,),
        )

        key = jax.random.key(0)
        result = propagator(key, simple_state)
        assert isinstance(result, ExampleState)
        assert result.value == simple_state.value + 0.5

        # Determinism
        def det_changes(key: Array, state: ExampleState, /):
            return jnp.array(1.0), Table.arange(jnp.array([1.0, 1.0]), label=SystemId)

        def det_probability(state: ExampleState, patch: ExamplePatch):
            return WithPatch(Table.arange(jnp.array([0.7, 0.7]), label=SystemId), patch)

        propagator2 = MCMCPropagator(
            patch_fn=self._patch_fn,
            propose_fns=(det_changes,),
            log_probability_ratio_fn=det_probability,
            parameter_schedulers=(parameter_scheduler,),
        )

        key = jax.random.key(12345)
        result1 = propagator2(key, simple_state)
        key = jax.random.key(12345)
        result2 = propagator2(key, simple_state)
        npt.assert_array_equal(result1.value, result2.value)

    @pytest.mark.parametrize("log_ratio", [-20.0, -1e8, -1e30])
    def test_zero_uniform_draw_rejects_a_hopeless_move(
        self, simple_state, parameter_scheduler, log_ratio
    ):
        """In float32, seed 3155069 makes system 0's acceptance draw exactly 0.0.

        A move whose log acceptance ratio is far below the smallest nonzero draw must
        still be rejected; ``log(0) = -inf`` accepted every finite ratio.
        """
        with _enable_x64(False):
            key = jax.random.key(3155069)
            chain = key_chain(key)
            next(chain), next(chain)  # proposal and patch keys
            assert jax.random.uniform(next(chain), (2,))[0] == 0

            def changes(key, state, /):
                return jnp.array(1.0), Table.arange(jnp.zeros(2), label=SystemId)

            def density(state, patch):
                return WithPatch(
                    Table.arange(jnp.full(2, log_ratio), label=SystemId), IdPatch()
                )

            propagator = MCMCPropagator(
                self._patch_fn, (changes,), density, (parameter_scheduler,)
            )
            result = propagator(key, simple_state)
        accepted = result.scheduler_params.data.history.values[:, 0]
        npt.assert_array_equal(accepted, False)
        npt.assert_array_equal(result.value, simple_state.value)

    @pytest.mark.parametrize("log_ratio", [0.0, -jnp.inf])
    def test_noop_skips_density_but_updates_acceptance(
        self, simple_state, parameter_scheduler, log_ratio
    ):
        calls = []

        def changes(key, state, /):
            return state.array_data[0], Table.arange(
                jnp.full(2, log_ratio), label=SystemId
            )

        def patch(key, state, increment):
            jax.debug.callback(lambda: calls.append("patch"), ordered=True)
            return ExamplePatch(increment)

        def density(state, patch):
            jax.debug.callback(lambda: calls.append("density"), ordered=True)
            return WithPatch(Table.arange(jnp.zeros(2), label=SystemId), IdPatch())

        propagator = MCMCPropagator(
            patch,
            (changes,),
            density,
            (parameter_scheduler,),
            is_noop=lambda state, increment: increment == 0,
        )
        step = jax.jit(propagator)
        empty = replace(simple_state, array_data=jnp.zeros(3))
        result = step(jax.random.key(0), empty)
        jax.block_until_ready(result)
        jax.effects_barrier()
        assert calls == ["patch"]
        npt.assert_array_equal(result.value, empty.value)
        npt.assert_array_equal(result.scheduler_params.data.history.index, [1, 1])
        npt.assert_array_equal(
            result.scheduler_params.data.history.values[:, 0], log_ratio == 0
        )

        # Reuse the compiled function with a real change; both stages must run.
        result = step(jax.random.key(0), simple_state)
        jax.block_until_ready(result)
        jax.effects_barrier()
        assert calls == ["patch", "patch", "density"]
        npt.assert_array_equal(result.value, simple_state.value + (log_ratio == 0))

    def test_noop_preserves_mixed_move_trajectory(
        self, simple_state, parameter_scheduler
    ):
        def sparse_changes(key, state, /):
            increment = jax.random.randint(key, (), 0, 2).astype(float) * 0.25
            return increment, Table.arange(jnp.array([-0.7, -1.3]), label=SystemId)

        def fixed_changes(key, state, /):
            return jnp.array(0.5), Table.arange(jnp.zeros(2), label=SystemId)

        def patch(key, state, increment):
            # A random patch makes changes to the patch-key stream observable.
            return ExamplePatch(increment * jax.random.uniform(key))

        def density(state, patch):
            return WithPatch(
                Table.arange(jnp.full(2, -jnp.abs(patch.increment)), label=SystemId),
                IdPatch(),
            )

        def second_scheduler(state, accept):
            return replace(state, step=state.step + 1)

        baseline = MCMCPropagator(
            patch,
            (sparse_changes, fixed_changes),
            density,
            (parameter_scheduler, second_scheduler),
            weights=(0.7, 0.3),
        )
        guarded = replace(baseline, is_noop=lambda state, increment: increment == 0)
        reference = candidate = simple_state
        original_step, guarded_step = jax.jit(baseline), jax.jit(guarded)
        for key in jax.random.split(jax.random.key(32), 48):
            reference = original_step(key, reference)
            candidate = guarded_step(key, candidate)
            for left, right in zip(
                jax.tree.leaves(reference), jax.tree.leaves(candidate), strict=True
            ):
                npt.assert_array_equal(left, right)
        assert candidate.value != simple_state.value
        assert 0 < candidate.step < 48

    @pytest.mark.parametrize(
        "bumped",
        [
            ("step", "cached_result", "array_data"),
            ("step", "step", None),  # a shared leaf and a no-op scheduler
            (None, None),  # no scheduler changes the state
            ("step",),
        ],
    )
    def test_only_selected_move_scheduler_runs(self, simple_state, bumped):
        increments = (1.0, 2.0, 4.0)[: len(bumped)]

        def propose(increment):
            def changes(key, state, /):
                return jnp.array(increment), Table.arange(jnp.zeros(2), label=SystemId)

            return changes

        def bump(name):
            def scheduler(state, accept):
                if name is None:
                    return state
                return replace(state, **{name: getattr(state, name) + 1})

            return scheduler

        def density(state, patch):
            return WithPatch(Table.arange(jnp.zeros(2), label=SystemId), IdPatch())

        step = jax.jit(
            MCMCPropagator(
                self._patch_fn,
                tuple(map(propose, increments)),
                density,
                tuple(map(bump, bumped)),
            )
        )
        state, taken = simple_state, set()
        for key in jax.random.split(jax.random.key(5), 12):
            new = step(key, state)
            move = increments.index(float(new.value - state.value))
            taken.add(move)
            for name in ("step", "cached_result", "array_data"):
                npt.assert_array_equal(
                    getattr(new, name), getattr(state, name) + (bumped[move] == name)
                )
            state = new
        assert taken == set(range(len(bumped)))

    @pytest.mark.parametrize("guarded", [False, True])
    @pytest.mark.parametrize("increment", [0.0, 1.0])
    def test_density_patch_applies_per_system_acceptance(
        self, simple_state, parameter_scheduler, guarded, increment
    ):
        @dataclass
        class CountAccepted:
            def __call__(self, state, accept):
                return replace(
                    state, array_data=state.array_data.at[:2].add(accept.data)
                )

        def changes(key, state, /):
            return state.array_data[2], Table.arange(jnp.zeros(2), label=SystemId)

        def density(state, patch):
            # System 0 always accepts, system 1 always rejects.
            log_ratio = Table.arange(jnp.array([0.0, -jnp.inf]), label=SystemId)
            return WithPatch(log_ratio, CountAccepted())

        propagator = MCMCPropagator(
            self._patch_fn,
            (changes,),
            density,
            (parameter_scheduler,),
            is_noop=(lambda state, inc: inc == 0) if guarded else None,
        )
        state = replace(simple_state, array_data=jnp.array([0.0, 0.0, increment]))
        result = jax.jit(propagator)(jax.random.key(0), state)
        noop = guarded and increment == 0
        npt.assert_array_equal(result.value, state.value + increment)
        npt.assert_array_equal(result.array_data[:2], [0, 0] if noop else [1, 0])
        # Skipped densities count as zero, so empty moves accept everywhere.
        npt.assert_array_equal(
            result.scheduler_params.data.history.values[:, 0], [True, noop]
        )

    @pytest.mark.parametrize("mode", ["jit", "disable_jit", "disable_jit_vmap"])
    @pytest.mark.parametrize("noop", [False, True])
    def test_cond_or_zeros_traces_fn_once(self, mode, noop):
        calls = []

        def fn(x):
            calls.append(x)
            return Table.arange(2 * x, label=SystemId), (x.astype(int), jnp.ones(()))

        def run(pred, x):
            # Tables validate their rows when rebuilt, so the caller rebuilds them.
            table, rest = _cond_or_zeros(pred, fn, x)
            assert isinstance(table, Table)
            return table.data, *rest

        x = jnp.array([1.5, -2.0, 3.0])
        if mode == "jit":
            out = jax.jit(run)(noop, x)
        else:
            with jax.disable_jit():
                if mode == "disable_jit":
                    out = run(jnp.array(noop), x)
                else:
                    out = jax.vmap(run)(jnp.array([noop, not noop]), jnp.stack([x, x]))
                    out = [leaf[0] for leaf in out]
        assert len(calls) == 1
        data, rounded, one = out
        npt.assert_array_equal(data, 0 if noop else 2 * x)
        npt.assert_array_equal(rounded, 0 if noop else x.astype(int))
        assert rounded.dtype == x.astype(int).dtype
        assert one == (not noop)

    def test_noop_keeps_proposal_and_active_branch_assertions(
        self, simple_state, parameter_scheduler
    ):
        def changes(key, state, /):
            runtime_assert(state.step >= 0, "invalid proposal")
            return state.array_data[0], Table.arange(jnp.zeros(2), label=SystemId)

        def patch(key, state, increment):
            return ExamplePatch(increment)

        def density(state, patch):
            runtime_assert(patch.increment != 0, "empty density evaluated")
            runtime_assert(patch.increment < 2, "invalid density")
            return WithPatch(Table.arange(jnp.zeros(2), label=SystemId), IdPatch())

        propagator = MCMCPropagator(
            patch,
            (changes,),
            density,
            (parameter_scheduler,),
            is_noop=lambda state, increment: increment == 0,
        )
        step = jax.jit(as_result_function(ResetOnErrorPropagator(propagator)))
        empty = replace(simple_state, array_data=jnp.zeros(3))
        result = step(jax.random.key(0), empty)
        result.raise_assertion()
        assert result.value.scheduler_params.data.history.index[0] == 1
        invalid = replace(empty, step=jnp.array(-1))
        result = step(jax.random.key(0), invalid)
        with pytest.raises(AssertionError, match="invalid proposal"):
            result.raise_assertion()
        npt.assert_array_equal(result.value.scheduler_params.data.history.index, [0, 0])
        result = step(
            jax.random.key(0), replace(simple_state, array_data=jnp.full(3, 2.0))
        )
        with pytest.raises(AssertionError, match="invalid density"):
            result.raise_assertion()
        npt.assert_array_equal(result.value.value, simple_state.value)


def test_reset_on_error_keeps_the_kept_part():
    @dataclass
    class _Pair:
        a: Array
        b: Array

    def failing(key: Array, state: _Pair) -> _Pair:
        runtime_assert(state.a.sum() < 0, "fails")
        return _Pair(state.a + 1, state.b + 1)

    state = _Pair(jnp.zeros(2), jnp.zeros(2))
    keep_b = ResetOnErrorPropagator(failing, keep=lens(lambda s: s.b, cls=_Pair))
    out = jax.jit(as_result_function(keep_b))(jax.random.key(0), state).value
    npt.assert_array_equal(out.a, 0)
    npt.assert_array_equal(out.b, 1)
    reset = jax.jit(as_result_function(ResetOnErrorPropagator(failing)))
    out = reset(jax.random.key(0), state).value
    npt.assert_array_equal(out.b, 0)


class TestPropagatorIntegration:
    """Integration tests combining different propagator features."""

    def test_composed_mcmc_propagators(self, simple_state, rng_key):
        """Test composing multiple MCMC propagators."""

        schedule_param_lens = SimpleLens(get_schedule_params)

        def changes_fn(key: Array, state: ExampleState, /):
            increment = jax.random.normal(key) * 0.1
            return increment, Table.arange(jnp.array([1.0, 1.0]), label=SystemId)

        def patch_fn(key: Array, state: ExampleState, proposal):
            return ExamplePatch(increment=proposal)

        def probability_ratio_fn(state: ExampleState, patch: ExamplePatch):
            log_ratio = -jnp.abs(patch.increment) * 10.0
            ratio = jnp.exp(log_ratio)
            return WithPatch(
                Table.arange(jnp.array([ratio, ratio]), label=SystemId), patch
            )

        parameter_scheduler = PropertyScheduler(
            lens=schedule_param_lens,
            schedule=Table.transform(acceptance_target_schedule),
        )

        mcmc1 = MCMCPropagator(
            patch_fn=patch_fn,
            propose_fns=(changes_fn,),
            log_probability_ratio_fn=probability_ratio_fn,
            parameter_schedulers=(parameter_scheduler,),
        )

        mcmc2 = MCMCPropagator(
            patch_fn=patch_fn,
            propose_fns=(changes_fn,),
            log_probability_ratio_fn=probability_ratio_fn,
            parameter_schedulers=(parameter_scheduler,),
        )

        composed = compose_propagators(mcmc1, mcmc2)
        result = composed(rng_key, simple_state)

        assert isinstance(result, ExampleState)


class TestStatePropertySum:
    """Tests for StatePropertySum class."""

    def test_single_property(self, test_state, rng_key):
        """Test StatePropertySum with a single property."""

        def property_fn(key: Array, state: ExampleState) -> AddableProperty:
            return AddableProperty(magnitude=state.value * 2.0)

        prop_sum = StatePropertySum(properties=(property_fn,))
        result = prop_sum(rng_key, test_state)

        assert isinstance(result, AddableProperty)
        assert result.magnitude == 2.0  # 1.0 * 2.0

    def test_multiple_properties(self, test_state, rng_key):
        """Test StatePropertySum with multiple properties."""

        def property_fn1(key: Array, state: ExampleState) -> AddableProperty:
            return AddableProperty(magnitude=state.value)

        def property_fn2(key: Array, state: ExampleState) -> AddableProperty:
            return AddableProperty(magnitude=state.value * 3.0)

        def property_fn3(key: Array, state: ExampleState) -> AddableProperty:
            return AddableProperty(magnitude=5.0)

        prop_sum = StatePropertySum(
            properties=(property_fn1, property_fn2, property_fn3)
        )
        result = prop_sum(rng_key, test_state)

        assert isinstance(result, AddableProperty)
        # Should sum: 1.0 + 3.0 + 5.0 = 9.0
        assert result.magnitude == 9.0

    def test_empty_properties_tuple(self, test_state, rng_key):
        """Test StatePropertySum with empty properties tuple raises IndexError."""
        prop_sum = StatePropertySum(properties=())

        with pytest.raises(IndexError):
            prop_sum(rng_key, test_state)


class TestCachePropagator:
    """Tests for CachePropagator class."""

    def test_cache_propagator_basic(self, test_state, rng_key):
        """Test basic CachePropagator functionality."""

        def compute_function(key: Array, state: ExampleState) -> float:
            return state.value * 10.0

        def update_function(state: ExampleState, value: float) -> ExampleState:
            return bind(state).focus(lambda s: s.cached_result).set(value)

        cache_propagator = CachePropagator(
            function=compute_function, update=update_function
        )

        result = cache_propagator(rng_key, test_state)

        assert result.cached_result == 10.0  # 1.0 * 10.0
        assert result.value == 1.0

    def test_cache_propagator_complex_state(self, rng_key):
        """Test CachePropagator with complex state updates."""

        state = ExampleState(value=5.0, array_data=jnp.array([10.0, 20.0, 30.0]))

        def compute_array_sum(key: Array, state: ExampleState) -> float:
            return float(jnp.sum(state.array_data))

        def update_both_fields(state: ExampleState, value: float) -> ExampleState:
            new_state = bind(state).focus(lambda s: s.cached_result).set(value)
            new_state = bind(new_state).focus(lambda s: s.value).set(value / 10.0)
            return new_state

        cache_propagator = CachePropagator(
            function=compute_array_sum, update=update_both_fields
        )

        result = cache_propagator(rng_key, state)

        assert result.cached_result == 60.0  # 10 + 20 + 30
        assert result.value == 6.0  # 60 / 10


class TestSwitchPropagator:
    """Tests for SwitchPropagator class."""

    def test_switch_propagator_basic(self, test_state, rng_key):
        """Test basic SwitchPropagator functionality."""

        def prop1(key: Array, state: ExampleState) -> ExampleState:
            return bind(state).focus(lambda s: s.value).set(state.value + 1.0)

        def prop2(key: Array, state: ExampleState) -> ExampleState:
            return bind(state).focus(lambda s: s.value).set(state.value * 2.0)

        def prop3(key: Array, state: ExampleState) -> ExampleState:
            return bind(state).focus(lambda s: s.value).set(state.value - 0.5)

        probabilities_view = view(get_switch_probabilities)

        switch_propagator = SwitchPropagator(
            propagators=(prop1, prop2, prop3), probabilities=probabilities_view
        )

        result = switch_propagator(rng_key, test_state)

        assert isinstance(result, ExampleState)
        assert result.value != test_state.value

    def test_switch_propagator_deterministic_selection(self, rng_key):
        """Test SwitchPropagator with deterministic probabilities."""

        state = ExampleState(switch_probabilities=jnp.array([1.0, 0.0]))

        def prop1(key: Array, state: ExampleState) -> ExampleState:
            return bind(state).focus(lambda s: s.value).set(100.0)

        def prop2(key: Array, state: ExampleState) -> ExampleState:
            return bind(state).focus(lambda s: s.value).set(200.0)

        probabilities_view = view(get_switch_probabilities)

        switch_propagator = SwitchPropagator(
            propagators=(prop1, prop2), probabilities=probabilities_view
        )

        result = switch_propagator(rng_key, state)

        assert result.value == 100.0

    def test_switch_propagator_empty_propagators(self):
        """Test SwitchPropagator raises error with no propagators."""

        probabilities_view = view(get_switch_probabilities)

        with pytest.raises(
            ValueError, match="At least one propagator must be provided"
        ):
            SwitchPropagator(propagators=(), probabilities=probabilities_view)

    def test_switch_propagator_probability_mismatch(self, test_state, rng_key):
        """Test SwitchPropagator with mismatched probabilities and propagators."""

        def prop1(key: Array, state: ExampleState) -> ExampleState:
            return state

        state = ExampleState(switch_probabilities=jnp.array([0.5, 0.5]))
        probabilities_view = view(get_switch_probabilities)

        switch_propagator = SwitchPropagator(
            propagators=(prop1,),
            probabilities=probabilities_view,
        )

        with pytest.raises(AssertionError, match="Number of probabilities must match"):
            switch_propagator(rng_key, state)

    def test_switch_propagator_multidimensional_probabilities(self, rng_key):
        """Test SwitchPropagator with multidimensional probabilities."""

        state = ExampleState(switch_probabilities=jnp.array([[0.5, 0.5], [0.3, 0.7]]))

        def prop1(key: Array, state: ExampleState) -> ExampleState:
            return state

        def prop2(key: Array, state: ExampleState) -> ExampleState:
            return state

        probabilities_view = view(get_switch_probabilities)

        switch_propagator = SwitchPropagator(
            propagators=(prop1, prop2), probabilities=probabilities_view
        )

        with pytest.raises(AssertionError, match="Probabilities must be a 1D array"):
            switch_propagator(rng_key, state)


class TestSequentialPropagator:
    """Tests for SequentialPropagator class."""

    def test_sequential_propagator(self, test_state, rng_key):
        """Test SequentialPropagator with single and multiple propagators."""

        def prop1(key: Array, state: ExampleState) -> ExampleState:
            return bind(state).focus(lambda s: s.value).set(state.value + 10.0)

        def prop2(key: Array, state: ExampleState) -> ExampleState:
            return bind(state).focus(lambda s: s.value).set(state.value * 2.0)

        def prop3(key: Array, state: ExampleState) -> ExampleState:
            return bind(state).focus(lambda s: s.value).set(state.value - 5.0)

        # Multiple propagators: ((1 + 10) * 2) - 5 = 17
        sequential_propagator = SequentialPropagator(propagators=(prop1, prop2, prop3))
        result = sequential_propagator(rng_key, test_state)
        assert result.value == 17.0

        # Single propagator: 1 + 10 = 11
        single_propagator = SequentialPropagator(propagators=(prop1,))
        result = single_propagator(rng_key, test_state)
        assert result.value == 11.0

    def test_sequential_propagator_empty(self):
        """Test SequentialPropagator with no propagators."""

        with pytest.raises(AssertionError):
            SequentialPropagator(propagators=())


class TestPalindromePropagator:
    """Tests for PalindromePropagator class."""

    def test_palindrome_propagator_arithmetic(self, test_state, rng_key):
        """Test PalindromePropagator arithmetic with 2 and 3 operations, detailed balance, and vs sequential."""

        def add_prop(key: Array, state: ExampleState) -> ExampleState:
            return bind(state).focus(lambda s: s.value).set(state.value + 10.0)

        def multiply_prop(key: Array, state: ExampleState) -> ExampleState:
            return bind(state).focus(lambda s: s.value).set(state.value * 2.0)

        # Basic 2-op: Forward: 1->11->22, Reverse: 22->44->54
        palindrome = PalindromePropagator(propagators=(add_prop, multiply_prop))
        result = palindrome(rng_key, test_state)
        assert result.value == 54.0

        # Detailed balance property
        def reversible_add(key: Array, state: ExampleState) -> ExampleState:
            return bind(state).focus(lambda s: s.value).set(state.value + 1.0)

        def reversible_scale(key: Array, state: ExampleState) -> ExampleState:
            return bind(state).focus(lambda s: s.value).set(state.value * 1.1)

        palindrome_db = PalindromePropagator(
            propagators=(reversible_add, reversible_scale)
        )
        result = palindrome_db(rng_key, test_state)
        # Forward: 1->2->2.2, Reverse: 2.2->2.42->3.42
        npt.assert_allclose(result.value, 3.42, rtol=1e-10)

        # Three operations: Forward: 1->3->9->8, Reverse: 8->7->21->23
        def op1(key: Array, state: ExampleState) -> ExampleState:
            return bind(state).focus(lambda s: s.value).set(state.value + 2.0)

        def op2(key: Array, state: ExampleState) -> ExampleState:
            return bind(state).focus(lambda s: s.value).set(state.value * 3.0)

        def op3(key: Array, state: ExampleState) -> ExampleState:
            return bind(state).focus(lambda s: s.value).set(state.value - 1.0)

        palindrome_3 = PalindromePropagator(propagators=(op1, op2, op3))
        result = palindrome_3(rng_key, test_state)
        assert result.value == 23.0

        # Vs sequential comparison
        def increment_prop(key: Array, state: ExampleState) -> ExampleState:
            return bind(state).focus(lambda s: s.value).set(state.value + 1.0)

        def double_prop(key: Array, state: ExampleState) -> ExampleState:
            return bind(state).focus(lambda s: s.value).set(state.value * 2.0)

        sequential = SequentialPropagator(propagators=(increment_prop, double_prop))
        palindrome_cmp = PalindromePropagator(propagators=(increment_prop, double_prop))

        seq_result = sequential(rng_key, test_state)
        pal_result = palindrome_cmp(rng_key, test_state)

        assert seq_result.value == 4.0  # (1+1)*2
        assert pal_result.value == 9.0  # ((1+1)*2)*2+1
        assert seq_result.value != pal_result.value

    def test_palindrome_propagator_single(self, test_state, rng_key):
        """Test PalindromePropagator with single propagator."""

        def increment_prop(key: Array, state: ExampleState) -> ExampleState:
            return bind(state).focus(lambda s: s.value).set(state.value + 5.0)

        palindrome_propagator = PalindromePropagator(propagators=(increment_prop,))
        result = palindrome_propagator(rng_key, test_state)
        assert result.value == 11.0  # (1+5)+5

    def test_palindrome_propagator_empty(self):
        """Test PalindromePropagator with no propagators."""

        with pytest.raises(AssertionError):
            PalindromePropagator(propagators=())

    def test_palindrome_propagator_result_propagation(self, test_state, rng_key):
        """Test that PalindromePropagator properly propagates Results."""

        def prop_with_assertion(key: Array, state: ExampleState) -> ExampleState:
            new_state = bind(state).focus(lambda s: s.value).set(state.value + 1.0)
            runtime_assert(
                predicate=jnp.array(True),
                message="Test assertion",
                fmt_args={"value": new_state.value},
                fix_args=new_state.value,
            )
            return new_state

        palindrome_propagator = PalindromePropagator(propagators=(prop_with_assertion,))

        result = as_result_function(palindrome_propagator)(rng_key, test_state)

        assert len(result.assertions) > 0
        assert result.value.value == 3.0  # 1 + 1 + 1


class TestLoopPropagator:
    """Tests for LoopPropagator class."""

    def test_loop_propagator_repetitions(self, test_state, rng_key):
        """Test LoopPropagator with various repetition counts."""

        # Basic: 5 repetitions of +1
        def increment_prop(key: Array, state: ExampleState) -> ExampleState:
            return bind(state).focus(lambda s: s.value).set(state.value + 1.0)

        loop = LoopPropagator(propagator=increment_prop, repetitions=5)
        result = loop(rng_key, test_state)
        assert result.value == 6.0  # 1 + 5

        # Single iteration: *3
        def multiply_prop(key: Array, state: ExampleState) -> ExampleState:
            return bind(state).focus(lambda s: s.value).set(state.value * 3.0)

        loop_single = LoopPropagator(propagator=multiply_prop, repetitions=1)
        result = loop_single(rng_key, test_state)
        assert result.value == 3.0

        # Large iterations: 50 * +0.1
        def small_increment_prop(key: Array, state: ExampleState) -> ExampleState:
            return bind(state).focus(lambda s: s.value).set(state.value + 0.1)

        loop_large = LoopPropagator(propagator=small_increment_prop, repetitions=50)
        result = loop_large(rng_key, test_state)
        npt.assert_allclose(result.value, 6.0, rtol=1e-10)

    def test_loop_propagator_with_assertions(self, test_state, rng_key):
        """Test LoopPropagator handles assertions correctly."""

        def prop_with_assertions(key: Array, state: ExampleState) -> ExampleState:
            new_state = bind(state).focus(lambda s: s.value).set(state.value + 1.0)
            runtime_assert(
                new_state.value > 0,
                message="Value should be positive",
                fmt_args={"value": new_state.value},
            )
            return new_state

        loop_propagator = LoopPropagator(propagator=prop_with_assertions, repetitions=3)

        result = as_result_function(loop_propagator)(rng_key, test_state)

        assert result.value.value == 4.0  # 1 + 3
        assert len(result.assertions) > 0


class TestExtendedPropagatorIntegration:
    """Extended integration tests combining different propagator types."""

    def test_nested_propagator_composition(self, test_state, rng_key):
        """Test complex nesting of different propagator types."""

        def base_prop(key: Array, state: ExampleState) -> ExampleState:
            return bind(state).focus(lambda s: s.value).set(state.value + 1.0)

        loop_prop = LoopPropagator(propagator=base_prop, repetitions=3)

        def multiply_prop(key: Array, state: ExampleState) -> ExampleState:
            return bind(state).focus(lambda s: s.value).set(state.value * 2.0)

        sequential_prop = SequentialPropagator(propagators=(loop_prop, multiply_prop))

        def final_prop(key: Array, state: ExampleState) -> ExampleState:
            return bind(state).focus(lambda s: s.value).set(state.value - 1.0)

        final_composed = compose_propagators(sequential_prop, final_prop)

        result = final_composed(rng_key, test_state)

        # ((1 + 3) * 2) - 1 = 7
        assert result.value == 7.0

    def test_cache_and_switch_integration(self, rng_key):
        """Test integration of CachePropagator with SwitchPropagator."""

        def simple_prop1(key: Array, state: ExampleState) -> ExampleState:
            return bind(state).focus(lambda s: s.cached_result).set(25.0)

        def simple_prop2(key: Array, state: ExampleState) -> ExampleState:
            return bind(state).focus(lambda s: s.value).set(state.value * 2.0)

        state = ExampleState(
            value=5.0,
            switch_probabilities=jnp.array([1.0, 0.0]),
        )

        probabilities_view = view(get_switch_probabilities)
        switch_prop = SwitchPropagator(
            propagators=(simple_prop1, simple_prop2), probabilities=probabilities_view
        )

        result = switch_prop(rng_key, state)

        assert result.cached_result == 25.0
        assert result.value == 5.0

    def test_mcmc_with_sequential_and_loop(self, rng_key):
        """Test MCMC propagator integrated with sequential and loop propagators."""

        state = ExampleState(
            value=1.0,
            array_data=jnp.array([1.0, 2.0]),
        )

        def changes_fn(key: Array, state: ExampleState, /):
            return jnp.array(0.5), Table.arange(jnp.array([1.0, 1.0]), label=SystemId)

        def patch_fn(key: Array, state: ExampleState, proposal):
            return ArrayPatch(increment=proposal)

        def probability_fn(state: ExampleState, patch: ArrayPatch):
            return WithPatch(
                Table.arange(jnp.array([0.9, 0.9]), label=SystemId), IdPatch()
            )

        schedule_param_lens = SimpleLens(get_extended_scheduler_params)

        scheduler = PropertyScheduler(
            lens=schedule_param_lens,
            schedule=Table.transform(acceptance_target_schedule),
        )

        mcmc_prop = MCMCPropagator(
            patch_fn=patch_fn,
            propose_fns=(changes_fn,),
            log_probability_ratio_fn=probability_fn,
            parameter_schedulers=(scheduler,),
        )

        loop_mcmc = LoopPropagator(propagator=mcmc_prop, repetitions=2)

        def cleanup_prop(key: Array, state: ExampleState) -> ExampleState:
            return bind(state).focus(lambda s: s.value).set(jnp.round(state.value, 2))

        final_prop = SequentialPropagator(propagators=(loop_mcmc, cleanup_prop))

        result = final_prop(rng_key, state)

        assert isinstance(result, ExampleState)
        assert isinstance(result.value, (float, jnp.ndarray))


class TestScheduledPropertyPropagator:
    """Tests for ScheduledPropertyPropagator class."""

    def test_scheduled_propagator_basic(self, rng_key):
        """Test ScheduledPropertyPropagator with different schedules."""
        state = ExampleState(value=100.0, step=jnp.array(50))

        # Test linear schedule
        propagator = ScheduledPropertyPropagator(
            lens=SimpleLens(get_value),
            input_view=view(get_step),
            schedule=LinearSchedule(
                start=jnp.array(0.0),
                end=jnp.array(100.0),
                total_steps=jnp.array(100),
            ),
        )
        result = propagator(rng_key, state)
        npt.assert_array_almost_equal(result.value, 50.0)

        # Test exponential schedule
        exp_propagator = ScheduledPropertyPropagator(
            lens=SimpleLens(get_value),
            input_view=view(get_step),
            schedule=ExponentialSchedule(rate=jnp.array(0.9), bounds=(None, None)),
        )
        result = exp_propagator(rng_key, state)
        npt.assert_array_almost_equal(result.value, 90.0)

    def test_scheduled_propagator_composition_and_jit(self, rng_key):
        """Test ScheduledPropertyPropagator with composition and JIT."""
        state = ExampleState(value=100.0, step=jnp.array(0))

        decay_propagator = ScheduledPropertyPropagator(
            lens=SimpleLens(get_value),
            input_view=view(get_step),
            schedule=ExponentialSchedule(rate=jnp.array(0.9), bounds=(None, None)),
        )

        loop_propagator = LoopPropagator(propagator=decay_propagator, repetitions=3)

        @jax.jit
        def run(key, state):
            return loop_propagator(key, state)

        result = run(rng_key, state)
        npt.assert_array_almost_equal(result.value, 100.0 * 0.9**3)


class TestPropagatorWithAssertions:
    """Tests for propagator_with_assertions."""

    def test_propagator_with_assertions(self, simple_state, rng_key):
        """Test returns result, captures passing and failing assertions."""

        # Returns result
        def prop(key: Array, state: ExampleState) -> ExampleState:
            return bind(state).focus(lambda s: s.value).set(state.value + 1.0)

        fn = propagator_with_assertions(prop)
        result = fn(rng_key, simple_state)
        assert isinstance(result, Result)
        assert result.value.value == 2.0

        # Captures passing assertion
        def prop_pass(key: Array, state: ExampleState) -> ExampleState:
            new_state = bind(state).focus(lambda s: s.value).set(state.value + 1.0)
            runtime_assert(jnp.array(True), message="always passes")
            return new_state

        fn_pass = propagator_with_assertions(prop_pass)
        result = fn_pass(rng_key, simple_state)
        assert len(result.assertions) == 1
        assert not result.failed_assertions

        # Captures failing assertion
        def prop_fail(key: Array, state: ExampleState) -> ExampleState:
            runtime_assert(jnp.array(False), message="always fails")
            return state

        fn_fail = propagator_with_assertions(prop_fail)
        result = fn_fail(rng_key, simple_state)
        assert result.failed_assertions


class TestPropagateAndFix:
    """Tests for propagate_and_fix."""

    def test_propagate_and_fix(self, simple_state, rng_key):
        """Test succeeds without assertions and applies fix and retries."""

        # Succeeds without assertions
        def prop(key: Array, state: ExampleState) -> ExampleState:
            return bind(state).focus(lambda s: s.value).set(state.value + 1.0)

        fn = propagator_with_assertions(prop)
        result = propagate_and_fix(fn, rng_key, simple_state)
        assert result.value == 2.0

        # Applies fix and retries
        state = ExampleState(value=1.0)

        def prop_fix(key: Array, state: ExampleState) -> ExampleState:
            runtime_assert(
                jnp.array(state.value >= 5.0),
                message="value too small",
                fix_fn=lambda s, v: bind(s).focus(lambda s: s.value).set(v),
                fix_args=jnp.array(5.0),
            )
            return state

        fn_fix = propagator_with_assertions(prop_fix)
        result = propagate_and_fix(fn_fix, rng_key, state)
        assert result.value == 5.0

    def test_raises_after_max_tries(self, rng_key):
        """Propagator always fails; fix does not resolve the condition."""
        state = ExampleState(value=1.0)

        def prop(key: Array, state: ExampleState) -> ExampleState:
            runtime_assert(
                jnp.array(state.value >= 10.0),
                message="never resolves",
                fix_fn=lambda s, _: s,
                fix_args=jnp.array(0.0),
            )
            return state

        fn = propagator_with_assertions(prop)
        with pytest.raises(RuntimeError, match="Failed to resolve"):
            propagate_and_fix(fn, rng_key, state, max_tries=3)

    def test_raises_inside_jax_transform(self, simple_state, rng_key):
        def prop(key: Array, state: ExampleState) -> ExampleState:
            return state

        fn = propagator_with_assertions(prop)
        with pytest.raises(ValueError, match="cannot be jax transformed"):
            jax.jit(lambda k, s: propagate_and_fix(fn, k, s))(rng_key, simple_state)


@dataclass
class _BudgetState:
    """State for the fused-loop repair tests: ``x`` advances, ``ref`` resets on
    'rebuild', and the margin ``x - ref`` must stay within ``budget``."""

    x: Array
    ref: Array
    budget: Array
    flag: Array
    rebuilds: Array
    committed: Array


def _flip_flag(state: _BudgetState, args: Array) -> _BudgetState:
    return bind(state).focus(lambda s: s.flag).set(jnp.array(True))


@dataclass
class _MaybeRebuild:
    def __call__(self, key: Array, state: _BudgetState) -> _BudgetState:
        def rebuild(s: _BudgetState) -> _BudgetState:
            runtime_assert(s.rebuilds < 100, "rebuild bound {n}", {"n": s.rebuilds})
            return (
                bind(s)
                .focus(lambda s: (s.ref, s.flag, s.rebuilds))
                .set((s.x, jnp.array(False), s.rebuilds + 1))
            )

        return jax.lax.cond(state.flag, rebuild, lambda s: s, state)


@dataclass
class _StepAndTrigger:
    """Advances ``x`` by 1 per step — except the step taken when ``committed``
    equals ``spike_at``, which advances by ``1 + spike`` (a surprise the
    one-step-lookahead trigger cannot predict)."""

    spike_at: int = field(static=True, default=-1)
    spike: float = field(static=True, default=0.0)

    def __call__(self, key: Array, state: _BudgetState) -> _BudgetState:
        size = 1.0 + self.spike * (state.committed == self.spike_at)
        state = bind(state).focus(lambda s: s.x).set(state.x + size)
        consumed = state.x - state.ref
        runtime_assert(
            consumed <= state.budget,
            "margin exhausted: {c}",
            {"c": consumed},
            fix_fn=_flip_flag,
            fix_args=consumed,
        )
        # Fire the flag one step early, so the next iteration rebuilds in-trace.
        flag = consumed + 1.0 > state.budget
        return (
            bind(state)
            .focus(lambda s: (s.flag, s.committed))
            .set((flag, state.committed + 1))
        )


class TestAssertionRepairInFusedLoop:
    """The composition the Verlet-skin MD path relies on: a ``runtime_assert``
    with a fix, raised inside ``lax.cond`` inside a ``LoopPropagator``, wrapped
    in ``ResetOnErrorPropagator``, repaired by ``propagate_and_fix``.

    A failing iteration is reverted; because the failed condition is a function
    of the reverted state, later iterations re-fail and revert the same way, so
    the dispatch output stalls at the last valid step. The fix then flips the
    rebuild flag and the re-dispatch resumes from there."""

    BLOCK = 8

    def _cycle(self, spike_at: int = -1, spike: float = 0.0):
        step = ResetOnErrorPropagator(
            SequentialPropagator((_MaybeRebuild(), _StepAndTrigger(spike_at, spike)))
        )
        return jax.jit(as_result_function(LoopPropagator(step, self.BLOCK)))

    def _state(self, budget: float) -> _BudgetState:
        return _BudgetState(
            x=jnp.array(0.0),
            ref=jnp.array(0.0),
            budget=jnp.array(budget),
            flag=jnp.array(False),
            rebuilds=jnp.array(0),
            committed=jnp.array(0),
        )

    def test_cond_rebuilds_inside_fused_loop(self, rng_key):
        """The early-firing trigger keeps the assert green across blocks; the
        cond branch runs on device inside the ``while_loop``."""
        cycle = self._cycle()
        state = self._state(budget=3.0)
        for i in range(3):
            state = propagate_and_fix(cycle, jax.random.fold_in(rng_key, i), state)
        assert int(state.committed) == 3 * self.BLOCK
        assert int(state.rebuilds) > 0

    def test_midblock_failure_reverts_fixes_and_resumes(self, rng_key):
        """A mid-block surprise (spike on the 5th step, absorbable only from a
        fresh rebuild) reverts at the offending iteration with the four earlier
        steps kept, and one fix suffices: the re-dispatch resumes from the
        stalled state, rebuilds, and completes. ``max_tries=2`` rules out an
        implementation that discards the pre-failure work and replays from the
        block start (it would need a third dispatch)."""
        cycle = self._cycle(spike_at=4, spike=1.5)
        state = propagate_and_fix(cycle, rng_key, self._state(budget=3.0), max_tries=2)
        # Deterministic trace: steps 1-4 commit (with one in-trace rebuild at
        # step 4), the 2.5-sized 5th step exhausts the fresh margin and stalls
        # the dispatch; the fix + re-dispatch then commits 8 more steps.
        assert int(state.committed) == 4 + self.BLOCK
        assert float(state.x) == pytest.approx(4 + 2.5 + (self.BLOCK - 1))
        assert bool(state.flag) is False

    def test_fix_exception_propagates(self, rng_key):
        """A fix that raises (the escalation path) surfaces its error."""

        def raising_fix(state: _BudgetState, args: Array) -> _BudgetState:
            raise ValueError("cannot absorb")

        @dataclass
        class _FailingStep:
            def __call__(self, key: Array, state: _BudgetState) -> _BudgetState:
                runtime_assert(
                    state.x < 0.0, "always fails", fix_fn=raising_fix, fix_args=state.x
                )
                return state

        step = ResetOnErrorPropagator(_FailingStep())
        cycle = jax.jit(as_result_function(LoopPropagator(step, 3)))
        with pytest.raises(ValueError, match="cannot absorb"):
            propagate_and_fix(cycle, rng_key, self._state(budget=1.0))


@dataclass
class _SimpleState:
    position: jax.Array
    velocity: jax.Array
    mass: jax.Array  # constant — not modified by propagator


def _make_propagator():
    """Propagator that only updates position and velocity, leaving mass unchanged."""

    def propagate(_key, state: _SimpleState) -> _SimpleState:
        return _SimpleState(
            position=state.position + state.velocity,
            velocity=state.velocity * 0.99,
            mass=state.mass,
        )

    return propagate


def _make_state():
    return _SimpleState(
        position=jnp.array([1.0, 2.0, 3.0]),
        velocity=jnp.array([0.1, 0.2, 0.3]),
        mass=jnp.array([10.0, 20.0, 30.0]),
    )


class TestBakeConstantsPropagator:
    def test_identifies_constants(self):
        state = _make_state()
        baked = BakeConstantsPropagator.new(_make_propagator(), state)
        assert len(baked.consts) == 1  # only mass

    def test_output_matches_original(self):
        state = _make_state()
        key = jax.random.key(42)
        expected = _make_propagator()(key, state)
        baked = BakeConstantsPropagator.new(_make_propagator(), state)
        result = baked(key, state)
        npt.assert_allclose(result.position, expected.position)
        npt.assert_allclose(result.velocity, expected.velocity)
        npt.assert_allclose(result.mass, expected.mass)

    def test_consts_are_read_only(self):
        state = _make_state()
        baked = BakeConstantsPropagator.new(_make_propagator(), state)
        for c in baked.consts:
            assert not c.flags.writeable

    def test_baked_values_not_affected_by_external_mutation(self):
        """Baked constants are snapshots; changing the input state has no effect."""
        state = _make_state()
        baked = BakeConstantsPropagator.new(_make_propagator(), state)
        # Mutate state with a different mass
        mutated = _SimpleState(
            position=state.position,
            velocity=state.velocity,
            mass=jnp.array([999.0, 999.0, 999.0]),
        )
        result = baked(jax.random.key(0), mutated)
        # Mass in output should reflect the *input* leaf identity, not the baked value
        npt.assert_allclose(result.mass, mutated.mass)

    def test_all_leaves_modified(self):
        """When all leaves change, no constants are baked."""

        def propagate(_key, state: _SimpleState) -> _SimpleState:
            return _SimpleState(
                position=state.position + 1,
                velocity=state.velocity + 1,
                mass=state.mass + 1,
            )

        state = _make_state()
        baked = BakeConstantsPropagator.new(propagate, state)
        assert len(baked.consts) == 0

    def test_all_leaves_constant(self):
        """When no leaves change, all are baked."""

        def propagate(_key, state: _SimpleState) -> _SimpleState:
            return state

        state = _make_state()
        baked = BakeConstantsPropagator.new(propagate, state)
        assert len(baked.consts) == 3

    def test_repeated_calls(self):
        """Baked propagator produces correct results across multiple calls."""
        state = _make_state()
        baked = BakeConstantsPropagator.new(_make_propagator(), state)
        propagate = _make_propagator()
        key = jax.random.key(0)
        for _ in range(3):
            state = baked(key, state)
        expected = _make_state()
        for _ in range(3):
            expected = propagate(key, expected)
        npt.assert_allclose(state.position, expected.position)
        npt.assert_allclose(state.velocity, expected.velocity)


@pytest.mark.parametrize("backend", ["cpu", "gpu"])
@pytest.mark.parametrize("which", [0, 1, 2])
def test_apply_selected_updates_only_the_chosen_leaves(
    monkeypatch: pytest.MonkeyPatch, backend: str, which: int
) -> None:
    monkeypatch.setattr(jax, "default_backend", lambda: backend)
    state = {"a": jnp.zeros(3), "b": jnp.zeros(2), "c": jnp.ones(())}
    schedulers = (
        lambda s, x: {**s, "a": s["a"] + x},
        lambda s, x: {**s, "b": s["b"] - x},
        lambda s, x: s,
    )
    out = jax.jit(_apply_selected, static_argnums=1)(
        jnp.array(which), schedulers, state, jnp.array(2.0)
    )
    npt.assert_array_equal(out["a"], jnp.full(3, 2.0 if which == 0 else 0.0))
    npt.assert_array_equal(out["b"], jnp.full(2, -2.0 if which == 1 else 0.0))
    npt.assert_array_equal(out["c"], 1.0)
