# Copyright 2024-2026 Cusp AI
# SPDX-License-Identifier: Apache-2.0

"""Tests for the logging module."""

from __future__ import annotations

import tempfile
from typing import Self
from unittest.mock import MagicMock, patch

import jax.numpy as jnp
import numpy as np
import numpy.testing as npt
import pytest

from kups.core.lens import view
from kups.core.logging import (
    CompositeLogger,
    NullLogger,
    ProfileLogger,
    StateBatch,
    TqdmLogger,
)


class CounterLogger[T]:
    """Simple logger that records calls for testing."""

    def __init__(self) -> None:
        self.entered = False
        self.exited = False
        self.logs: list[tuple[T, int]] = []
        self.batches: list[tuple[StateBatch[T], int]] = []

    def __enter__(self) -> Self:
        self.entered = True
        return self

    def __exit__(self, *exc: object) -> None:
        self.exited = True

    def log(self, state: T, step: int) -> None:
        self.logs.append((state, step))

    def log_batch(self, states: StateBatch[T], start_step: int) -> None:
        self.batches.append((states, start_step))
        for offset in range(len(states)):
            self.logs.append((states[offset], start_step + offset))


class TestNullLogger:
    def test_context_manager(self) -> None:
        logger: NullLogger[str] = NullLogger()
        with logger as l:
            assert l is logger
            l.log("state", 0)


class TestCompositeLogger:
    def test_enters_all_loggers(self) -> None:
        a, b = CounterLogger(), CounterLogger()
        with CompositeLogger(a, b):
            assert a.entered and b.entered

    def test_exits_in_reverse_order(self) -> None:
        order: list[str] = []

        class OrderLogger(CounterLogger):
            def __init__(self, name: str) -> None:
                super().__init__()
                self.name = name

            def __exit__(self, *exc: object) -> None:
                order.append(self.name)
                super().__exit__(*exc)

        a, b, c = OrderLogger("a"), OrderLogger("b"), OrderLogger("c")
        with CompositeLogger(a, b, c):
            pass
        assert order == ["c", "b", "a"]

    def test_fans_out_log_calls(self) -> None:
        a, b = CounterLogger(), CounterLogger()
        composite = CompositeLogger(a, b)
        composite.log("x", 0)
        composite.log("y", 1)
        assert a.logs == [("x", 0), ("y", 1)]
        assert b.logs == [("x", 0), ("y", 1)]

    def test_mixed_null_and_counter(self) -> None:
        null: NullLogger[str] = NullLogger()
        counter = CounterLogger()
        with CompositeLogger(null, counter) as composite:
            composite.log("s", 5)
        assert counter.entered and counter.exited
        assert counter.logs == [("s", 5)]


class TestTqdmLogger:
    def test_progress_bar_updates(self) -> None:
        logger: TqdmLogger[str] = TqdmLogger(num_steps=3)
        with logger:
            assert logger._pbar is not None
            for i in range(3):
                logger.log("state", i)
            assert logger._pbar.n == 3
        assert logger._pbar is None

    def test_postfix_view(self) -> None:
        postfix = view(lambda s: {"val": s})
        logger: TqdmLogger[float] = TqdmLogger(num_steps=2, postfix=postfix)
        with logger:
            assert logger._pbar is not None
            with (
                patch.object(logger._pbar, "update") as mock_update,
                patch.object(logger._pbar, "set_postfix") as mock_postfix,
            ):
                # Postfix is only set when update() reports a display refresh.
                mock_update.return_value = None
                logger.log(3.14, 0)
                mock_postfix.assert_not_called()

                mock_update.return_value = True
                logger.log(2.71, 1)
                mock_postfix.assert_called_once_with({"val": 2.71})

    def test_log_without_enter_is_noop(self) -> None:
        logger: TqdmLogger[str] = TqdmLogger(num_steps=5)
        logger.log("state", 0)


class TestProfileLogger:
    def test_traces_between_start_and_end(self) -> None:
        """Trace starts at start_step-1 and stops at end_step."""
        with tempfile.TemporaryDirectory() as tmp:
            logger: ProfileLogger[str] = ProfileLogger(tmp, start_step=3, end_step=5)
            with patch("kups.core.logging.jax.profiler.trace") as mock_trace:
                ctx = MagicMock()
                mock_trace.return_value = ctx
                with logger:
                    for i in range(8):
                        logger.log("s", i)
                mock_trace.assert_called_once_with(tmp)
                ctx.__enter__.assert_called_once()
                ctx.__exit__.assert_called_once()

    def test_step_zero_starts_in_enter(self) -> None:
        """start_step=0 begins the trace in __enter__."""
        with tempfile.TemporaryDirectory() as tmp:
            logger: ProfileLogger[str] = ProfileLogger(tmp, start_step=0, end_step=2)
            with patch("kups.core.logging.jax.profiler.trace") as mock_trace:
                ctx = MagicMock()
                mock_trace.return_value = ctx
                with logger:
                    # Trace should already be active before any log call.
                    ctx.__enter__.assert_called_once()
                    for i in range(4):
                        logger.log("s", i)
                ctx.__exit__.assert_called_once()

    def test_exit_stops_trace_if_still_running(self) -> None:
        """__exit__ stops trace even if end_step was never reached."""
        with tempfile.TemporaryDirectory() as tmp:
            logger: ProfileLogger[str] = ProfileLogger(tmp, start_step=1, end_step=100)
            with patch("kups.core.logging.jax.profiler.trace") as mock_trace:
                ctx = MagicMock()
                mock_trace.return_value = ctx
                with logger:
                    logger.log("s", 0)  # arms the trace
                    logger.log("s", 1)  # trace is running
                # __exit__ should have stopped the trace.
                ctx.__exit__.assert_called_once()

    def test_noop_when_steps_not_reached(self) -> None:
        """No trace is started if the step range is never reached."""
        with tempfile.TemporaryDirectory() as tmp:
            logger: ProfileLogger[str] = ProfileLogger(tmp, start_step=10, end_step=20)
            with patch("kups.core.logging.jax.profiler.trace") as mock_trace:
                with logger:
                    for i in range(5):
                        logger.log("s", i)
                mock_trace.assert_not_called()

    def test_log_batch_traces_across_block_boundaries(self) -> None:
        batch = StateBatch.from_states([np.array(0.0), np.array(1.0)])
        with tempfile.TemporaryDirectory() as tmp:
            logger: ProfileLogger[np.ndarray] = ProfileLogger(
                tmp, start_step=3, end_step=6
            )
            with patch("kups.core.logging.jax.profiler.trace") as mock_trace:
                ctx = MagicMock()
                mock_trace.return_value = ctx
                with logger:
                    logger.log_batch(batch, 0)
                    ctx.__enter__.assert_not_called()
                    logger.log_batch(batch, 2)
                    ctx.__enter__.assert_called_once()
                    ctx.__exit__.assert_not_called()
                    # Only 2 steps traced so far (< 3 requested); keep tracing.
                    logger.log_batch(batch, 4)
                    ctx.__exit__.assert_not_called()
                    # 4 traced steps (>= 3 requested); stop and stay stopped.
                    logger.log_batch(batch, 6)
                    ctx.__exit__.assert_called_once()
                    logger.log_batch(batch, 8)
                    ctx.__enter__.assert_called_once()

    def test_log_batch_never_starts_and_stops_in_same_call(self) -> None:
        batch = StateBatch.from_states([np.array(float(i)) for i in range(10)])
        with tempfile.TemporaryDirectory() as tmp:
            logger: ProfileLogger[np.ndarray] = ProfileLogger(
                tmp, start_step=2, end_step=5
            )
            with patch("kups.core.logging.jax.profiler.trace") as mock_trace:
                ctx = MagicMock()
                mock_trace.return_value = ctx
                with logger:
                    # Window [2, 5) lies within batch 0: arm for batch 1 instead of
                    # starting and stopping immediately with zero steps traced.
                    logger.log_batch(batch, 0)
                    ctx.__enter__.assert_called_once()
                    ctx.__exit__.assert_not_called()
                    logger.log_batch(batch, 10)
                    ctx.__exit__.assert_called_once()
                    logger.log_batch(batch, 20)
                    ctx.__enter__.assert_called_once()


class TestStateBatchAndBatchedLoggers:
    def test_from_states_indexing_slicing_and_select(self) -> None:
        states = [{"x": np.array([i, i + 1])} for i in range(6)]
        batch = StateBatch.from_states(states)
        assert len(batch) == 6
        assert all(isinstance(a, np.ndarray) for a in batch.arrays)
        npt.assert_array_equal(batch[2]["x"], np.array([2, 3]))
        npt.assert_array_equal(batch[-1]["x"], np.array([5, 6]))

        sliced = batch[1:5:2]
        assert len(sliced) == 2
        npt.assert_array_equal(sliced[0]["x"], np.array([1, 2]))
        npt.assert_array_equal(sliced[1]["x"], np.array([3, 4]))

        # Full range returns the batch itself; strided selection shares memory.
        assert batch.select(list(range(6))) is batch
        strided = batch.select([0, 2, 4])
        assert np.shares_memory(strided.arrays[0], batch.arrays[0])
        npt.assert_array_equal(strided[1]["x"], np.array([2, 3]))

        # Non-uniform offsets gather into a new batch; empty returns length 0.
        gathered = batch.select([0, 1, 4])
        assert len(gathered) == 3
        npt.assert_array_equal(gathered[2]["x"], np.array([4, 5]))
        assert len(batch.select([])) == 0

    def test_from_states_validation(self) -> None:
        with pytest.raises(ValueError, match="non-empty"):
            StateBatch.from_states([])
        with pytest.raises(ValueError, match="same structure"):
            StateBatch.from_states([{"a": jnp.array(1.0)}, {"b": jnp.array(2.0)}])

    def test_composite_null_and_tqdm_log_batch(self) -> None:
        batch = StateBatch.from_states([np.array(1.0), np.array(2.0), np.array(3.0)])
        null: NullLogger[np.ndarray] = NullLogger()
        counter: CounterLogger[np.ndarray] = CounterLogger()
        tqdm_logger: TqdmLogger[np.ndarray] = TqdmLogger(
            num_steps=3, postfix=view(lambda s: {"last": float(s)})
        )
        with CompositeLogger(null, counter, tqdm_logger) as composite:
            assert tqdm_logger._pbar is not None
            with (
                patch.object(
                    tqdm_logger._pbar, "update", return_value=True
                ) as mock_update,
                patch.object(tqdm_logger._pbar, "set_postfix") as mock_postfix,
            ):
                composite.log_batch(batch, 0)
                mock_update.assert_called_once_with(3)
                mock_postfix.assert_called_once_with({"last": 3.0})
        assert len(counter.batches) == 1
        assert [step for _, step in counter.logs] == [0, 1, 2]
        npt.assert_array_equal([float(s) for s, _ in counter.logs], [1.0, 2.0, 3.0])
