# Copyright 2024-2026 Cusp AI
# SPDX-License-Identifier: Apache-2.0

"""Generic logging interface for simulation frameworks."""

from __future__ import annotations

import itertools
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol, Self, overload

import jax
import jax.numpy as jnp
import jax.profiler
import numpy as np
import tqdm.auto as tqdm
from jax import Array

from kups.core.lens import View
from kups.core.utils.jax import dataclass, field, no_post_init


@dataclass
class StateBatch[State]:
    """Contiguous states stored as leaf arrays with a leading step axis.

    Stacking leaves keeps indexed table metadata unchanged across steps.

    Attributes:
        arrays: Flattened state leaves, each with a leading step axis.
        structure: Tree structure of a single state.
    """

    arrays: tuple[Array | np.ndarray, ...]
    structure: jax.tree_util.PyTreeDef = field(static=True)

    @staticmethod
    def from_state[T](state: T) -> StateBatch[T]:
        """Flatten one state so ``jax.lax.scan`` stacks its leaves along axis 0.

        Args:
            state: Single state to flatten.

        Returns:
            Single-step container whose leaves can be stacked by ``jax.lax.scan``.
        """
        arrays, structure = jax.tree.flatten(state)
        return StateBatch(tuple(arrays), structure)

    @staticmethod
    def from_states[T](states: Sequence[T]) -> StateBatch[T]:
        """Stack a non-empty sequence of states with matching tree structure.

        Args:
            states: Non-empty sequence of states to stack along axis 0.

        Returns:
            Batch whose leaves have leading axis ``len(states)``.
        """
        if not states:
            raise ValueError("states must be non-empty")
        first_leaves, structure = jax.tree.flatten(states[0])
        all_leaves = [first_leaves]
        for state in states[1:]:
            leaves, leaf_structure = jax.tree.flatten(state)
            if leaf_structure != structure:
                raise ValueError("All states in a batch must have the same structure")
            all_leaves.append(leaves)
        if not first_leaves:
            return StateBatch((), structure)
        if all(
            isinstance(leaf, np.ndarray) for leaves in all_leaves for leaf in leaves
        ):
            stacked: tuple[Array | np.ndarray, ...] = tuple(
                np.stack(column) for column in zip(*all_leaves, strict=True)
            )
        else:
            stacked = tuple(
                jnp.stack(column) for column in zip(*all_leaves, strict=True)
            )
        return StateBatch(stacked, structure)

    @property
    def is_host(self) -> bool:
        """Whether all leaf arrays already reside on the host as NumPy arrays."""
        return all(isinstance(array, np.ndarray) for array in self.arrays)

    def __len__(self) -> int:
        if not self.arrays:
            return 0
        return int(self.arrays[0].shape[0])

    @overload
    def __getitem__(self, index: int) -> State: ...

    @overload
    def __getitem__(self, index: slice) -> StateBatch[State]: ...

    def __getitem__(self, index: int | slice) -> State | StateBatch[State]:
        if isinstance(index, slice):
            if (
                index.start in (None, 0)
                and index.step in (None, 1)
                and (index.stop is None or index.stop >= len(self))
            ):
                return self
            return StateBatch(
                tuple(array[index, ...] for array in self.arrays), self.structure
            )
        with no_post_init():
            # Keep zero-dimensional NumPy leaves as arrays when slicing host samples.
            return self.structure.unflatten(
                [array[index, ...] for array in self.arrays]
            )

    def select(self, offsets: Sequence[int]) -> StateBatch[State]:
        """Return a sub-batch at ``offsets``, slicing without copy when evenly spaced.

        Args:
            offsets: Strictly increasing step offsets within the batch.

        Returns:
            Batch containing only the selected steps.
        """
        count = len(offsets)
        if count == 0:
            return self[0:0]
        if count == len(self) and offsets[0] == 0 and offsets[-1] == count - 1:
            return self
        if count == 1:
            return self[offsets[0] : offsets[0] + 1]
        stride = offsets[1] - offsets[0]
        if stride > 0 and all(b - a == stride for a, b in itertools.pairwise(offsets)):
            return self[offsets[0] : offsets[-1] + 1 : stride]
        idx = np.asarray(offsets)
        return StateBatch(
            tuple(array[idx, ...] for array in self.arrays), self.structure
        )


class Logger[State](Protocol):
    """Unified logging interface for simulation state.

    Implementations control their own filtering (step-based, time-based, etc.).
    State extraction must happen synchronously inside ``log()`` and ``log_batch()``
    because JAX may donate the state buffer immediately after the call returns.
    """

    def __enter__(self) -> Self: ...
    def __exit__(self, *exc: object) -> None: ...
    def log(self, state: State, step: int) -> None: ...
    def log_batch(self, states: StateBatch[State], start_step: int) -> None: ...


class CompositeLogger[State]:
    """Combines multiple loggers into one.

    Args:
        loggers: Loggers to compose.
    """

    def __init__(self, *loggers: Logger[State]) -> None:
        self._loggers = loggers

    def __enter__(self) -> Self:
        for logger in self._loggers:
            logger.__enter__()
        return self

    def __exit__(self, *exc: object) -> None:
        for logger in reversed(self._loggers):
            logger.__exit__(*exc)

    def log(self, state: State, step: int) -> None:
        for logger in self._loggers:
            logger.log(state, step)

    def log_batch(self, states: StateBatch[State], start_step: int) -> None:
        for logger in self._loggers:
            logger.log_batch(states, start_step)


class NullLogger[State]:
    """No-op logger. Useful for warmup or when logging is disabled."""

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        pass

    def log(self, state: State, step: int) -> None:
        pass

    def log_batch(self, states: StateBatch[State], start_step: int) -> None:
        pass


class TqdmLogger[State]:
    """Progress bar logger using tqdm.

    Args:
        num_steps: Total number of steps for the progress bar.
        postfix: Optional view extracting a dict from state to display as tqdm postfix.
    """

    def __init__(
        self,
        num_steps: int,
        postfix: View[State, dict[str, Any]] | None = None,
    ) -> None:
        self._num_steps = num_steps
        self._postfix = postfix
        self._pbar: tqdm.tqdm[int] | None = None

    def __enter__(self) -> Self:
        self._pbar = tqdm.trange(self._num_steps)
        self._pbar.__enter__()
        return self

    def __exit__(self, *exc: object) -> None:
        if self._pbar is not None:
            self._pbar.__exit__(None, None, None)
            self._pbar = None

    def log(self, state: State, step: int) -> None:
        if self._pbar is not None:
            refreshed = self._pbar.update(1)
            if refreshed and self._postfix is not None:
                self._pbar.set_postfix(self._postfix(state))

    def log_batch(self, states: StateBatch[State], start_step: int) -> None:
        del start_step
        count = len(states)
        if self._pbar is not None and count > 0:
            refreshed = self._pbar.update(count)
            if refreshed and self._postfix is not None:
                self._pbar.set_postfix(self._postfix(states[-1]))


class ProfileLogger[State]:
    """Logger that captures a JAX profiler trace over a range of steps.

    Since ``log(state, step)`` and ``log_batch(states, start_step)`` are called
    *after* steps have executed, the trace starts at the first log boundary at
    or after ``start_step`` (or in ``__enter__`` when ``start_step <= 0``) and
    stops once at least ``end_step - start_step`` subsequent steps have run.
    Batched calls never start and stop inside the same call.

    The resulting trace can be viewed in TensorBoard or Perfetto.

    Args:
        log_dir: Directory to write the profiler trace.
        start_step: First step to trace (inclusive).
        end_step: Step to stop tracing (exclusive).
    """

    def __init__(
        self,
        log_dir: str | Path,
        start_step: int,
        end_step: int,
    ) -> None:
        self._log_dir = str(log_dir)
        self._start_step = start_step
        self._end_step = end_step
        self._trace: Any | None = None
        self._traced_steps = 0
        self._done = False

    def __enter__(self) -> Self:
        self._traced_steps = 0
        self._done = False
        if self._start_step <= 0 and self._end_step > self._start_step:
            self._start_trace()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop_trace()

    def log(self, state: State, step: int) -> None:
        self._record_steps(step + 1, 1)

    def log_batch(self, states: StateBatch[State], start_step: int) -> None:
        count = len(states)
        self._record_steps(start_step + count, count)

    def _record_steps(self, next_step: int, count: int) -> None:
        if count <= 0 or self._done:
            return
        if self._trace is not None:
            self._traced_steps += count
            if self._traced_steps >= self._end_step - self._start_step:
                self._stop_trace()
        elif next_step >= self._start_step and self._end_step > self._start_step:
            self._start_trace()

    def _start_trace(self) -> None:
        if self._trace is not None:
            return
        logging.info("Starting JAX profiler trace at %s", self._log_dir)
        self._trace = jax.profiler.trace(self._log_dir)
        self._trace.__enter__()

    def _stop_trace(self) -> None:
        if self._trace is None:
            return
        self._trace.__exit__(None, None, None)
        self._trace = None
        self._done = True
        logging.info("JAX profiler trace saved to %s", self._log_dir)
