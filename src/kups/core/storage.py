# Copyright 2024-2026 Cusp AI
# SPDX-License-Identifier: Apache-2.0

"""HDF5-backed storage for simulation trajectories.

Writing: :class:`HDF5StorageWriter` (a Logger) extracts per-group :class:`View`
data from simulation state and writes it asynchronously on a background thread,
buffering steps into contiguous block writes. Logging frequency is controlled
via :class:`LoggingFrequency` implementations (:class:`Once`, :class:`EveryNStep`);
per-group chunking and compression are controlled via :class:`Compression`.

Reading: :class:`HDF5StorageReader` opens a logged file and exposes each group
through a :class:`GroupReader`, which reconstructs the stored pytree and offers
array-like indexing (``reader[idx]``) as well as :meth:`GroupReader.read_chunked`
for streaming a trajectory in fixed-size chunks along the leading (time) axis.
"""

from __future__ import annotations

import json
import logging
import math
import pickle
import queue
import threading
from collections import defaultdict
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from types import EllipsisType
from typing import Any, Literal, Protocol, Self, cast, overload, override

import h5py
import hdf5plugin  # registers the zstd (and other) HDF5 filters on import
import jax
import jax.numpy as jnp
import numpy as np

from kups.core.lens import View
from kups.core.logging import StateBatch
from kups.core.utils.functools import identity
from kups.core.utils.jax import PyTreeDef, jit, no_post_init

type Index = int | slice | EllipsisType | tuple[Index, ...]


@dataclass(frozen=True)
class _SingleWrite:
    group: int
    index: Index
    data: object


@dataclass(frozen=True)
class _BatchWrite:
    group: int
    start: int
    count: int
    leaves: tuple[jax.Array | np.ndarray, ...]
    on_device: bool = False


type _WriteItem = _SingleWrite | _BatchWrite


@dataclass(frozen=True)
class _QueueEntry:
    items: list[_WriteItem]
    has_device_batch: bool = False


_STOP = object()


class LoggingFrequency(Protocol):
    """Protocol for defining when and how data should be logged during simulation.

    Implementations control logging frequency, determine HDF5 dataset dimensions,
    and map simulation steps to dataset indices.
    """

    def should_log(self, step: int) -> bool:
        """Whether to log at this simulation step.

        Args:
            step: The current simulation step.

        Returns:
            ``True`` if data should be logged at ``step``.
        """
        ...

    def leading_shape(self, total_steps: int) -> tuple[int, ...]:
        """Leading (time) dimensions of this group's datasets.

        Args:
            total_steps: Total number of steps in the run.

        Returns:
            Dimensions prepended to each leaf's shape; empty for once-logged data.
        """
        ...

    def dataset_index(self, step: int) -> Index:
        """Index at which ``step``'s data is stored.

        Args:
            step: The current simulation step.

        Returns:
            The leading-axis index, or ``...`` for once-logged data.
        """
        ...


class Once(LoggingFrequency):
    """Logs data only at step 0, creating scalar datasets without time dimension."""

    @override
    def should_log(self, step: int) -> bool:
        return step == 0

    @override
    def leading_shape(self, total_steps: int) -> tuple[int, ...]:
        return ()

    @override
    def dataset_index(self, step: int) -> EllipsisType:
        return ...


@dataclass
class EveryNStep(LoggingFrequency):
    """Logs data every N steps, creating datasets with a time dimension.

    Attributes:
        n: The interval between logging steps (e.g., n=10 logs at steps 0, 10, 20, ...).
    """

    n: int

    @override
    def should_log(self, step: int) -> bool:
        return step % self.n == 0

    @override
    def leading_shape(self, total_steps: int) -> tuple[int, ...]:
        num_logged = (total_steps + self.n - 1) // self.n
        return (num_logged,)

    @override
    def dataset_index(self, step: int) -> Index:
        return step // self.n


_DEFAULT_CHUNK_BYTES = 1 << 22  # ~4 MiB; chunk- and batch-sizing target
_MAX_AUTO_BATCH = 128  # cap so cheap (small-frame) groups still flush periodically


@dataclass(frozen=True)
class Compression:
    """HDF5 compression and chunking policy for a logging group.

    Datasets are chunked along the leading (time) axis so each chunk is roughly
    ``target_chunk_bytes``: large per-frame arrays get about single-frame chunks
    (keeping random-frame reads cheap) while small or repeated-across-time fields
    get many-frame chunks (capturing cross-step redundancy without per-chunk
    bloat). Scalar datasets are stored uncompressed.

    Attributes:
        codec: HDF5 compression filter: ``"zstd"`` (via hdf5plugin), ``"gzip"``,
            or ``"lzf"``. zstd is several times faster than gzip at a comparable
            (often better) ratio on trajectory data, but its files require the
            hdf5plugin filter to be importable to read.
        level: Compression level, ``1``-``22`` for zstd and ``0``-``9`` for gzip;
            ignored for lzf.
        shuffle: Enable the byte-shuffle filter. Helps float arrays; may slightly
            reduce the ratio on highly repetitive data.
        target_chunk_bytes: Approximate per-chunk size in bytes.
    """

    codec: Literal["zstd", "gzip", "lzf"] = "zstd"
    level: int = 1
    shuffle: bool = True
    target_chunk_bytes: int = _DEFAULT_CHUNK_BYTES

    def dataset_kwargs(
        self, leading_dims: tuple[int, ...], shape: tuple[int, ...], itemsize: int
    ) -> dict[str, Any]:
        """Build ``create_dataset`` keyword arguments for one array leaf.

        Args:
            leading_dims: Leading (time) dimensions prepended to ``shape``.
            shape: Shape of a single logged value.
            itemsize: Bytes per element.

        Returns:
            Keyword arguments for ``create_dataset`` (chunks, compression,
            shuffle); empty for scalar datasets, which are stored uncompressed.
        """
        if not leading_dims + shape:  # scalar: cannot chunk or compress
            return {}
        kwargs: dict[str, Any] = {
            "chunks": self._chunk_shape(leading_dims, shape, itemsize),
            "shuffle": self.shuffle,
        }
        if self.codec == "zstd":
            kwargs.update(hdf5plugin.Zstd(clevel=self.level))
        elif self.codec == "gzip":
            kwargs["compression"] = "gzip"
            kwargs["compression_opts"] = self.level
        else:  # lzf
            kwargs["compression"] = "lzf"
        return kwargs

    def _chunk_shape(
        self, leading_dims: tuple[int, ...], shape: tuple[int, ...], itemsize: int
    ) -> tuple[int, ...]:
        """Chunk shape for one leaf, sized to roughly ``target_chunk_bytes``.

        Args:
            leading_dims: Leading (time) dimensions prepended to ``shape``.
            shape: Shape of a single logged value.
            itemsize: Bytes per element.

        Returns:
            ``(frames, *shape)`` along the time axis, or ``shape`` for once-logged
            data.
        """
        if not leading_dims:  # logged once: one chunk spanning the whole array
            return shape
        frame_bytes = max(itemsize * math.prod(shape), 1)
        frames = max(1, min(leading_dims[0], self.target_chunk_bytes // frame_bytes))
        return (frames, *shape)


@dataclass(frozen=True)
class WriterGroupConfig[State, Storage]:
    """Configuration for a single logging group.

    Attributes:
        view: A lens that extracts Storage data from the full State.
        logging_frequency: Controls when this data should be logged.
        compression: Compression/chunking policy, or ``None`` to store
            uncompressed contiguous datasets.
    """

    view: View[State, Storage]
    logging_frequency: LoggingFrequency
    compression: Compression | None = field(default_factory=Compression, kw_only=True)


@dataclass(frozen=True)
class GroupWriters[State, Storage](WriterGroupConfig[State, Storage]):
    """Internal class combining a WriterGroupConfig with its initialized HDF5 writer.

    Attributes:
        writer: Writer for this group's datasets.
        is_identity: True when the configured view returns the input state unchanged.
        compile_views: True when views are compiled for device inputs.
    """

    writer: Hdf5ObjWriter[Storage]
    is_identity: bool = field(default=False, kw_only=True)
    compile_views: bool = field(default=True, kw_only=True)
    _state_structure: jax.tree_util.PyTreeDef | None = field(
        default=None, kw_only=True, repr=False
    )
    _batch_view: Callable[[tuple[jax.Array, ...]], tuple[jax.Array, ...]] | None = (
        field(default=None, kw_only=True, repr=False)
    )

    @cached_property
    def batch_size(self) -> int:
        """Steps to buffer before a block write, sized so the largest leaf writes
        about one chunk per flush (capped so cheap groups still flush periodically).
        ``1`` for groups logged once (no time axis).
        """
        if not self.logging_frequency.leading_shape(1):  # logged once: no time axis
            return 1
        target = (
            self.compression.target_chunk_bytes
            if self.compression
            else _DEFAULT_CHUNK_BYTES
        )
        datasets = self.writer.datasets
        frame_bytes = max(
            (ds.dtype.itemsize * math.prod(ds.shape[1:]) for ds in datasets), default=1
        )
        num_frames = min((ds.shape[0] for ds in datasets), default=1)
        return max(1, min(num_frames, _MAX_AUTO_BATCH, target // max(frame_bytes, 1)))

    def extract_batch(
        self, states: StateBatch[State], *, all_host: bool | None = None
    ) -> tuple[tuple[jax.Array | np.ndarray, ...], bool]:
        """Extract stacked leaf arrays for every step in ``states``.

        Args:
            states: Batch of contiguous states to extract from.
            all_host: Precomputed host residency of ``states.arrays`` when known.

        Returns:
            ``(leaves, on_device)`` where each leaf has leading axis ``len(states)``
            and ``on_device`` is True when leaves still reside on a JAX device.
        """
        if all_host is None:
            all_host = all(isinstance(array, np.ndarray) for array in states.arrays)
        if self.is_identity:
            return states.arrays, not all_host and bool(states.arrays)
        if (
            self._batch_view is not None
            and states.arrays
            and states.structure == self._state_structure
            and not all_host
        ):
            device_arrays = tuple(jnp.asarray(array) for array in states.arrays)
            return self._batch_view(device_arrays), True
        host_states = (
            jax.device_get(states)
            if not self.compile_views and not all_host
            else states
        )
        rows = [
            jax.tree.leaves(self.view(host_states[k])) for k in range(len(host_states))
        ]
        if not rows or not rows[0]:
            return (), False
        if all(isinstance(leaf, np.ndarray) for row in rows for leaf in row):
            return (
                tuple(np.stack(column) for column in zip(*rows, strict=True)),
                False,
            )
        return (
            tuple(np.asarray(jnp.stack(column)) for column in zip(*rows, strict=True)),
            False,
        )


@dataclass
class HDF5StorageWriter[State, WriterConfig]:
    """Logs simulation state to HDF5 files. Implements the Logger protocol.

    Usage as context manager (preferred):
        ```python
        writer = HDF5StorageWriter(out_path, config, initial_state, total_steps=1000)
        with writer:
            for step in range(1000):
                state = simulate_step(state)
                writer.log(state, step)
        ```

    The writer opens the file and starts a background I/O thread on ``__enter__``,
    and flushes, records ``actual_steps``, and closes the file on ``__exit__``.

    The background thread buffers each group's steps and writes them in contiguous
    blocks to amortise per-write overhead (the dominant cost of single-step writes).
    The block size is chosen per group so the largest leaf writes about one chunk
    per flush, bounding the buffer to roughly one chunk regardless of system size;
    buffers are flushed on ``__exit__``.

    Attributes:
        out_path: Path of the HDF5 file to create; overwritten if it exists.
        config: Pytree whose leaves are ``WriterGroupConfig``, one per group.
        initial_state: Sample state that sets each dataset's shape and dtype.
        total_steps: Number of simulation steps, sizing the time axes.
        compile_views: Compile views that compute observables from device state.
            Disable for samples already on the host to avoid converting them
            back to device arrays at each log.
    """

    out_path: str | Path
    config: WriterConfig
    initial_state: State
    total_steps: int
    compile_views: bool = field(default=True, kw_only=True)

    # Private runtime state (set in __enter__)
    _file: h5py.File | None = field(init=False, default=None, repr=False)
    _group_writers: list[GroupWriters[State, Any]] = field(
        init=False, default_factory=list, repr=False
    )
    _bg_writer: BackgroundWriter[State, WriterConfig] | None = field(
        init=False, default=None, repr=False
    )
    _bg_thread: threading.Thread | None = field(init=False, default=None, repr=False)
    _actual_steps: int = field(init=False, default=0, repr=False)

    def __enter__(self) -> Self:
        """Open the file, create datasets, and start the background writer thread.

        Returns:
            The writer, for use within the ``with`` block.
        """
        conf_structure, prepared, max_chunk_bytes = _prepare_group_specs(
            self.config,
            self.initial_state,
            self.total_steps,
            compile_views=self.compile_views,
        )
        file_kwargs: dict[str, Any] = {"libver": "latest"}
        if max_chunk_bytes > 0:
            file_kwargs["rdcc_nbytes"] = max_chunk_bytes
            file_kwargs["rdcc_w0"] = 1.0
        self._file = h5py.File(self.out_path, "w", **file_kwargs)
        self._group_writers = _init_group_writers(
            self._file,
            self.config,
            conf_structure,
            prepared,
        )
        self._file.swmr_mode = True
        self._bg_writer = BackgroundWriter(self, queue.Queue())
        self._bg_thread = threading.Thread(target=self._bg_writer.start, daemon=True)
        self._bg_thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        """Stop the writer thread, record ``actual_steps``, and close the file.

        Args:
            *exc: Context-manager exception info; unused.
        """
        if self._bg_writer is not None:
            self._bg_writer.stop()
        if self._bg_thread is not None:
            self._bg_thread.join()
            self._bg_thread = None
        self._bg_writer = None
        if self._file is not None:
            self._file.attrs["actual_steps"] = self._actual_steps
            self._file.close()
            self._file = None

    def log(self, state: State, step: int) -> None:
        """Queue state for async background writing.

        Args:
            state: Full simulation state to extract and log.
            step: The current simulation step.
        """
        self._actual_steps = step + 1
        assert self._bg_writer is not None, "Must be used inside a with-block"
        self._bg_writer.write(state, step)

    def log_batch(self, states: StateBatch[State], start_step: int) -> None:
        """Queue a contiguous batch of states for async background writing.

        Args:
            states: Stacked states for steps ``start_step`` through
                ``start_step + len(states) - 1``.
            start_step: Simulation step of the first state in ``states``.
        """
        count = len(states)
        if count == 0:
            return
        self._actual_steps = start_step + count
        assert self._bg_writer is not None, "Must be used inside a with-block"
        self._bg_writer.write_batch(states, start_step)

    def _prepare_write(self, state: State, step: int) -> list[_WriteItem]:
        """Extract loggable data on the main thread (before JAX donation).

        Args:
            state: Full simulation state to extract from.
            step: The current simulation step.

        Returns:
            Queued write items for groups due to log at ``step``.
        """
        to_log: list[_WriteItem] = []
        for i, group in enumerate(self._group_writers):
            if group.logging_frequency.should_log(step):
                index = group.logging_frequency.dataset_index(step)
                to_log.append(_SingleWrite(i, index, group.view(state)))
        return to_log

    def _prepare_write_batch(
        self, states: StateBatch[State], start_step: int
    ) -> list[_WriteItem]:
        """Extract loggable data for a batch of steps on the main thread.

        Args:
            states: Stacked states starting at ``start_step``.
            start_step: Simulation step of the first state in ``states``.

        Returns:
            Queued write items for groups due to log in this step range.
        """
        count = len(states)
        to_log: list[_WriteItem] = []
        all_host = all(isinstance(array, np.ndarray) for array in states.arrays)
        for i, group in enumerate(self._group_writers):
            freq = group.logging_frequency
            if isinstance(freq, Once):
                if start_step == 0:
                    first_state = (
                        jax.device_get(states[0])
                        if not group.compile_views and not all_host
                        else states[0]
                    )
                    to_log.append(_SingleWrite(i, ..., group.view(first_state)))
                continue
            if isinstance(freq, EveryNStep):
                step = freq.n
                first_offset = (-start_step) % step
                if first_offset >= count:
                    continue
                selected = states if step == 1 else states[first_offset::step]
                selected_count = count if step == 1 else len(selected)
                first_index = (start_step + first_offset) // step
                leaves, on_device = group.extract_batch(selected, all_host=all_host)
                to_log.append(
                    _BatchWrite(i, first_index, selected_count, leaves, on_device)
                )
                continue
            offsets = [
                offset
                for offset in range(count)
                if freq.should_log(start_step + offset)
            ]
            if not offsets:
                continue
            indices = [freq.dataset_index(start_step + offset) for offset in offsets]
            first = indices[0]
            if isinstance(first, int) and all(
                index == first + k for k, index in enumerate(indices)
            ):
                selected = states.select(offsets)
                leaves, on_device = group.extract_batch(selected, all_host=all_host)
                to_log.append(_BatchWrite(i, first, len(indices), leaves, on_device))
            else:
                for offset, index in zip(offsets, indices, strict=True):
                    sample = (
                        jax.device_get(states[offset])
                        if not group.compile_views and not all_host
                        else states[offset]
                    )
                    to_log.append(_SingleWrite(i, index, group.view(sample)))
        return to_log

    def _write(self, to_write: list[_WriteItem]) -> None:
        """Write extracted items synchronously to their datasets.

        Args:
            to_write: Extracted single or batched write items.
        """
        for item in to_write:
            if isinstance(item, _BatchWrite):
                self._group_writers[item.group].writer.write_leaves(
                    item.leaves, item.start
                )
            else:
                self._group_writers[item.group].writer.write(item.data, item.index)


def _make_batch_view[S](
    raw_view: View[S, object], structure: jax.tree_util.PyTreeDef
) -> Callable[[tuple[jax.Array, ...]], tuple[jax.Array, ...]]:
    def apply_one(leaves: tuple[jax.Array, ...]) -> tuple[jax.Array, ...]:
        return tuple(jax.tree.leaves(raw_view(structure.unflatten(leaves))))

    return jit(jax.vmap(apply_one))


@dataclass(frozen=True)
class _PreparedGroup[S]:
    group_name: str
    group_config: WriterGroupConfig[S, Any]
    view: View[S, Any]
    initial_sample: object
    leading_dims: tuple[int, ...]
    is_identity: bool
    compile_views: bool
    state_structure: jax.tree_util.PyTreeDef
    batch_view: Callable[[tuple[jax.Array, ...]], tuple[jax.Array, ...]] | None


def _prepare_group_specs[S, WC](
    config: WC,
    state: S,
    total_steps: int,
    *,
    compile_views: bool = True,
) -> tuple[jax.tree_util.PyTreeDef, list[_PreparedGroup[S]], int]:
    """Evaluate initial group samples once and compute the largest HDF5 chunk in bytes."""

    def is_group_config(x: object) -> bool:
        return isinstance(x, WriterGroupConfig)

    confs_and_paths, conf_structure = jax.tree.flatten_with_path(
        config, is_leaf=is_group_config
    )
    confs_and_paths: list[tuple[tuple[int, ...], WriterGroupConfig[S, Any]]]
    assert all(isinstance(c[1], WriterGroupConfig) for c in confs_and_paths), (
        "All leaves of WriterConfig must be WriterGroupConfig"
    )
    state_structure = jax.tree_util.tree_structure(state)
    prepared: list[_PreparedGroup[S]] = []
    max_chunk_bytes = 0
    for path, group_config in confs_and_paths:
        group_name = "group" + "".join(map(str, path))
        is_id = group_config.view is identity
        view = (
            identity
            if is_id
            else (jit(group_config.view) if compile_views else group_config.view)
        )
        batch_view = (
            _make_batch_view(group_config.view, state_structure)
            if compile_views and not is_id
            else None
        )
        leading_dims = group_config.logging_frequency.leading_shape(total_steps)
        initial_sample = view(state)
        if group_config.compression is not None:
            for tensor in jax.tree.leaves(initial_sample):
                if isinstance(tensor, (jax.Array, np.ndarray)) and (
                    leading_dims + tensor.shape
                ):
                    itemsize = np.dtype(tensor.dtype).itemsize
                    chunk_shape = group_config.compression._chunk_shape(
                        leading_dims, tensor.shape, itemsize
                    )
                    max_chunk_bytes = max(
                        max_chunk_bytes, math.prod(chunk_shape) * itemsize
                    )
        prepared.append(
            _PreparedGroup(
                group_name=group_name,
                group_config=group_config,
                view=view,
                initial_sample=initial_sample,
                leading_dims=leading_dims,
                is_identity=is_id,
                compile_views=compile_views,
                state_structure=state_structure,
                batch_view=batch_view,
            )
        )
    return conf_structure, prepared, max_chunk_bytes


def _init_group_writers[S, WC](
    hdf5_file: h5py.File,
    config: WC,
    conf_structure: jax.tree_util.PyTreeDef,
    prepared: list[_PreparedGroup[S]],
) -> list[GroupWriters[S, Any]]:
    """Create one HDF5 group and its datasets per prepared group spec."""
    hdf5_file.create_dataset(
        "config_pytree", data=np.void(pickle.dumps(conf_structure))
    )
    hdf5_file.attrs["config_class_name"] = type(config).__qualname__
    group_names: list[str] = []
    group_writers: list[GroupWriters[S, Any]] = []
    for spec in prepared:
        group = hdf5_file.create_group(spec.group_name)
        writer = Hdf5ObjWriter.init(
            group,
            spec.initial_sample,
            spec.leading_dims,
            spec.group_config.compression,
        )
        group_writers.append(
            GroupWriters(
                spec.view,
                spec.group_config.logging_frequency,
                writer,
                compression=spec.group_config.compression,
                is_identity=spec.is_identity,
                compile_views=spec.compile_views,
                _state_structure=spec.state_structure,
                _batch_view=spec.batch_view,
            )
        )
        group_names.append(spec.group_name)
    hdf5_file.attrs["group_names"] = json.dumps(group_names)
    return group_writers


@dataclass
class Hdf5ObjWriter[Storage]:
    """Low-level writer for a single HDF5 group that stores a pytree of JAX arrays.

    Attributes:
        datasets: One dataset per array leaf, in pytree-leaf order.
    """

    datasets: list[h5py.Dataset]

    @staticmethod
    def init[S](
        hdf5_group: h5py.Group,
        state: S,
        leading_dims: tuple[int, ...],
        compression: Compression | None = None,
    ) -> Hdf5ObjWriter[S]:
        """Create one dataset per array leaf of ``state`` and persist its pytree structure.

        Args:
            hdf5_group: Group to populate with datasets and metadata.
            state: Sample value whose leaves define dataset shapes and dtypes.
            leading_dims: Leading (time) dimensions prepended to each leaf shape.
            compression: Compression/chunking policy, or ``None`` for contiguous datasets.

        Returns:
            A writer bound to the created datasets.
        """
        datasets: list[h5py.Dataset] = []
        paths: list[str] = []
        for path, tensor in jax.tree.leaves_with_path(state):
            if not isinstance(tensor, (jax.Array, np.ndarray)):
                raise ValueError(
                    f"Storage leaves must be NumPy or JAX arrays, got {type(tensor)} at path {path}"
                )
            name = "array" + "".join(map(str, path))
            dataset_shape = leading_dims + tensor.shape
            ds_kwargs: dict[str, Any] = {}
            if compression is not None:
                ds_kwargs = compression.dataset_kwargs(
                    leading_dims, tensor.shape, np.dtype(tensor.dtype).itemsize
                )
            datasets.append(
                hdf5_group.create_dataset(
                    name, shape=dataset_shape, dtype=tensor.dtype, **ds_kwargs
                )
            )
            paths.append(name)
        hdf5_group.attrs["data_class_name"] = type(state).__qualname__
        tree_def = pickle.dumps(jax.tree_util.tree_structure(state))
        hdf5_group.create_dataset("tree_def", data=np.void(tree_def))
        hdf5_group.attrs["paths"] = json.dumps(paths)
        return Hdf5ObjWriter(datasets)

    def write(self, state: Storage, index: Index) -> None:
        """Write a single value's leaves to ``index`` of their datasets.

        Args:
            state: Value whose leaves are written.
            index: Dataset index to write each leaf to.
        """
        for dataset, value in zip(self.datasets, jax.tree.leaves(state), strict=True):
            dataset[index] = np.asarray(value)

    def write_leaves(
        self, leaves: Sequence[jax.Array | np.ndarray], start: int
    ) -> None:
        """Write pre-stacked leaf arrays to ``[start : start + count]``.

        Splits writes at each chunked dataset's leading chunk boundary so
        completed chunks flush once for SWMR readers without partial-chunk
        re-compression.

        Args:
            leaves: Stacked leaf arrays with a leading step axis, in dataset order.
            start: Leading-axis index of the first step.
        """
        if not self.datasets:
            return
        stop = start + int(leaves[0].shape[0])
        for dataset, leaf in zip(self.datasets, leaves, strict=True):
            array = np.asarray(leaf)
            chunks = dataset.chunks
            if chunks is not None and chunks[0] > 0:
                chunk_len = chunks[0]
                pos = start
                while pos < stop:
                    boundary = ((pos // chunk_len) + 1) * chunk_len
                    end = min(stop, boundary)
                    _write_slice(dataset, array[pos - start : end - start], pos, end)
                    if end == boundary:
                        dataset.flush()
                    pos = end
            else:
                _write_slice(dataset, array, start, stop)
                dataset.flush()

    def write_block(self, states: list[Storage], start: int) -> None:
        """Write a contiguous block of states to ``[start : start + len(states)]``.

        Stacks each leaf across ``states`` and writes one slice per dataset,
        amortising the per-call overhead of single-step writes.

        Args:
            states: Per-step values to stack and write, in order.
            start: Leading-axis index of the first state.
        """
        if all(isinstance(x, np.ndarray) for x in jax.tree.leaves(states[0])):
            # Samples already collected on the host must not make a GPU round trip.
            leaves = [jax.tree.leaves(state) for state in states]
            stacked: Sequence[jax.Array | np.ndarray] = [
                np.stack(column) for column in zip(*leaves, strict=True)
            ]
        else:
            stacked = _stack_leaves(states)
        self.write_leaves(stacked, start)


def _write_slice(
    dataset: h5py.Dataset, array: np.ndarray, start: int, stop: int
) -> None:
    if array.flags.c_contiguous and array.dtype == dataset.dtype:
        dataset.write_direct(array, dest_sel=np.s_[start:stop])
    else:
        dataset[start:stop] = array


@jit
def _stack_leaves(states: list[Any]) -> list[jax.Array]:
    leaves = [jax.tree.leaves(s) for s in states]
    return [jnp.stack([step[j] for step in leaves]) for j in range(len(leaves[0]))]


@dataclass
class HDF5StorageReader[Config]:
    """Reader for HDF5 files created by HDF5StorageWriter.

    Attributes:
        path: Path of the HDF5 file to read.

    Usage:
        ```python
        with HDF5StorageReader[MyConfig]("output.h5") as reader:
            data = reader.focus_group("group_name")[:]
        ```
    """

    path: str | Path

    # Private runtime state
    _file: h5py.File | None = field(init=False, default=None, repr=False)

    def __enter__(self) -> Self:
        """Open the HDF5 file for reading.

        Returns:
            The reader, for use within the ``with`` block.
        """
        self._file = h5py.File(self.path, "r")
        return self

    def __exit__(self, *exc: object) -> None:
        """Close the file.

        Args:
            *exc: Context-manager exception info; unused.
        """
        if self._file is not None:
            self._file.close()
            self._file = None

    @property
    def file(self) -> h5py.File:
        """The open HDF5 file; requires use as a context manager."""
        assert self._file is not None, "File not open; use as context manager"
        return self._file

    def focus_group[Storage](
        self, view_or_name: View[Config, WriterGroupConfig[Any, Storage]] | str
    ) -> GroupReader[Storage]:
        """Return a reader for a specific logging group.

        Args:
            view_or_name: Either a string group name or a ``View`` lens that
                selects the group from the config pytree.

        Returns:
            A reader for the focused group.
        """
        if isinstance(view_or_name, str):
            return GroupReader[Storage](self.file[view_or_name])
        view = view_or_name
        group_names = self.list_groups()
        try:
            if "config_pytree" in self.file:
                raw = bytes(self.file["config_pytree"][()])
            else:
                raw = bytes(self.file.attrs["config_pytree"])
            conf_treedef = pickle.loads(raw)
        except Exception as e:
            raise ValueError("Failed to read config pytree") from e
        try:
            group_name = cast(str, view(jax.tree.unflatten(conf_treedef, group_names)))
        except Exception as e:
            raise ValueError("Failed to focus config") from e
        group = self.file[group_name]
        assert isinstance(group, h5py.Group), "Focused path is not a group"
        return GroupReader[Storage](group)

    def list_groups(self) -> list[str]:
        """List the names of all logging groups in the file.

        Returns:
            Group names, in config-pytree leaf order.
        """
        try:
            return json.loads(self.file.attrs["group_names"])
        except Exception as e:
            raise ValueError("Failed to read group names") from e


@dataclass
class GroupReader[Storage]:
    """Reader for a single HDF5 logging group, providing array-like access.

    Attributes:
        group: Open HDF5 group holding the datasets.
    """

    group: h5py.Group

    @cached_property
    def paths(self) -> list[str]:
        """Dataset names for this group's array leaves, in pytree-leaf order."""
        return json.loads(self.group.attrs["paths"])

    @cached_property
    def tree_def(self) -> PyTreeDef[Storage]:
        """Pytree structure of the stored value, for reassembling reads into Storage."""
        if "tree_def" in self.group:
            raw = bytes(self.group["tree_def"][()])
        else:
            raw = bytes(self.group.attrs["tree_def"])
        return pickle.loads(raw)

    @cached_property
    def _names_tree(self) -> Storage:
        """Group pytree with each array leaf replaced by its dataset name.

        A :class:`~kups.core.lens.View` applied to this tree navigates purely
        structurally — container keys are static metadata carried by the tree
        structure — and yields the dataset name(s) for the focused field, so a
        field read touches only those datasets.
        """
        with no_post_init():
            # pyrefly: ignore[bad-argument-type]  # string leaves stand in for arrays
            return self.tree_def.unflatten(self.paths)

    def _read_leaves(
        self, leaves: list[str], treedef: PyTreeDef[Any], index: Index
    ) -> Any:  # noqa: ANN401
        def read_dataset(
            name: str,
        ) -> np.ndarray[tuple[int, ...], np.dtype[np.generic]]:
            return self.group["".join(map(str, name))][index]

        with no_post_init():
            return treedef.unflatten(jax.tree.map(read_dataset, leaves))

    @overload
    def read(self, index: Index = ..., *, select: None = ...) -> Storage: ...
    @overload
    def read[Field](
        self, index: Index = ..., *, select: View[Storage, Field]
    ) -> Field: ...
    def read[Field](
        self, index: Index = slice(None), *, select: View[Storage, Field] | None = None
    ) -> Storage | Field:
        """Read ``index`` from each leaf dataset and reassemble the stored pytree.

        Args:
            index: Index applied to each leaf dataset (int, slice, ellipsis, or
                tuple thereof). Defaults to the whole leading axis.
            select: Optional lens focusing a field (or sub-pytree) of the stored
                value. When given, only the datasets backing that field are read
                and the focused value is returned; when ``None`` the whole group
                is read.

        Returns:
            The stored value (``select=None``) or the focused field, with each
            leaf sliced by ``index``.
        """
        if index is None:
            index = slice(None)
        if select is None:
            return self._read_leaves(self.paths, self.tree_def, index)
        leaves, treedef = jax.tree.flatten(select(self._names_tree))
        return self._read_leaves(leaves, treedef, index)

    @overload
    def read_chunked(
        self, chunk_size: int, *, select: None = ...
    ) -> Iterator[Storage]: ...
    @overload
    def read_chunked[Field](
        self, chunk_size: int, *, select: View[Storage, Field]
    ) -> Iterator[Field]: ...
    def read_chunked[Field](
        self, chunk_size: int, *, select: View[Storage, Field] | None = None
    ) -> Iterator[Storage] | Iterator[Field]:
        """Yield successive chunks along the leading (time) axis.

        Args:
            chunk_size: Number of leading-axis frames per chunk; must be positive.
            select: Optional lens focusing a field of the stored value; when
                given each chunk reads only that field's datasets (see
                :meth:`read`).

        Yields:
            Each chunk as a read of at most ``chunk_size`` frames (the whole
            value or the focused field); the final chunk may be shorter.
        """
        assert chunk_size > 0, "chunk_size must be positive"
        length = self.group["".join(map(str, self.paths[0]))].shape[0]
        for start in range(0, length, chunk_size):
            yield self.read(slice(start, start + chunk_size), select=select)

    def __getitem__(self, index: Index) -> Storage:
        """Array-like access; equivalent to :meth:`read`.

        Args:
            index: Index applied to each leaf dataset.

        Returns:
            The stored value with each leaf sliced by ``index``.
        """
        return self.read(index)


@dataclass
class BackgroundWriter[State, WriterConfig]:
    """Background thread worker that asynchronously writes pre-extracted data to HDF5.

    When a group's batch size is >1 its per-step data is buffered and written in
    contiguous blocks, amortising per-write overhead. Buffers are flushed when full
    and once more when the thread stops.

    Attributes:
        storage_writer: Writer that owns the file and the group writers.
        data_queue: Pending write entries and the shutdown sentinel.
    """

    storage_writer: HDF5StorageWriter[State, WriterConfig]
    data_queue: queue.Queue[_QueueEntry | object]
    _device_slots: threading.Semaphore = field(
        default_factory=lambda: threading.Semaphore(2), repr=False
    )
    _buffers: defaultdict[int, list[tuple[Index, object]]] = field(
        default_factory=lambda: defaultdict(list), repr=False
    )
    _batch_buffers: defaultdict[int, list[_BatchWrite]] = field(
        default_factory=lambda: defaultdict(list), repr=False
    )

    def start(self) -> None:
        """Main loop for the background writer thread."""
        logging.info("Writer thread started")
        while True:
            entry = self.data_queue.get()
            if entry is _STOP:
                try:
                    self._flush_all()
                finally:
                    self.data_queue.task_done()
                break
            assert isinstance(entry, _QueueEntry)
            try:
                items = entry.items
                if entry.has_device_batch:
                    try:
                        items = [
                            _BatchWrite(
                                item.group,
                                item.start,
                                item.count,
                                jax.device_get(item.leaves),
                                False,
                            )
                            if isinstance(item, _BatchWrite) and item.on_device
                            else item
                            for item in items
                        ]
                    finally:
                        self._device_slots.release()
                self._buffer(items)
            except Exception as e:
                logging.error(f"Error processing data: {e}")
            finally:
                self.data_queue.task_done()
        logging.info("Writer thread stopped")

    def write(self, state: State, step: int) -> None:
        """Queue state data for asynchronous writing to HDF5.

        Args:
            state: Full simulation state to extract and queue.
            step: The current simulation step.
        """
        self.data_queue.put(
            _QueueEntry(self.storage_writer._prepare_write(state, step))
        )

    def write_batch(self, states: StateBatch[State], start_step: int) -> None:
        """Queue a contiguous batch of states for asynchronous writing to HDF5.

        Args:
            states: Stacked states starting at ``start_step``.
            start_step: Simulation step of the first state in ``states``.
        """
        items = self.storage_writer._prepare_write_batch(states, start_step)
        if not items:
            return
        has_device = any(
            isinstance(item, _BatchWrite) and item.on_device for item in items
        )
        if has_device:
            self._device_slots.acquire()
        self.data_queue.put(_QueueEntry(items, has_device))

    def _buffer(self, to_log: list[_WriteItem]) -> None:
        """Append each group's data to its buffer, flushing when the batch is full.

        Args:
            to_log: Extracted single or batched write items to buffer.
        """
        group_writers = self.storage_writer._group_writers
        for item in to_log:
            i = item.group
            if isinstance(item, _BatchWrite):
                if self._buffers.get(i):
                    self._flush_group(i)
                batch_buf = self._batch_buffers[i]
                if batch_buf:
                    prev = batch_buf[-1]
                    if prev.start + prev.count != item.start:
                        self._flush_batch_group(i)
                if not batch_buf and 2 * item.count >= group_writers[i].batch_size:
                    group_writers[i].writer.write_leaves(item.leaves, item.start)
                else:
                    batch_buf.append(item)
                    if (
                        sum(chunk.count for chunk in batch_buf)
                        >= group_writers[i].batch_size
                    ):
                        self._flush_batch_group(i)
            else:
                if self._batch_buffers.get(i):
                    self._flush_batch_group(i)
                buffer = self._buffers[i]
                buffer.append((item.index, item.data))
                if len(buffer) >= group_writers[i].batch_size:
                    self._flush_group(i)

    def _flush_group(self, i: int) -> None:
        """Write group ``i``'s buffer as one block if contiguous, else step by step.

        Args:
            i: Index of the group whose buffer to flush.
        """
        buffer = self._buffers.get(i)
        if not buffer:
            return
        writer = self.storage_writer._group_writers[i].writer
        indices = [index for index, _ in buffer]
        first = indices[0]
        if (
            len(buffer) > 1
            and isinstance(first, int)
            and all(x == first + k for k, x in enumerate(indices))
        ):
            writer.write_block([data for _, data in buffer], first)
        else:
            for index, data in buffer:
                writer.write(data, index)
        buffer.clear()

    def _flush_batch_group(self, i: int) -> None:
        """Write group ``i``'s buffered contiguous batches in one slice write.

        Args:
            i: Index of the group whose batch buffer to flush.
        """
        batch_buf = self._batch_buffers.get(i)
        if not batch_buf:
            return
        writer = self.storage_writer._group_writers[i].writer
        first = batch_buf[0].start
        if len(batch_buf) == 1:
            writer.write_leaves(batch_buf[0].leaves, first)
        else:
            columns = zip(*(chunk.leaves for chunk in batch_buf), strict=True)
            leaves = tuple(
                np.concatenate([np.asarray(part) for part in column], axis=0)
                for column in columns
            )
            writer.write_leaves(leaves, first)
        batch_buf.clear()

    def _flush_all(self) -> None:
        """Flush every group's pending buffer."""
        for i in list(self._buffers):
            self._flush_group(i)
        for i in list(self._batch_buffers):
            self._flush_batch_group(i)

    def stop(self) -> None:
        """Queue the shutdown sentinel and wait until all writes and flushes finish."""
        self.data_queue.put(_STOP)
        self.data_queue.join()
