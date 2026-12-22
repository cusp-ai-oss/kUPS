# Copyright 2024-2026 Cusp AI
# SPDX-License-Identifier: Apache-2.0

"""Tests for HDF5 storage functionality."""

import tempfile

import h5py
import hdf5plugin
import jax
import jax.numpy as jnp
import numpy as np
import numpy.testing as npt
import pytest
from numpy.typing import NDArray

from kups.core.data import Table
from kups.core.lens import view
from kups.core.logging import StateBatch
from kups.core.storage import (
    Compression,
    EveryNStep,
    GroupReader,
    HDF5StorageReader,
    HDF5StorageWriter,
    Once,
    WriterGroupConfig,
)
from kups.core.typing import SystemId
from kups.core.utils.functools import identity
from kups.core.utils.jax import dataclass


@dataclass
class SimpleState:
    position: jax.Array
    velocity: jax.Array
    energy: float


@dataclass
class NestedState:
    system: "SystemData"
    metadata: "MetaData"


@dataclass
class SystemData:
    positions: jax.Array
    forces: jax.Array
    temperature: float


@dataclass
class MetaData:
    step: int
    time: float


@pytest.fixture
def simple_state():
    return SimpleState(
        position=jnp.array([1.0, 2.0, 3.0]),
        velocity=jnp.array([0.1, 0.2, 0.3]),
        energy=10.5,
    )


@pytest.fixture
def nested_state():
    return NestedState(
        system=SystemData(
            positions=jnp.array([[1.0, 2.0], [3.0, 4.0]]),
            forces=jnp.array([[0.1, 0.2], [0.3, 0.4]]),
            temperature=298.15,
        ),
        metadata=MetaData(step=100, time=0.1),
    )


@pytest.fixture
def temp_file():
    with tempfile.NamedTemporaryFile(suffix=".h5", delete=False) as temp:
        temp_path = temp.name
    try:
        yield temp_path
    finally:
        import os

        if os.path.exists(temp_path):
            os.unlink(temp_path)


class TestLoggingFrequencies:
    def test_once(self):
        """Once: should_log, leading_shape, dataset_index."""
        freq = Once()
        assert freq.should_log(0)
        assert not freq.should_log(1)
        assert not freq.should_log(10)
        assert freq.leading_shape(100) == ()
        assert freq.dataset_index(0) is ...

    def test_every_n_step(self):
        """EveryNStep: should_log, leading_shape, dataset_index."""
        freq = EveryNStep(n=5)
        assert freq.should_log(0)
        assert not freq.should_log(1)
        assert freq.should_log(5)
        assert freq.should_log(10)
        assert not freq.should_log(7)

        freq10 = EveryNStep(n=10)
        assert freq10.leading_shape(100) == (10,)
        assert freq10.leading_shape(95) == (10,)
        assert freq10.leading_shape(101) == (11,)

        assert freq.dataset_index(0) == 0
        assert freq.dataset_index(5) == 1
        assert freq.dataset_index(10) == 2


class TestHDF5StorageWriter:
    def test_precomputed_host_samples_avoid_device_round_trip(
        self, temp_file: str, monkeypatch: pytest.MonkeyPatch
    ):
        def host_view(sample: NDArray[np.float64]) -> NDArray[np.float64]:
            assert isinstance(sample, np.ndarray), "view must not be traced"
            return sample

        def unexpected_stack(states: list[NDArray[np.float64]]) -> None:
            pytest.fail("Host samples must not use the JAX stacking function")

        monkeypatch.setattr("kups.core.storage._stack_leaves", unexpected_stack)
        initial = np.arange(3, dtype=np.float64)
        config = WriterGroupConfig(host_view, EveryNStep(1))
        with HDF5StorageWriter(
            temp_file, config, initial, total_steps=5, compile_views=False
        ) as writer:
            for i in range(5):
                writer.log(initial + i, i)
        with HDF5StorageReader(temp_file) as reader:
            npt.assert_array_equal(
                reader.focus_group("group")[:],
                initial + np.arange(5)[:, None],
            )

    def test_write_every_and_every_n_and_once(self, simple_state, temp_file):
        """Test writing every step, every N steps, and once in a single workflow."""
        config = {
            "every": WriterGroupConfig(
                view=view(lambda s: {"pos": s.position, "vel": s.velocity}),
                logging_frequency=EveryNStep(1),
            ),
            "sparse": WriterGroupConfig(
                view=view(lambda s: {"pos": s.position}),
                logging_frequency=EveryNStep(3),
            ),
            "initial": WriterGroupConfig(
                view=view(lambda s: {"pos": s.position}),
                logging_frequency=Once(),
            ),
        }
        writer = HDF5StorageWriter(temp_file, config, simple_state, total_steps=10)
        with writer:
            for i in range(10):
                state = SimpleState(
                    position=simple_state.position + i,
                    velocity=simple_state.velocity * (i + 1),
                    energy=simple_state.energy,
                )
                writer.log(state, i)

        with HDF5StorageReader(temp_file) as reader:
            # Every step
            every = reader.focus_group("group['every']")[:]
            assert every["pos"].shape == (10, 3)
            assert every["vel"].shape == (10, 3)
            npt.assert_array_equal(every["pos"][0], simple_state.position)
            npt.assert_array_equal(every["pos"][9], simple_state.position + 9)

            # Every 3 steps
            sparse = reader.focus_group("group['sparse']")[:]
            assert sparse["pos"].shape == (4, 3)
            npt.assert_array_equal(sparse["pos"][0], simple_state.position + 0)
            npt.assert_array_equal(sparse["pos"][1], simple_state.position + 3)

            # Once
            initial = reader.focus_group("group['initial']")[...]
            assert initial["pos"].shape == (3,)
            npt.assert_array_equal(initial["pos"], simple_state.position)

    def test_actual_steps_attr(self, simple_state, temp_file):
        writer = HDF5StorageWriter(
            temp_file,
            WriterGroupConfig(
                view=view(lambda s: {"pos": s.position}),
                logging_frequency=EveryNStep(1),
            ),
            simple_state,
            total_steps=10,
        )
        with writer:
            for i in range(5):
                writer.log(simple_state, i)

        with h5py.File(temp_file, "r") as f:
            assert f.attrs["actual_steps"] == 5


class TestHDF5StorageReader:
    def test_focus_group_and_list_groups(self, simple_state, temp_file):
        """Test focus_group returns GroupReader and list_groups works."""
        config = {
            "a": WriterGroupConfig(
                view=view(lambda s: {"pos": s.position}),
                logging_frequency=EveryNStep(1),
            ),
            "b": WriterGroupConfig(
                view=view(lambda s: {"vel": s.velocity}),
                logging_frequency=Once(),
            ),
        }
        writer = HDF5StorageWriter(temp_file, config, simple_state, total_steps=3)
        with writer:
            for i in range(3):
                writer.log(simple_state, i)

        with HDF5StorageReader(temp_file) as reader:
            group_reader = reader.focus_group("group['a']")
            assert isinstance(group_reader, GroupReader)

            groups = reader.list_groups()
            assert len(groups) == 2
            assert "group['a']" in groups
            assert "group['b']" in groups


class TestGroupReader:
    def test_indexing(self, simple_state, temp_file):
        """Test single index, negative index, and slice indexing."""
        writer = HDF5StorageWriter(
            temp_file,
            WriterGroupConfig(
                view=view(lambda s: {"pos": s.position}),
                logging_frequency=EveryNStep(1),
            ),
            simple_state,
            total_steps=10,
        )
        with writer:
            for i in range(10):
                state = SimpleState(
                    position=simple_state.position + i,
                    velocity=simple_state.velocity,
                    energy=simple_state.energy,
                )
                writer.log(state, i)

        with HDF5StorageReader(temp_file) as reader:
            group_reader = reader.focus_group("group")
            npt.assert_array_equal(group_reader[2]["pos"], simple_state.position + 2)
            npt.assert_array_equal(group_reader[-1]["pos"], simple_state.position + 9)
            assert group_reader[::2]["pos"].shape == (5, 3)

    def test_read_chunked(self, simple_state: SimpleState, temp_file: str):
        """read_chunked tiles the trajectory into fixed-size chunks with a partial tail."""
        writer = HDF5StorageWriter(
            temp_file,
            WriterGroupConfig(
                view=view(lambda s: {"pos": s.position}),
                logging_frequency=EveryNStep(1),
            ),
            simple_state,
            total_steps=10,
        )
        with writer:
            for i in range(10):
                state = SimpleState(
                    position=simple_state.position + i,
                    velocity=simple_state.velocity,
                    energy=simple_state.energy,
                )
                writer.log(state, i)

        with HDF5StorageReader(temp_file) as reader:
            group_reader = reader.focus_group("group")
            chunks = list(group_reader.read_chunked(4))
            assert [c["pos"].shape[0] for c in chunks] == [4, 4, 2]
            joined = jnp.concatenate([c["pos"] for c in chunks])
            npt.assert_array_equal(joined, group_reader[:]["pos"])
            with pytest.raises(AssertionError):
                list(group_reader.read_chunked(0))


class TestIntegration:
    def test_complete_workflow_and_nested_state(
        self, simple_state, nested_state, temp_file
    ):
        """Test complete write/read workflow with simple and nested states."""
        # Simple state workflow
        config = {
            "trajectory": WriterGroupConfig(
                view=view(lambda s: {"pos": s.position, "vel": s.velocity}),
                logging_frequency=EveryNStep(2),
            ),
            "initial": WriterGroupConfig(
                view=view(lambda s: {"energy": jnp.array(s.energy)}),
                logging_frequency=Once(),
            ),
        }
        writer = HDF5StorageWriter(temp_file, config, simple_state, total_steps=10)
        with writer:
            for i in range(10):
                state = SimpleState(
                    position=simple_state.position + i * 0.1,
                    velocity=simple_state.velocity + i * 0.01,
                    energy=simple_state.energy + i,
                )
                writer.log(state, i)

        with HDF5StorageReader(temp_file) as reader:
            traj = reader.focus_group("group['trajectory']")[:]
            assert traj["pos"].shape == (5, 3)
            npt.assert_array_almost_equal(traj["pos"][0], simple_state.position)

            init = reader.focus_group("group['initial']")[...]
            assert init["energy"].shape == ()
            assert init["energy"] == simple_state.energy

        # Nested state workflow (separate temp file)
        with tempfile.NamedTemporaryFile(suffix=".h5", delete=False) as tmp:
            nested_path = tmp.name

        try:
            nested_config = {
                "system": WriterGroupConfig(
                    view=view(lambda s: {"pos": s.system.positions}),
                    logging_frequency=EveryNStep(1),
                ),
                "metadata": WriterGroupConfig(
                    view=view(lambda s: {"temp": jnp.array(s.system.temperature)}),
                    logging_frequency=EveryNStep(5),
                ),
            }
            writer2 = HDF5StorageWriter(
                nested_path, nested_config, nested_state, total_steps=10
            )
            with writer2:
                for i in range(10):
                    ns = NestedState(
                        system=SystemData(
                            positions=nested_state.system.positions + i,
                            forces=nested_state.system.forces,
                            temperature=nested_state.system.temperature + i * 10,
                        ),
                        metadata=nested_state.metadata,
                    )
                    writer2.log(ns, i)

            with HDF5StorageReader(nested_path) as reader:
                assert reader.focus_group("group['system']")[:]["pos"].shape == (
                    10,
                    2,
                    2,
                )
                assert reader.focus_group("group['metadata']")[:]["temp"].shape == (2,)
        finally:
            import os

            if os.path.exists(nested_path):
                os.unlink(nested_path)


def _array_dataset(group: h5py.Group) -> h5py.Dataset:
    name = next(k for k in group.keys() if k.startswith("array"))
    return group[name]  # type: ignore[return-value]


def _filter_ids(ds: h5py.Dataset) -> list[int]:
    """HDF5 filter ids applied to ``ds`` (e.g. ``1`` shuffle, ``32015`` zstd)."""
    dcpl = ds.id.get_create_plist()
    return [dcpl.get_filter(i)[0] for i in range(dcpl.get_nfilters())]


class TestCompression:
    def test_dataset_kwargs_sizing(self):
        """Per-leaf chunk sizing: time-axis target, scalars uncompressed."""
        c = Compression(target_chunk_bytes=1 << 20)
        # Large per-frame array: chunk holds target_bytes // frame_bytes frames.
        kw = c.dataset_kwargs((1000,), (1326, 3), itemsize=8)
        assert kw["chunks"] == ((1 << 20) // (1326 * 3 * 8), 1326, 3)
        # Default codec is zstd (via hdf5plugin) + byte-shuffle.
        assert kw["shuffle"] is True
        assert kw["compression"] == hdf5plugin.Zstd.filter_id
        assert kw["compression_opts"] == (1,)
        # Scalar-per-step: single chunk spanning the whole time axis.
        assert c.dataset_kwargs((1000,), (), itemsize=8)["chunks"] == (1000,)
        # Logged once (no time axis): one chunk spanning the whole array.
        assert c.dataset_kwargs((), (4, 3), itemsize=8)["chunks"] == (4, 3)
        # Rank-0 scalar: cannot chunk, so uncompressed.
        assert c.dataset_kwargs((), (), itemsize=8) == {}

    def test_gzip_has_level(self):
        kw = Compression(codec="gzip", level=4).dataset_kwargs((10,), (5,), itemsize=8)
        assert kw["compression"] == "gzip"
        assert kw["compression_opts"] == 4

    def test_lzf_has_no_level(self):
        kw = Compression(codec="lzf").dataset_kwargs((10,), (5,), itemsize=8)
        assert kw["compression"] == "lzf"
        assert "compression_opts" not in kw

    def test_roundtrip_and_filters_applied(self, temp_file: str):
        """Default compression round-trips and lands zstd+shuffle+chunks on datasets."""
        state = SimpleState(
            position=jnp.zeros((64, 3)), velocity=jnp.zeros((64, 3)), energy=1.0
        )
        config = WriterGroupConfig(
            view=view(lambda s: {"pos": s.position}),
            logging_frequency=EveryNStep(1),
        )  # default compression == Compression() (zstd + shuffle)
        writer = HDF5StorageWriter(temp_file, config, state, total_steps=20)
        with writer:
            for i in range(20):
                writer.log(SimpleState(state.position + i, state.velocity, 1.0), i)

        with HDF5StorageReader(temp_file) as reader:
            pos = reader.focus_group("group")[:]["pos"]
            assert pos.shape == (20, 64, 3)
            npt.assert_array_equal(pos[7], state.position + 7)

        with h5py.File(temp_file, "r") as f:
            ds = _array_dataset(f["group"])  # type: ignore[arg-type]
            assert hdf5plugin.Zstd.filter_id in _filter_ids(ds)
            assert ds.shuffle is True
            assert ds.chunks is not None and ds.chunks[0] >= 1

    def test_compression_none_is_contiguous(
        self, simple_state: SimpleState, temp_file: str
    ):
        config = WriterGroupConfig(
            view=view(lambda s: {"pos": s.position}),
            logging_frequency=EveryNStep(1),
            compression=None,
        )
        writer = HDF5StorageWriter(temp_file, config, simple_state, total_steps=5)
        with writer:
            for i in range(5):
                writer.log(simple_state, i)

        with h5py.File(temp_file, "r") as f:
            ds = _array_dataset(f["group"])  # type: ignore[arg-type]
            assert ds.compression is None
            assert ds.chunks is None


class TestAutoBatching:
    def test_auto_batch_size_property(self, temp_file: str):
        """GroupWriters.batch_size derives from datasets + compression."""
        from kups.core.storage import _DEFAULT_CHUNK_BYTES, _MAX_AUTO_BATCH

        # Frame large enough that the chunk-fitting formula binds below the cap.
        n = 20_000
        state = SimpleState(
            position=jnp.zeros((n,)), velocity=jnp.zeros((1,)), energy=0.0
        )
        expected = _DEFAULT_CHUNK_BYTES // (state.position.dtype.itemsize * n)
        assert 1 < expected < _MAX_AUTO_BATCH

        # Large per-frame leaf: the chunk-fitting formula binds.
        cfg = WriterGroupConfig(view(lambda s: {"p": s.position}), EveryNStep(1))
        with HDF5StorageWriter(temp_file, cfg, state, total_steps=2000) as w:
            assert w._group_writers[0].batch_size == expected

        # Tiny per-frame leaf: the cap binds.
        cfg = WriterGroupConfig(view(lambda s: {"e": s.velocity}), EveryNStep(1))
        with HDF5StorageWriter(temp_file, cfg, state, total_steps=2000) as w:
            assert w._group_writers[0].batch_size == _MAX_AUTO_BATCH

        # Logged once (no time axis): no batching.
        cfg = WriterGroupConfig(view(lambda s: {"p": s.position}), Once())
        with HDF5StorageWriter(temp_file, cfg, state, total_steps=2000) as w:
            assert w._group_writers[0].batch_size == 1

    def test_auto_batched_roundtrip_multiblock(self, temp_file: str):
        """Large frames force a small auto batch -> multiple blocks + a partial tail."""
        n = 60_000  # frame is a big fraction of the 1 MiB target -> batch < num_steps
        state = SimpleState(
            position=jnp.zeros((n,)), velocity=jnp.zeros((1,)), energy=0.0
        )
        config = WriterGroupConfig(
            view=view(lambda s: {"pos": s.position}),
            logging_frequency=EveryNStep(1),
        )
        writer = HDF5StorageWriter(temp_file, config, state, total_steps=10)
        with writer:
            for i in range(10):
                writer.log(SimpleState(state.position + i, state.velocity, 0.0), i)

        with HDF5StorageReader(temp_file) as reader:
            pos = reader.focus_group("group")[:]["pos"]
            assert pos.shape == (10, n)
            for i in (0, 4, 9):
                npt.assert_array_equal(pos[i], state.position + i)

    def test_auto_handles_mixed_once_and_every_n(self, temp_file: str):
        """Auto batching coexists with a Once group (single Ellipsis-indexed write)."""
        state = SimpleState(
            position=jnp.zeros((3,)), velocity=jnp.zeros((3,)), energy=0.0
        )
        config = {
            "traj": WriterGroupConfig(
                view=view(lambda s: {"pos": s.position}),
                logging_frequency=EveryNStep(1),
            ),
            "init": WriterGroupConfig(
                view=view(lambda s: {"pos": s.position}),
                logging_frequency=Once(),
            ),
        }
        writer = HDF5StorageWriter(temp_file, config, state, total_steps=7)
        with writer:
            for i in range(7):
                writer.log(SimpleState(state.position + i, state.velocity, 0.0), i)

        with HDF5StorageReader(temp_file) as reader:
            traj = reader.focus_group("group['traj']")[:]["pos"]
            assert traj.shape == (7, 3)
            npt.assert_array_equal(traj[6], state.position + 6)
            init = reader.focus_group("group['init']")[...]["pos"]
            npt.assert_array_equal(init, state.position)


@dataclass
class _Row:
    energy: jax.Array
    force: jax.Array


@dataclass
class _StepStore:
    systems: Table[SystemId, _Row]
    volume: jax.Array


@dataclass
class _SelState:
    step: _StepStore


def _make_sel_state(n_systems: int, i: int) -> _SelState:
    keys = tuple(SystemId(s) for s in range(n_systems))
    base = jnp.arange(n_systems, dtype=jnp.float64)
    systems = Table(keys, _Row(energy=base + i, force=base * 0.1 + i))
    return _SelState(step=_StepStore(systems=systems, volume=base + 10.0 + i))


class TestFieldSelection:
    """Selective (`select=`) reads of single fields and sub-trees."""

    def test_select_field_and_subtree(self, temp_file: str):
        """A lens reads only its field; matches the corresponding whole-group read."""
        n_systems, n_steps = 3, 10
        config = WriterGroupConfig(
            view=view(lambda s: s.step), logging_frequency=EveryNStep(1)
        )
        writer = HDF5StorageWriter(
            temp_file, config, _make_sel_state(n_systems, 0), total_steps=n_steps
        )
        with writer:
            for i in range(n_steps):
                writer.log(_make_sel_state(n_systems, i), i)

        with HDF5StorageReader(temp_file) as reader:
            g = reader.focus_group("group")
            full = g[:]

            # Single leaf: returns just that array.
            energy = g.read(select=lambda d: d.systems.data.energy)
            assert energy.shape == (n_steps, n_systems)
            npt.assert_array_equal(energy, full.systems.data.energy)

            # Sub-tree: returns the row struct with only its leaves.
            row = g.read(select=lambda d: d.systems.data)
            npt.assert_array_equal(row.force, full.systems.data.force)

            # Selecting a Table preserves its static keys.
            systems = g.read(select=lambda d: d.systems)
            assert systems.keys == tuple(SystemId(s) for s in range(n_systems))
            npt.assert_array_equal(systems.data.energy, full.systems.data.energy)

            # Final-frame field read (relaxation-style access).
            last = g.read(n_steps - 1, select=lambda d: d.systems.data.energy)
            npt.assert_array_equal(last, full.systems.data.energy[n_steps - 1])

    def test_select_chunked(self, temp_file: str):
        """Chunked field reads tile back into the full single-field series."""
        n_systems, n_steps = 2, 10
        config = WriterGroupConfig(
            view=view(lambda s: s.step), logging_frequency=EveryNStep(1)
        )
        writer = HDF5StorageWriter(
            temp_file, config, _make_sel_state(n_systems, 0), total_steps=n_steps
        )
        with writer:
            for i in range(n_steps):
                writer.log(_make_sel_state(n_systems, i), i)

        with HDF5StorageReader(temp_file) as reader:
            g = reader.focus_group("group")
            full_energy = g[:].systems.data.energy
            chunks = list(g.read_chunked(4, select=lambda d: d.systems.data.energy))
            assert [c.shape[0] for c in chunks] == [4, 4, 2]
            npt.assert_array_equal(jnp.concatenate(chunks), full_energy)


class TestBatchedLogging:
    @pytest.mark.parametrize("batch_size", [1, 4, 7, 15])
    @pytest.mark.parametrize("compile_views", [True, False])
    @pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
    def test_log_batch_matches_per_step_log(
        self,
        tmp_path,
        batch_size: int,
        compile_views: bool,
        dtype: jnp.dtype,
    ):
        """log_batch writes the exact same datasets and actual_steps as per-step log."""
        total_steps = 11
        keys = (SystemId(0), SystemId(1))

        def make_state(step: int) -> _SelState:
            base = jnp.arange(2, dtype=dtype)
            systems = Table(keys, _Row(energy=base + step, force=base * 0.25 + step))
            return _SelState(step=_StepStore(systems=systems, volume=base + 10 + step))

        states = [make_state(i) for i in range(total_steps)]
        if not compile_views:
            states = [jax.device_get(s) for s in states]

        config = {
            "init": WriterGroupConfig(view(lambda s: s.step), Once()),
            "every": WriterGroupConfig(view(lambda s: s.step), EveryNStep(1)),
            "sparse": WriterGroupConfig(
                view(lambda s: {"vol": s.step.volume}), EveryNStep(3)
            ),
            "raw": WriterGroupConfig(identity, EveryNStep(1)),
        }

        ref_path = tmp_path / "ref.h5"
        batch_path = tmp_path / "batch.h5"

        with HDF5StorageWriter(
            ref_path,
            config,
            states[0],
            total_steps=total_steps,
            compile_views=compile_views,
        ) as writer:
            for i, state in enumerate(states):
                writer.log(state, i)

        with HDF5StorageWriter(
            batch_path,
            config,
            states[0],
            total_steps=total_steps,
            compile_views=compile_views,
        ) as writer:
            writer.log_batch(StateBatch.from_states([states[0]])[0:0], 0)
            for start in range(0, total_steps, batch_size):
                chunk = StateBatch.from_states(states[start : start + batch_size])
                writer.log_batch(chunk, start)

        with (
            HDF5StorageReader(ref_path) as ref,
            HDF5StorageReader(batch_path) as batched,
        ):
            assert (
                batched.file.attrs["actual_steps"]
                == ref.file.attrs["actual_steps"]
                == total_steps
            )
            for name in ("init", "every", "sparse", "raw"):
                key = f"group['{name}']"
                ref_val = ref.focus_group(key)[...]
                bat_val = batched.focus_group(key)[...]
                for a, b in zip(
                    jax.tree.leaves(ref_val), jax.tree.leaves(bat_val), strict=True
                ):
                    npt.assert_array_equal(b, a)

    def test_host_identity_batch_avoids_device_and_single_step_stacking(
        self, temp_file: str, monkeypatch: pytest.MonkeyPatch
    ):
        def fail_stack(_states: object) -> None:
            pytest.fail("Host batch must not call _stack_leaves")

        def fail_write_block(*_args: object) -> None:
            pytest.fail("Host batch must write pre-stacked leaves directly")

        monkeypatch.setattr("kups.core.storage._stack_leaves", fail_stack)
        monkeypatch.setattr(
            "kups.core.storage.Hdf5ObjWriter.write_block", fail_write_block
        )

        initial = np.arange(4, dtype=np.float64)
        batch = StateBatch.from_states([initial + i for i in range(6)])
        config = WriterGroupConfig(identity, EveryNStep(1))
        with HDF5StorageWriter(
            temp_file, config, initial, total_steps=6, compile_views=False
        ) as writer:
            writer.log_batch(batch[:3], 0)
            writer.log_batch(batch[3:], 3)

        with HDF5StorageReader(temp_file) as reader:
            npt.assert_array_equal(
                reader.focus_group("group")[:],
                initial + np.arange(6)[:, None],
            )

    def test_interleaved_log_and_log_batch_and_non_contiguous_frequency(
        self, temp_file: str
    ):
        class NonContiguous:
            def should_log(self, step: int) -> bool:
                return step in (0, 2, 5)

            def leading_shape(self, total_steps: int) -> tuple[int, ...]:
                del total_steps
                return (6,)

            def dataset_index(self, step: int) -> int:
                return step

        initial = np.array([1.0, 2.0])
        config = {
            "every": WriterGroupConfig(identity, EveryNStep(1)),
            "picked": WriterGroupConfig(identity, NonContiguous()),
        }
        with HDF5StorageWriter(
            temp_file, config, initial, total_steps=6, compile_views=False
        ) as writer:
            writer.log(initial + 0, 0)
            writer.log_batch(
                StateBatch.from_states([initial + 1, initial + 2, initial + 3]), 1
            )
            writer.log(initial + 4, 4)
            writer.log_batch(StateBatch.from_states([initial + 5]), 5)

        with HDF5StorageReader(temp_file) as reader:
            every = reader.focus_group("group['every']")[...]
            picked = reader.focus_group("group['picked']")[...]
            npt.assert_array_equal(every, initial + np.arange(6)[:, None])
            for step in (0, 2, 5):
                npt.assert_array_equal(picked[step], initial + step)

    def test_device_batch_with_host_view_and_swmr_chunk_flush(self, temp_file: str):
        """Device StateBatch with compile_views=False transfers to host for custom views,
        and completed chunks are flushed for live SWMR readers."""
        chunk_frames = 4
        n_elem = 64
        total_steps = 10
        compression = Compression(target_chunk_bytes=chunk_frames * n_elem * 8)

        def host_view(sample: NDArray[np.float64]) -> NDArray[np.float64]:
            assert isinstance(sample, np.ndarray)
            return sample * 2.0

        initial = jnp.arange(n_elem, dtype=jnp.float64)
        config = {
            "raw": WriterGroupConfig(identity, EveryNStep(1), compression=compression),
            "scaled": WriterGroupConfig(
                host_view, EveryNStep(1), compression=compression
            ),
        }
        expected = np.asarray(initial) + np.arange(total_steps)[:, None]

        with HDF5StorageWriter(
            temp_file,
            config,
            np.asarray(initial),
            total_steps=total_steps,
            compile_views=False,
        ) as writer:
            assert writer._file is not None
            _, _, rdcc_nbytes, _ = writer._file.id.get_access_plist().get_cache()
            assert rdcc_nbytes >= chunk_frames * n_elem * 8

            # Cross the first chunk boundary (frame 4) and drain background queue.
            writer.log_batch(StateBatch.from_states([initial + i for i in range(5)]), 0)
            assert writer._bg_writer is not None
            writer._bg_writer.data_queue.join()
            with h5py.File(temp_file, "r", libver="latest", swmr=True) as reader:
                ds = _array_dataset(reader["group['raw']"])  # type: ignore[arg-type]
                ds.refresh()
                npt.assert_array_equal(ds[:chunk_frames], expected[:chunk_frames])

            writer.log_batch(
                StateBatch.from_states([initial + i for i in range(5, total_steps)]), 5
            )

        with HDF5StorageReader(temp_file) as reader:
            npt.assert_array_equal(reader.focus_group("group['raw']")[:], expected)
            npt.assert_array_equal(
                reader.focus_group("group['scaled']")[:], expected * 2.0
            )
