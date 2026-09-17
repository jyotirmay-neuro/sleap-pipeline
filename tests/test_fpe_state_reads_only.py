"""Reading a saved state back must not rewrite it.

Every frame read from a .dipui goes through a cache that writes entries back to
the file as they are evicted, in case the reader changed them. Picking the final
poses reads the whole state once, so saving a session rewrote it immediately
afterwards: one compress, one chunk write and one msync per frame and body part.
`reads_only()` keeps the writes that are still pending, then drops read frames
instead of writing them.
"""
import numpy as np
import pytest

from diplomat.predictors.fpe.sparse_storage import (
    ForwardBackwardFrame,
    SparseTrackingData,
)
from diplomat.predictors.sfpe import file_io as fio
from diplomat.predictors.sfpe.disk_sparse_storage import DiskBackedForwardBackwardData

FRAMES, PARTS, CACHE = 12, 4, 5


def _frame(rng, seed):
    frame = ForwardBackwardFrame()
    n = int(rng.integers(3, 9))
    data = SparseTrackingData(2.0)
    data.pack(rng.uniform(0, 50, n).astype(np.float32),
              rng.uniform(0, 50, n).astype(np.float32),
              rng.uniform(0, 1, n).astype(np.float32))
    frame.orig_data = data
    frame.src_data = data
    frame.frame_probs = rng.uniform(0, 1, n).astype(np.float32)
    frame.occluded_probs = rng.uniform(0, 1, 3).astype(np.float32)
    frame.occluded_coords = rng.uniform(0, 50, (3, 2)).astype(np.float32)
    frame.enter_state = float(seed)
    return frame


def _new_state(path, cache=CACHE):
    fh = open(path, "w+b")
    fh.write(bytes(1 << 20))            # stands in for the embedded video
    fh.flush()
    return fh, DiskBackedForwardBackwardData(FRAMES, PARTS, fh, cache, is_new_file=True)


def _fill(holder, rng):
    written = []
    for f in range(FRAMES):
        row = [_frame(rng, f * PARTS + b) for b in range(PARTS)]
        for b in range(PARTS):
            holder.frames[f][b] = row[b]
        written.append(row)
    return written


def _same(a, b):
    assert a.enter_state == b.enter_state
    for name in ("frame_probs", "occluded_probs", "occluded_coords"):
        np.testing.assert_array_equal(getattr(a, name), getattr(b, name))
    for x, y in zip(a.src_data.unpack(), b.src_data.unpack()):
        np.testing.assert_array_equal(x, y)


@pytest.fixture
def writes(monkeypatch):
    counter = {"n": 0}
    original = fio.DiplomatFPEState._write_chunk

    def counted(self, index, chunk_type, data):
        counter["n"] += 1
        return original(self, index, chunk_type, data)

    monkeypatch.setattr(fio.DiplomatFPEState, "_write_chunk", counted)
    return counter


def test_reading_writes_nothing_and_gives_the_frames_back(tmp_path, writes):
    rng = np.random.default_rng(0)
    fh, holder = _new_state(tmp_path / "state.dipui")
    written = _fill(holder, rng)

    with holder.reads_only():
        before = writes["n"]
        for f in range(FRAMES):
            for b in range(PARTS):
                _same(written[f][b], holder.frames[f][b])
        assert writes["n"] == before        # nothing was rewritten while reading

    holder.close()
    fh.close()


def test_frames_waiting_in_the_cache_are_kept(tmp_path):
    """Entering the block must write what the save left in the cache."""
    rng = np.random.default_rng(1)
    fh, holder = _new_state(tmp_path / "state.dipui")
    written = _fill(holder, rng)          # the last CACHE entries are still in memory

    with holder.reads_only():
        pass
    holder.close()
    fh.close()

    fh = open(tmp_path / "state.dipui", "r+b")
    reopened = DiskBackedForwardBackwardData(FRAMES, PARTS, fh, CACHE)
    for f in range(FRAMES):
        for b in range(PARTS):
            _same(written[f][b], reopened.frames[f][b])
    reopened.close()
    fh.close()


def test_writes_resume_after_the_block(tmp_path):
    rng = np.random.default_rng(2)
    fh, holder = _new_state(tmp_path / "state.dipui")
    _fill(holder, rng)
    with holder.reads_only():
        holder.frames[0][0]
    changed = _frame(rng, 99)
    holder.frames[0][0] = changed
    holder.close()
    fh.close()

    fh = open(tmp_path / "state.dipui", "r+b")
    reopened = DiskBackedForwardBackwardData(FRAMES, PARTS, fh, CACHE)
    _same(changed, reopened.frames[0][0])
    reopened.close()
    fh.close()


def test_write_back_is_restored_even_if_the_body_raises(tmp_path):
    rng = np.random.default_rng(3)
    fh, holder = _new_state(tmp_path / "state.dipui")
    _fill(holder, rng)
    with pytest.raises(RuntimeError):
        with holder.reads_only():
            raise RuntimeError("boom")
    assert holder._cache.write_back
    holder.close()
    fh.close()


def test_a_state_without_a_lock_round_trips(tmp_path):
    """The hybrid save is single process, so it builds the holder without one."""
    rng = np.random.default_rng(4)
    fh, holder = _new_state(tmp_path / "state.dipui")
    assert isinstance(holder._frames._lock, fio.DummyLock)
    written = _fill(holder, rng)
    holder.close()
    fh.close()

    fh = open(tmp_path / "state.dipui", "r+b")
    reopened = DiskBackedForwardBackwardData(FRAMES, PARTS, fh, CACHE)
    for f in range(FRAMES):
        for b in range(PARTS):
            _same(written[f][b], reopened.frames[f][b])
    reopened.close()
    fh.close()
