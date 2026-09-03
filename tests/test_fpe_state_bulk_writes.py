"""Deferred flushing must speed the bulk save up without changing the file.

Saving a correctable session copies one chunk per (frame, body part) — 179k of
them for a 10k-frame six-animal run — and `_write_chunk` msync'd the whole
mapped range after every one. On a multi-GB state that dominates the save.
`bulk_writes()` defers the flush; these tests assert it changes nothing else.
"""

import numpy as np
import pytest

from diplomat.predictors.sfpe import file_io as fio
from diplomat.predictors.sfpe.file_io import DiplomatFPEState

HEADER = fio.DIPST_FRAME_HEADER
PAYLOADS = [f"payload-{i}-".encode() + b"x" * (i % 29) for i in range(120)]


def _write(path, bulk):
    with open(path, "w+b") as fh:
        fh.write(b"\0" * (1 << 20))          # stands in for the embedded video
        fh.flush()
        state = DiplomatFPEState(fh, frame_count=len(PAYLOADS))
        if bulk:
            with state.bulk_writes():
                for i, payload in enumerate(PAYLOADS):
                    state._write_chunk(1 + i, HEADER, payload)
        else:
            for i, payload in enumerate(PAYLOADS):
                state._write_chunk(1 + i, HEADER, payload)
        state.close()


def _read(path):
    with open(path, "r+b") as fh:
        state = DiplomatFPEState(fh, frame_count=len(PAYLOADS))
        out = [state._load_chunk(1 + i)[2] for i in range(len(PAYLOADS))]
        state.close()
    return out


def test_bulk_writes_round_trip(tmp_path):
    path = tmp_path / "bulk.dipui"
    _write(path, bulk=True)
    assert _read(path) == PAYLOADS


def test_bulk_writes_produce_identical_bytes(tmp_path):
    """The optimisation must be invisible in the output, not merely close."""
    plain, bulk = tmp_path / "plain.dipui", tmp_path / "bulk.dipui"
    _write(plain, bulk=False)
    _write(bulk, bulk=True)

    assert _read(plain) == _read(bulk)
    assert plain.read_bytes() == bulk.read_bytes()


def test_flush_is_restored_after_the_context(tmp_path):
    path = tmp_path / "state.dipui"
    with open(path, "w+b") as fh:
        fh.write(b"\0" * (1 << 20))
        fh.flush()
        state = DiplomatFPEState(fh, frame_count=4)
        assert state._defer_flush is False
        with state.bulk_writes():
            assert state._defer_flush is True
        assert state._defer_flush is False
        state.close()


def test_flush_is_restored_even_if_the_body_raises(tmp_path):
    path = tmp_path / "state.dipui"
    with open(path, "w+b") as fh:
        fh.write(b"\0" * (1 << 20))
        fh.flush()
        state = DiplomatFPEState(fh, frame_count=4)
        with pytest.raises(RuntimeError):
            with state.bulk_writes():
                raise RuntimeError("boom")
        assert state._defer_flush is False
        # Still usable afterwards.
        state._write_chunk(1, HEADER, b"after")
        assert state._load_chunk(1)[2] == b"after"
        state.close()


def test_nested_bulk_writes_do_not_re_enable_flushing_early(tmp_path):
    path = tmp_path / "state.dipui"
    with open(path, "w+b") as fh:
        fh.write(b"\0" * (1 << 20))
        fh.flush()
        state = DiplomatFPEState(fh, frame_count=4)
        with state.bulk_writes():
            with state.bulk_writes():
                assert state._defer_flush is True
            # The inner context must not turn flushing back on for the outer.
            assert state._defer_flush is True
        assert state._defer_flush is False
        state.close()
