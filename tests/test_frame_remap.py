"""Tests for FrameRemap: identity, CSV loading, bidirectional mapping."""
import csv
import sys
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

# cv2 is imported transitively via utils.py but not needed for FrameRemap tests.
if "cv2" not in sys.modules:
    sys.modules["cv2"] = MagicMock()

from sleap_pipeline.frame_remap import FrameRemap


# ── Helpers ───────────────────────────────────────────────────────────────────

def _write_argos_csv(path: Path, inframes, outframes):
    """Write a minimal argos capture CSV."""
    with open(path, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["inframe", "outframe", "timestamp"])
        for inf, outf in zip(inframes, outframes):
            writer.writerow([inf, outf, 0.0])


# ── Identity remap ────────────────────────────────────────────────────────────

def test_identity_is_identity():
    r = FrameRemap.identity(10)
    assert r.is_identity
    assert r.n_shortened_frames == 10


def test_identity_flat_to_original():
    r = FrameRemap.identity(5)
    for i in range(5):
        assert r.flat_to_original(i) == i


def test_identity_chunk_to_original():
    r = FrameRemap.identity(5)
    for i in range(5):
        assert r.chunk_to_original(0, i) == i


def test_identity_original_to_chunk():
    r = FrameRemap.identity(5)
    assert r.original_to_chunk(3) == (0, 3)


def test_identity_no_removed_frames():
    r = FrameRemap.identity(5)
    assert len(r.get_removed_frames()) == 0


def test_identity_kept_frames():
    r = FrameRemap.identity(5)
    np.testing.assert_array_equal(r.get_kept_frames(), np.arange(5))


# ── From argos CSVs ───────────────────────────────────────────────────────────

def test_empty_csv_list_is_identity():
    r = FrameRemap.from_argos_csvs([], total_original_frames=0)
    assert r.is_identity


def test_single_chunk_csv(tmp_path):
    p = tmp_path / "chunk_000.csv"
    # frames 0,2,4 kept (odd frames removed)
    _write_argos_csv(p, inframes=[0, 2, 4], outframes=[0, 1, 2])
    r = FrameRemap.from_argos_csvs([p], total_original_frames=5)
    assert r.n_shortened_frames == 3
    assert r.n_chunks == 1


def test_flat_to_original_single_chunk(tmp_path):
    p = tmp_path / "chunk_000.csv"
    _write_argos_csv(p, inframes=[0, 2, 4], outframes=[0, 1, 2])
    r = FrameRemap.from_argos_csvs([p], total_original_frames=5)
    assert r.flat_to_original(0) == 0
    assert r.flat_to_original(1) == 2
    assert r.flat_to_original(2) == 4


def test_original_to_chunk_hit(tmp_path):
    p = tmp_path / "c.csv"
    _write_argos_csv(p, inframes=[0, 2, 4], outframes=[0, 1, 2])
    r = FrameRemap.from_argos_csvs([p], total_original_frames=5)
    assert r.original_to_chunk(2) == (0, 1)


def test_original_to_chunk_miss_returns_none(tmp_path):
    p = tmp_path / "c.csv"
    _write_argos_csv(p, inframes=[0, 2, 4], outframes=[0, 1, 2])
    r = FrameRemap.from_argos_csvs([p], total_original_frames=5)
    assert r.original_to_chunk(1) is None  # frame 1 was removed
    assert r.original_to_chunk(3) is None  # frame 3 was removed


def test_removed_frames(tmp_path):
    p = tmp_path / "c.csv"
    _write_argos_csv(p, inframes=[0, 2, 4], outframes=[0, 1, 2])
    r = FrameRemap.from_argos_csvs([p], total_original_frames=5)
    removed = r.get_removed_frames()
    np.testing.assert_array_equal(removed, np.array([1, 3]))


def test_two_chunks_flat_mapping(tmp_path):
    p0 = tmp_path / "chunk_000.csv"
    p1 = tmp_path / "chunk_001.csv"
    # chunk 0: orig frames 0,1 → short 0,1
    _write_argos_csv(p0, inframes=[0, 1], outframes=[0, 1])
    # chunk 1: orig frames 3,4 → short 0,1
    _write_argos_csv(p1, inframes=[3, 4], outframes=[0, 1])
    r = FrameRemap.from_argos_csvs([p0, p1], total_original_frames=5)
    assert r.n_shortened_frames == 4
    assert r.flat_to_original(0) == 0
    assert r.flat_to_original(1) == 1
    assert r.flat_to_original(2) == 3
    assert r.flat_to_original(3) == 4


def test_chunk_id_preserved_two_chunks(tmp_path):
    p0 = tmp_path / "chunk_000.csv"
    p1 = tmp_path / "chunk_001.csv"
    _write_argos_csv(p0, inframes=[0], outframes=[0])
    _write_argos_csv(p1, inframes=[5], outframes=[0])
    r = FrameRemap.from_argos_csvs([p0, p1], total_original_frames=6)
    assert r.chunk_to_original(0, 0) == 0
    assert r.chunk_to_original(1, 0) == 5


def test_bad_csv_missing_columns_raises(tmp_path):
    p = tmp_path / "bad.csv"
    p.write_text("frame,x\n0,1\n")
    with pytest.raises(ValueError, match="inframe"):
        FrameRemap.from_argos_csvs([p])


def test_csvs_sorted_naturally(tmp_path):
    """chunk_002 should come after chunk_001 regardless of OS dir order."""
    p1 = tmp_path / "chunk_001.csv"
    p2 = tmp_path / "chunk_002.csv"
    _write_argos_csv(p1, inframes=[10], outframes=[0])
    _write_argos_csv(p2, inframes=[20], outframes=[0])
    # Pass in reverse order — should still be sorted
    r = FrameRemap.from_argos_csvs([p2, p1], total_original_frames=21)
    assert r.flat_to_original(0) == 10  # chunk_001 first
    assert r.flat_to_original(1) == 20
