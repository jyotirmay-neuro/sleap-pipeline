# tests/test_stitch_qc.py
import json
from pathlib import Path
import sys
from unittest.mock import MagicMock

import pytest
import numpy as np

# cv2 is a top-level import in utils.py (pulled in transitively by stitcher.py)
# but is not needed by ChunkMerger.  Inject a stub so tests run without OpenCV.
if "cv2" not in sys.modules:
    sys.modules["cv2"] = MagicMock()

from sleap_pipeline.stitch_qc import StitchQCReport
from sleap_pipeline.stitcher import ChunkMerger


def test_stitch_qc_report_defaults():
    r = StitchQCReport(
        n_chunks=3,
        n_boundaries=2,
        n_links_made=2,
        n_links_failed=0,
        fragments_per_track={0: 2, 1: 3},
        nan_fraction_before_interp={0: 0.1, 1: 0.15},
        nan_fraction_final={0: 0.02, 1: 0.03},
        n_global_fragments_in=5,
        n_global_links_made=3,
        n_global_links_dropped=2,
        interpolated_frames_per_track={0: 50, 1: 80},
        mean_gap_size_frames=8.5,
        max_gap_size_frames=12,
    )
    assert r.identity_consistency_score == 1.0  # 2 links made / 2 boundaries
    assert r.overall_quality == "good"


def test_stitch_qc_report_json_roundtrip(tmp_path):
    r = StitchQCReport(
        n_chunks=2, n_boundaries=1, n_links_made=1, n_links_failed=0,
        fragments_per_track={0: 1}, nan_fraction_before_interp={0: 0.0},
        nan_fraction_final={0: 0.0}, n_global_fragments_in=1,
        n_global_links_made=0, n_global_links_dropped=1,
        interpolated_frames_per_track={0: 0},
        mean_gap_size_frames=0.0, max_gap_size_frames=0,
    )
    p = tmp_path / "stitch_qc.json"
    r.save(p)
    loaded = StitchQCReport.load(p)
    assert loaded.n_chunks == r.n_chunks
    assert loaded.n_links_made == r.n_links_made
    assert loaded.fragments_per_track == r.fragments_per_track


def test_overall_quality_poor():
    r = StitchQCReport(
        n_chunks=3, n_boundaries=2, n_links_made=0, n_links_failed=2,
        fragments_per_track={0: 5, 1: 5},
        nan_fraction_before_interp={0: 0.5, 1: 0.5},
        nan_fraction_final={0: 0.4, 1: 0.4},
        n_global_fragments_in=10, n_global_links_made=0, n_global_links_dropped=10,
        interpolated_frames_per_track={0: 0, 1: 0},
        mean_gap_size_frames=100.0, max_gap_size_frames=200,
    )
    assert r.overall_quality == "poor"


_CFG = {
    "tracking": {"max_real_animals": 2},
    "chunk_matching": {"max_link_dist": 100.0},
}


def _make_chunk(n_frames=10, n_tracks=2, n_nodes=3, seed=0):
    rng = np.random.RandomState(seed)
    data = rng.rand(n_frames, n_tracks, n_nodes, 2).astype(np.float32) * 100
    return {"data": data, "nodes": ["head", "thorax", "tail"]}


def test_chunk_merger_returns_stats():
    merger = ChunkMerger(_CFG)
    chunks = [_make_chunk(seed=0), _make_chunk(seed=1), _make_chunk(seed=2)]
    merged, nodes, merge_stats = merger.merge_from_arrays(chunks)
    assert merged.shape[0] == 30  # 3 * 10 frames
    assert "n_boundaries" in merge_stats
    assert merge_stats["n_boundaries"] == 2
    assert "n_links_made" in merge_stats
    assert "n_links_failed" in merge_stats
    assert merge_stats["n_links_made"] + merge_stats["n_links_failed"] == 2


from sleap_pipeline.stitcher import GlobalStitcher, interpolate_gaps

_STITCH_CFG = {
    "tracking": {"max_real_animals": 2},
    "stitching": {
        "max_stitch_gap": 30,
        "stitch_dist_thresh": 100.0,
        "heading_weight": 50.0,
        "no_link_cost": 1e6,
    },
}


def test_global_stitcher_returns_stats():
    rng = np.random.RandomState(0)
    tracks = rng.rand(50, 3, 3, 2).astype(np.float32) * 100
    stitcher = GlobalStitcher(["head", "thorax", "tail"], _STITCH_CFG)
    stitched, stitch_stats = stitcher.stitch(tracks)
    assert "n_fragments_in" in stitch_stats
    assert "n_links_made" in stitch_stats
    assert "n_fragments_dropped" in stitch_stats
    assert stitched.shape[1] == 2  # max_real_animals


def test_interpolate_gaps_returns_counts():
    tracks = np.ones((20, 2, 3, 2), dtype=np.float32)
    tracks[5:8, 0, :, :] = np.nan   # 3-frame gap
    filled, interp_stats = interpolate_gaps(tracks, max_gap=10)
    assert interp_stats["total_frames_interpolated"] == 3  # 3 frames × 1 track
    assert interp_stats["max_gap_frames"] == 3


from sleap_pipeline.stitch_qc import StitchQCReport


def test_build_stitch_qc_report_from_stats():
    """StitchQCReport.build() correctly aggregates stats dicts."""
    merge_stats = {"n_boundaries": 2, "n_links_made": 2, "n_links_failed": 0}
    stitch_stats = {"n_fragments_in": 6, "n_links_made": 3, "n_fragments_dropped": 3}
    interp_stats = {"total_frames_interpolated": 45, "mean_gap_frames": 9.0,
                    "max_gap_frames": 12}

    # before: track 0 has NaN frames 10-14
    tracks_before = np.ones((100, 2, 3, 2), dtype=np.float32)
    tracks_before[10:15, 0, :, :] = np.nan

    # after: NaNs filled (interpolated)
    tracks_after = tracks_before.copy()
    tracks_after[10:15, 0, :, :] = 1.0  # filled

    report = StitchQCReport.build(
        n_chunks=3,
        merge_stats=merge_stats,
        stitch_stats=stitch_stats,
        interp_stats=interp_stats,
        tracks_before_interp=tracks_before,
        tracks_final=tracks_after,
    )
    assert report.n_chunks == 3
    assert report.n_links_made == 2
    assert report.n_global_links_made == 3
    assert report.nan_fraction_before_interp[0] > report.nan_fraction_final[0]  # interpolation improved NaN fraction
    assert report.interpolated_frames_per_track[0] == 5  # 5 frames filled for track 0
