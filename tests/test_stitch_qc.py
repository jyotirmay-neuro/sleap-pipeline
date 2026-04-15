# tests/test_stitch_qc.py
import json
from pathlib import Path
import pytest
from sleap_pipeline.stitch_qc import StitchQCReport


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
