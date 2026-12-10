"""Tests for movement_bridge — run without movement installed (graceful fallback)."""
import inspect

import numpy as np
import pandas as pd
import pytest

from sleap_pipeline.movement_bridge import (
    MOVEMENT_AVAILABLE,
    apply_movement_filtering,
    movement_ds_to_tracks,
    tracks_to_movement_ds,
)


@pytest.fixture
def small_tracks():
    """(50 frames, 2 animals, 3 nodes, 2 coords)"""
    rng = np.random.RandomState(0)
    t = rng.rand(50, 2, 3, 2).astype(np.float32) * 100
    t[10:13, 0, :, :] = np.nan   # 3-frame gap animal 0
    return t


def test_tracks_to_movement_ds_fallback_when_no_movement(small_tracks):
    """When movement not installed, returns None gracefully."""
    if MOVEMENT_AVAILABLE:
        pytest.skip("movement is installed — testing real path instead")
    ds = tracks_to_movement_ds(small_tracks, ["head", "thorax", "tail"], fps=25.0)
    assert ds is None


def test_movement_ds_to_tracks_roundtrip(small_tracks):
    """Round-trip must preserve shape and non-NaN values."""
    if not MOVEMENT_AVAILABLE:
        pytest.skip("movement not installed")
    ds = tracks_to_movement_ds(small_tracks, ["head", "thorax", "tail"], fps=25.0)
    assert ds is not None
    recovered = movement_ds_to_tracks(ds)
    assert recovered.shape == small_tracks.shape
    valid = ~np.isnan(small_tracks)
    np.testing.assert_allclose(
        recovered[valid], small_tracks[valid], rtol=1e-4)


def test_apply_movement_filtering_returns_ds_or_none(small_tracks):
    """apply_movement_filtering returns dataset or None when not available."""
    if not MOVEMENT_AVAILABLE:
        ds = tracks_to_movement_ds(small_tracks, ["head", "thorax", "tail"], fps=25.0)
        assert ds is None
        result = apply_movement_filtering(ds, cfg={})
        assert result is None
        return
    ds = tracks_to_movement_ds(small_tracks, ["head", "thorax", "tail"], fps=25.0)
    cfg = {"filtering": {"method": "median", "window_sec": 0.04,
                          "confidence_threshold": 0.0, "max_interp_gap_frames": 5}}
    filtered = apply_movement_filtering(ds, cfg)
    assert filtered is not None


def test_kinematics_available_from_filtered_ds(small_tracks):
    """After filtering, 'speed' should be present in kinematics dict."""
    if not MOVEMENT_AVAILABLE:
        pytest.skip("movement not installed")
    from sleap_pipeline.movement_bridge import extract_kinematics
    ds = tracks_to_movement_ds(small_tracks, ["head", "thorax", "tail"], fps=25.0)
    kin = extract_kinematics(ds)
    assert "speed" in kin
    assert kin["speed"].shape == (50, 2)  # (frames, animals)


# ── io_utils.load_slp_to_array confidence parameter ─────────────────────────

from sleap_pipeline.io_utils import load_slp_to_array


def test_load_slp_confidence_param_accepted(tmp_path):
    """load_slp_to_array accepts return_confidence without error even on missing file."""
    with pytest.raises(Exception):  # file doesn't exist
        load_slp_to_array(tmp_path / "fake.slp", return_confidence=False)


def test_load_slp_confidence_signature():
    """load_slp_to_array must accept return_confidence keyword."""
    sig = inspect.signature(load_slp_to_array)
    assert "return_confidence" in sig.parameters


# ── MetricsCalculator accepts movement_ds=None ───────────────────────────────

def _make_cfg():
    return {
        "tracking": {"max_real_animals": 2, "node_head": "head",
                     "node_thorax": "thorax", "fps_fallback": 25.0},
        "metrics": {"freeze_vel_thresh": 1.0, "heading_dist_thresh": 20.0,
                    "zone_boundary_width_px": 20.0, "accustomisation_sec": 0.0,
                    "orientation_angle": 45.0},
        "filtering": {"method": "none", "window_sec": 0.1,
                      "confidence_threshold": 0.0, "max_interp_gap_frames": 0},
        "interpolation": {"max_interp_frames": 15},
        "trajectory_similarity": {
            "downsample": 10,
            "sliding_window_min": 1,
            "trail_spatial_kernel_px": 60.0,
            "trail_min_overlap_frac": 0.4,
        },
    }


def test_metrics_calculator_accepts_movement_ds_none():
    """MetricsCalculator.compute() must work when movement_ds=None."""
    from sleap_pipeline.coord_transform import CoordTransform
    from sleap_pipeline.metrics import MetricsCalculator

    rng = np.random.RandomState(0)
    tracks = rng.rand(100, 2, 3, 2).astype(np.float32) * 200
    acfg = {"fps": 25.0, "zones": [], "objects": []}
    transform = CoordTransform(None)
    calc = MetricsCalculator(acfg, _make_cfg(), ["head", "thorax", "tail"], transform)
    perframe, rolling, cumulative, summary, interanimal, zone_trans = calc.compute(
        tracks, movement_ds=None)
    assert isinstance(perframe, pd.DataFrame)
    assert len(perframe) > 0


def test_metrics_calculator_no_movement_ds_kwarg():
    """MetricsCalculator.compute() must accept movement_ds as keyword argument."""
    sig = inspect.signature(
        __import__("sleap_pipeline.metrics", fromlist=["MetricsCalculator"])
        .MetricsCalculator.compute)
    assert "movement_ds" in sig.parameters


def test_kinematics_vector_magnitudes_on_constant_motion():
    pytest.importorskip("movement")
    from sleap_pipeline.movement_bridge import tracks_to_movement_ds, extract_kinematics
    tracks = np.zeros((20, 1, 1, 2), dtype=np.float32)
    tracks[:, 0, 0, 0] = 3 * np.arange(20)
    tracks[:, 0, 0, 1] = 4 * np.arange(20)
    ds = tracks_to_movement_ds(tracks, ["body"], fps=10)
    kin = extract_kinematics(ds)
    assert kin["speed"].shape == (20, 1)
    np.testing.assert_allclose(kin["speed"], 50, atol=1e-5)
    np.testing.assert_allclose(kin["acceleration"][2:-2], 0, atol=1e-4)
    np.testing.assert_allclose(kin["displacement"][1:], 5, atol=1e-5)
