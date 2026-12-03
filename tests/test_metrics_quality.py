"""Regression tests for metric correctness.

Each test here pins a defect that produced confident-looking but wrong
numbers.  They use a synthetic session with known ground truth, so the
assertions are about recovering that truth rather than about matching
whatever the code happens to output.
"""
import json

import numpy as np
import pandas as pd
import pytest

from sleap_pipeline.config import DEFAULTS
from sleap_pipeline.coord_transform import CoordTransform
from sleap_pipeline.metrics import (
    MetricsCalculator,
    debounce_labels,
    min_duration_filter,
)

NODE_NAMES = ["nose", "head", "thorax", "abdomen", "tail"]
FPS = 25.0
ARENA = (20, 20, 280, 280)


# ── Signal helpers ───────────────────────────────────────────────────────────

def test_min_duration_filter_drops_short_runs():
    mask = np.array([1, 1, 0, 1, 1, 1, 1, 0], dtype=bool)
    out = min_duration_filter(mask, 3)
    assert out.tolist() == [False, False, False, True, True, True, True, False]


def test_min_duration_filter_is_a_noop_below_two_frames():
    mask = np.array([1, 0, 1], dtype=bool)
    assert min_duration_filter(mask, 1).tolist() == mask.tolist()
    assert min_duration_filter(np.array([], dtype=bool), 5).size == 0


def test_min_duration_filter_keeps_a_run_that_ends_the_array():
    mask = np.array([0, 0, 1, 1, 1], dtype=bool)
    assert min_duration_filter(mask, 3).tolist() == mask.tolist()


def test_debounce_labels_merges_short_runs_into_predecessor():
    labels = np.array(["a", "a", "a", "b", "a", "a"], dtype=object)
    assert debounce_labels(labels, 3).tolist() == ["a"] * 6


def test_debounce_labels_keeps_a_long_enough_run():
    labels = np.array(["a", "a", "b", "b", "b", "a"], dtype=object)
    out = debounce_labels(labels, 3)
    assert out.tolist() == ["a", "a", "b", "b", "b", "b"]


def test_debounce_labels_never_rewrites_the_opening_run():
    labels = np.array(["a", "b", "b", "b"], dtype=object)
    assert debounce_labels(labels, 3)[0] == "a"


# ── Fixtures ─────────────────────────────────────────────────────────────────

def _analysis_config():
    return {
        "fps": FPS,
        "zones": [
            {"name": "centre", "coordinates": [[100, 100], [100, 200],
                                               [200, 200], [200, 100]]},
            {"name": "periphery", "coordinates": [[20, 20], [20, 280],
                                                  [280, 280], [280, 20]]},
        ],
        "objects": [
            {"name": "shelter", "coordinates": [[30, 30], [30, 60],
                                                [60, 60], [60, 30]]},
        ],
        "crop_region": {"x0": 0, "y0": 0, "x1": 300, "y1": 300},
        "image_size": {"width": 300, "height": 300},
    }


def _calc(cfg=None):
    cfg = cfg or json.loads(json.dumps(DEFAULTS))
    acfg = _analysis_config()
    transform = CoordTransform.from_crop_region(acfg["crop_region"], 300, 300)
    return MetricsCalculator(acfg, cfg, NODE_NAMES, transform), cfg


def _still_tracks(n_frames, n_tracks=1, at=(50.0, 50.0)):
    """Perfectly stationary animals — every frame is immobile."""
    tracks = np.zeros((n_frames, n_tracks, len(NODE_NAMES), 2))
    tracks[..., 0] = at[0]
    tracks[..., 1] = at[1]
    # Give the body an orientation so head/thorax are not coincident.
    tracks[:, :, 0, 0] += 6.0
    tracks[:, :, 1, 0] += 3.0
    return tracks


# ── Tracking gaps must not masquerade as behaviour ───────────────────────────

def test_undetected_frames_do_not_count_as_immobility():
    """Regression: undetected frames were filled with velocity 0 and
    freezing True, so the immobility metric became a dropout detector —
    an animal the tracker lost read as an animal holding perfectly still."""
    mc, _ = _calc()
    n = 500
    tracks = _still_tracks(n)
    tracks[100:300] = np.nan          # 40% dropout

    perframe = mc._perframe(tracks)
    gap = (perframe["frame"] >= 100) & (perframe["frame"] < 300)

    assert not perframe.loc[gap, "detected"].any()
    assert not perframe.loc[gap, "freezing"].any()
    assert perframe.loc[gap, "velocity_px_s"].isna().all()
    # The tracked half is genuinely still, and is still reported as such.
    assert perframe.loc[~gap, "freezing"].mean() > 0.9


def test_summary_reports_detection_coverage_not_row_count():
    """Regression: total_frames_detected counted template rows, so it was
    identical for a perfectly tracked animal and one lost half the time."""
    mc, _ = _calc()
    n = 400
    tracks = _still_tracks(n, n_tracks=2)
    tracks[:100, 1] = np.nan          # animal 1 loses 25%

    perframe, _, cumulative, summary, _, _ = mc.compute(tracks)
    by_id = summary.set_index("track_id")

    assert by_id.loc[0, "total_frames_detected"] == n
    assert by_id.loc[1, "total_frames_detected"] == n - 100
    assert by_id.loc[0, "detection_coverage"] == pytest.approx(1.0)
    assert by_id.loc[1, "detection_coverage"] == pytest.approx(0.75)
    assert by_id.loc[0, "total_frames"] == n


def test_zone_fraction_is_relative_to_tracked_time():
    """A gap must not read as time spent outside every zone."""
    mc, _ = _calc()
    n = 400
    tracks = _still_tracks(n, at=(150.0, 150.0))   # inside 'centre'
    tracks[:100] = np.nan

    _, _, _, summary, _, _ = mc.compute(tracks)
    # Tracked for 300 frames, all of them in the centre.
    assert summary.loc[0, "time_centre_frac"] == pytest.approx(1.0)
    assert summary.loc[0, "time_centre_s"] == pytest.approx(300 / FPS)


# ── Boundary containment and state chatter ───────────────────────────────────

def test_animal_on_a_zone_edge_is_inside_that_zone():
    """Regression: shapely ``contains`` excludes the boundary, so a
    wall-hugging animal — the standard open-field case — flickered in and
    out of its zone on every frame."""
    mc, _ = _calc()
    n = 200
    tracks = _still_tracks(n, at=(20.0, 150.0))    # exactly on the arena edge
    perframe = mc._perframe(tracks)
    assert (perframe["zone"] == "periphery").all()


def test_zone_debouncing_suppresses_boundary_chatter():
    """An animal oscillating across a zone edge must not register hundreds
    of entries. Ground truth here is 'one long stay', not 100 crossings."""
    mc, cfg = _calc()
    n = 400
    tracks = _still_tracks(n, at=(150.0, 150.0))
    # Flick one frame at a time just outside the centre zone.
    for f in range(0, n, 4):
        tracks[f, 0, :, 0] = 95.0

    _, _, _, summary, _, ztrans = mc.compute(tracks)
    assert summary.loc[0, "entries_centre"] <= 2
    n_transitions = int(ztrans["count"].sum()) if not ztrans.empty else 0
    assert n_transitions <= 2

    # And confirm the guard is load-bearing: with debouncing off, the same
    # data produces the flood of spurious entries this test exists to stop.
    cfg_off = json.loads(json.dumps(DEFAULTS))
    cfg_off["metrics"]["zone_min_dwell_s"] = 0.0
    mc_off, _ = _calc(cfg_off)
    _, _, _, summary_off, _, _ = mc_off.compute(tracks)
    assert summary_off.loc[0, "entries_centre"] > 50


def test_freeze_bouts_shorter_than_the_minimum_are_dropped():
    """A momentary pause is not a freezing bout.

    Without the minimum-duration filter a fast-moving animal accumulates
    dozens of 1-2 frame "bouts" whenever its speed dips past the threshold,
    which then reports as a high bout count with a ~0.08 s mean duration.
    """
    from sleap_pipeline.plots import runs

    n = 500
    rng = np.random.default_rng(0)
    # A moving animal, briefly parked for 12 frames (0.48 s) every 30 —
    # long enough to dip below the threshold, well short of the 1 s minimum.
    path = np.cumsum(rng.normal(0, 25, (n, 2)), axis=0) % 180 + 50
    for f in range(30, n, 30):
        path[f:f + 12] = path[f - 1]
    tracks = np.repeat(path[:, None, None, :], len(NODE_NAMES), axis=2)

    base = json.loads(json.dumps(DEFAULTS))
    base["metrics"]["freeze_vel_thresh"] = 40.0

    cfg_off = json.loads(json.dumps(base))
    cfg_off["metrics"]["freeze_min_duration_s"] = 0.0
    mc_off, _ = _calc(cfg_off)
    bouts_off = runs(mc_off._perframe(tracks)["freezing"].to_numpy(bool))
    min_f = int(base["metrics"]["freeze_min_duration_s"] * FPS)
    assert any(e - s < min_f for s, e in bouts_off), \
        "setup produced no short bouts, so the filter is not being exercised"

    mc, _ = _calc(base)
    bouts = runs(mc._perframe(tracks)["freezing"].to_numpy(bool))
    assert all((e - s) >= min_f for s, e in bouts)
    assert len(bouts) < len(bouts_off)


# ── Speed conditioning ───────────────────────────────────────────────────────

def test_speed_smoothing_suppresses_pose_jitter():
    """Pose jitter through a raw one-frame difference becomes hundreds of
    px/s of phantom velocity, which swamps any immobility threshold."""
    rng = np.random.default_rng(11)
    n = 600
    tracks = _still_tracks(n)
    tracks += rng.normal(0, 1.0, tracks.shape)     # 1 px of pose noise

    cfg = json.loads(json.dumps(DEFAULTS))
    cfg["metrics"]["speed_smooth_window_s"] = 0.25
    mc_smooth, _ = _calc(cfg)
    smooth = mc_smooth._perframe(tracks)["velocity_px_s"].to_numpy(float)

    cfg_raw = json.loads(json.dumps(DEFAULTS))
    cfg_raw["metrics"]["speed_smooth_window_s"] = 0.0
    mc_raw, _ = _calc(cfg_raw)
    raw = mc_raw._perframe(tracks)["velocity_px_s"].to_numpy(float)

    assert np.nanmedian(smooth) < np.nanmedian(raw) / 2


def test_turn_rate_is_signed_and_zero_when_not_moving():
    mc, _ = _calc()
    n = 300
    tracks = _still_tracks(n)
    perframe = mc._perframe(tracks)
    assert "turn_rate_deg_s" in perframe.columns
    # A stationary animal has no heading, so no turn rate is reported.
    assert perframe["turn_rate_deg_s"].abs().max() == pytest.approx(0.0)
    # The unsigned column is retained for backward compatibility.
    assert (perframe["angular_vel_deg_s"] >= 0).all()


def test_perframe_row_order_is_frame_major():
    """Downstream code reshapes these columns to (frames, tracks)."""
    mc, _ = _calc()
    tracks = _still_tracks(5, n_tracks=3)
    perframe = mc._perframe(tracks)
    assert perframe["frame"].tolist()[:6] == [0, 0, 0, 1, 1, 1]
    assert perframe["track_id"].tolist()[:6] == [0, 1, 2, 0, 1, 2]


def test_frame_offset_is_applied_to_frame_and_time():
    mc, _ = _calc()
    tracks = _still_tracks(10)
    perframe = mc._perframe(tracks, frame_offset=100)
    assert perframe["frame"].min() == 100
    assert perframe["time_sec"].min() == pytest.approx(100 / FPS)


# ── Cumulative distance ──────────────────────────────────────────────────────

def test_distance_accrues_only_over_detected_frames():
    mc, _ = _calc()
    n = 300
    tracks = _still_tracks(n)
    tracks[100:200] = np.nan
    _, _, cumulative, _, _, _ = mc.compute(tracks)
    # Still animal, so distance stays ~0 and the gap contributes no NaN.
    assert np.isfinite(cumulative["cum_distance_px"]).all()
