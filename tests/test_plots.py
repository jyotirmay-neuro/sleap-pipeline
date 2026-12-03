"""Tests for the figure layer and its helpers.

The figure-set test is deliberately end-to-end: it drives real metric output
through ``PlotGenerator`` and asserts that every figure was written.  Each
figure is wrapped in its own try/except inside ``generate_all``, so a broken
figure logs and returns rather than raising — a test that only checked "no
exception" would pass while producing nothing.
"""
import json

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
import pytest

from sleap_pipeline import palette as P
from sleap_pipeline.config import DEFAULTS
from sleap_pipeline.coord_transform import CoordTransform
from sleap_pipeline.metrics import MetricsCalculator
from sleap_pipeline.plots import (
    PlotGenerator,
    PlotStyle,
    envelope,
    nice_tick_step,
    render_session_figures,
    runs,
    survival,
)
from sleap_pipeline.utils import make_output_dirs

NODE_NAMES = ["nose", "head", "thorax", "abdomen", "tail"]
FPS = 25.0


# ── Helpers ──────────────────────────────────────────────────────────────────

def test_runs_finds_true_ranges():
    mask = np.array([0, 1, 1, 0, 0, 1, 0], dtype=bool)
    assert runs(mask) == [(1, 3), (5, 6)]


def test_runs_handles_edges_and_empty():
    assert runs(np.array([], dtype=bool)) == []
    assert runs(np.ones(3, dtype=bool)) == [(0, 3)]
    assert runs(np.zeros(3, dtype=bool)) == []


@pytest.mark.parametrize("span,expected_max_ticks", [
    (0.5, 6), (8.0, 6), (60.0, 6), (240.0, 6),
])
def test_nice_tick_step_targets_a_readable_tick_count(span,
                                                      expected_max_ticks):
    """The old fixed 10/30/60 ladder put one tick on any sub-10-minute session."""
    step = nice_tick_step(span)
    assert step > 0
    assert span / step <= expected_max_ticks


def test_nice_tick_step_short_session_gets_several_ticks():
    assert nice_tick_step(8.0) <= 2.0


def test_envelope_preserves_extremes():
    """Decimation would drop the spike; the envelope must keep it."""
    t = np.linspace(0, 10, 5000)
    v = np.zeros_like(t)
    v[1234] = 999.0
    tc, lo, hi, md = envelope(t, v, n_cols=100)
    assert len(tc) == 100
    assert np.nanmax(hi) == pytest.approx(999.0)
    assert np.nanmin(lo) == pytest.approx(0.0)


def test_envelope_passes_short_series_through():
    t = np.arange(10.0)
    v = np.arange(10.0)
    tc, lo, hi, md = envelope(t, v, n_cols=100)
    assert np.array_equal(tc, t)
    assert np.array_equal(hi, v)


def test_survival_is_monotone_decreasing():
    d, s = survival(np.array([1.0, 2.0, 2.0, 5.0, 10.0]))
    assert np.all(np.diff(s) <= 0)
    assert s[0] == pytest.approx(1.0)


def test_survival_drops_nonpositive_and_nan():
    d, s = survival(np.array([np.nan, 0.0, -1.0, 3.0]))
    assert d.tolist() == [3.0]


# ── Palette ──────────────────────────────────────────────────────────────────

def test_track_colour_prefers_configured_palette():
    assert P.track_colour(0, ["#123456"]) == "#123456"
    assert P.track_colour(0, None) == P.TRACK_COLOURS[0]
    assert P.track_colour(0, []) == P.TRACK_COLOURS[0]


def test_track_colour_wraps_past_palette_end():
    n = len(P.TRACK_COLOURS)
    assert P.track_colour(n, None) == P.TRACK_COLOURS[0]


def test_default_track_palette_avoids_red_beside_green():
    """Regression: the previous default put #e6194b next to #3cb44b.

    That pair measures deuteranopic Delta E 7.2 — below the CVD floor — so in a
    two-animal experiment the two most-compared series were indistinguishable
    to a substantial share of readers.
    """
    cfg_tracks = DEFAULTS["colours"]["tracks"]
    assert cfg_tracks[:2] == ["#2a78d6", "#eb6834"]
    assert "#e6194b" not in cfg_tracks[:3]
    assert cfg_tracks == P.TRACK_COLOURS


def test_zone_colours_are_neutral_chrome():
    """Zone outlines must not compete with track identity or a heatmap ramp."""
    from matplotlib.colors import to_rgb
    for hexval in DEFAULTS["colours"]["zones"]:
        r, g, b = to_rgb(hexval)
        assert max(r, g, b) - min(r, g, b) < 0.05, f"{hexval} is not grey"


# ── PlotStyle ────────────────────────────────────────────────────────────────

def test_plot_style_reads_config_and_ignores_unknown_keys():
    style = PlotStyle.from_config(
        {"plot_style": {"dpi": 72, "not_a_field": 1}})
    assert style.dpi == 72


# ── End-to-end figure set ────────────────────────────────────────────────────

def _session(tmp_path, n_frames=900, n_tracks=2, dropout=True):
    """Build a small analysed session on disk and return its pieces."""
    rng = np.random.default_rng(3)
    acfg = {
        "fps": FPS,
        "zones": [
            {"name": "centre", "coordinates": [[80, 80], [80, 220],
                                               [220, 220], [220, 80]]},
            {"name": "periphery", "coordinates": [[20, 20], [20, 280],
                                                  [280, 280], [280, 20]]},
        ],
        "objects": [
            {"name": "shelter", "coordinates": [[40, 40], [40, 70],
                                                [70, 70], [70, 40]]},
        ],
        "crop_region": {"x0": 0, "y0": 0, "x1": 300, "y1": 300},
        "image_size": {"width": 300, "height": 300},
    }
    tracks = np.empty((n_frames, n_tracks, len(NODE_NAMES), 2))
    for t in range(n_tracks):
        # A slow drift plus noise, kept inside the arena.
        path = np.cumsum(rng.normal(0, 2.2, (n_frames, 2)), axis=0)
        path = np.clip(path + [150 + 40 * t, 150], 30, 270)
        for k in range(len(NODE_NAMES)):
            tracks[:, t, k] = path + rng.normal(0, 0.8, path.shape) + k
    if dropout:
        tracks[100:160, -1] = np.nan
        tracks[400:430, -1] = np.nan

    cfg = json.loads(json.dumps(DEFAULTS))
    cfg["metrics"]["freeze_vel_thresh"] = 20.0
    transform = CoordTransform.from_crop_region(acfg["crop_region"], 300, 300)
    mc = MetricsCalculator(acfg, cfg, NODE_NAMES, transform)
    frames = mc.compute(tracks)
    return tracks, acfg, cfg, transform, frames


def test_generate_all_writes_every_figure(tmp_path):
    tracks, acfg, cfg, transform, frames = _session(tmp_path)
    perframe, rolling, cumulative, summary, interanimal, ztrans = frames
    dirs = make_output_dirs(tmp_path)

    gen = PlotGenerator(dirs, acfg, cfg, NODE_NAMES, FPS, transform,
                        arena_frame=None)
    failures = gen.generate_all(tracks, perframe, interanimal, rolling,
                                cumulative, zone_trans_df=ztrans)

    assert failures == [], f"figures failed: {failures}"
    written = {p.name for p in (tmp_path / "plots").glob("**/*.png")}
    for expected in [
        "tracking_qc.png", "spatial_overview.png", "occupancy.png",
        "occupancy_enrichment.png", "speed_timeseries.png",
        "speed_distribution.png", "bout_dynamics.png", "time_blocks.png",
        "ethogram.png", "cumulative.png", "social_overview.png",
    ]:
        assert expected in written, f"{expected} not written (have {written})"


def test_rolling_and_cumulative_output_dirs_exist(tmp_path):
    """Regression: plots.py wrote to dirs['rolling'] / dirs['cumulative'],
    which make_output_dirs never created, so those figures raised KeyError
    and were swallowed by the per-figure except."""
    dirs = make_output_dirs(tmp_path)
    assert "rolling" in dirs and dirs["rolling"].exists()
    assert "cumulative" in dirs and dirs["cumulative"].exists()


def test_generate_all_survives_a_single_track(tmp_path):
    """No pairs, so the social figure is skipped rather than crashing."""
    tracks, acfg, cfg, transform, frames = _session(
        tmp_path, n_tracks=1, dropout=False)
    perframe, rolling, cumulative, summary, interanimal, ztrans = frames
    dirs = make_output_dirs(tmp_path)
    gen = PlotGenerator(dirs, acfg, cfg, NODE_NAMES, FPS, transform, None)
    failures = gen.generate_all(tracks, perframe, interanimal, rolling,
                                cumulative, zone_trans_df=ztrans)
    assert failures == []
    assert (tmp_path / "plots" / "tracking_qc.png").exists()


def test_generate_all_handles_empty_metrics(tmp_path):
    _, acfg, cfg, transform, _ = _session(tmp_path)
    dirs = make_output_dirs(tmp_path)
    gen = PlotGenerator(dirs, acfg, cfg, NODE_NAMES, FPS, transform, None)
    tracks = np.full((10, 1, len(NODE_NAMES), 2), np.nan)
    failures = gen.generate_all(tracks, pd.DataFrame())
    assert failures == []


def test_px_per_mm_switches_units():
    cfg = json.loads(json.dumps(DEFAULTS))
    cfg["metrics"]["px_per_mm"] = 4.0
    acfg = {"fps": FPS, "zones": [], "objects": []}
    transform = CoordTransform(no_crop=True, img_w=100, img_h=100)
    gen = PlotGenerator({"plots": None}, acfg, cfg, NODE_NAMES, FPS,
                        transform, None)
    assert gen._dist_unit == "mm"
    assert gen._speed_unit == "mm/s"
    assert gen._dist(40.0) == pytest.approx(10.0)


def test_units_default_to_pixels():
    acfg = {"fps": FPS, "zones": [], "objects": []}
    transform = CoordTransform(no_crop=True, img_w=100, img_h=100)
    gen = PlotGenerator({"plots": None}, acfg, DEFAULTS, NODE_NAMES, FPS,
                        transform, None)
    assert gen._dist_unit == "px"
    assert gen._dist(40.0) == 40.0


# ── Session entry point ──────────────────────────────────────────────────────

def test_render_session_figures_without_analysis_returns_empty(tmp_path):
    assert render_session_figures(tmp_path, DEFAULTS) == []


# ── CSV round-trip ───────────────────────────────────────────────────────────

def test_read_metrics_csv_preserves_the_none_zone_sentinel(tmp_path):
    """Regression: pandas lists "None" among its default NA strings, so a
    plain read_csv turned the "in no defined zone" sentinel into NaN. Every
    downstream ``zone == "None"`` comparison then silently failed, and the
    ethogram crashed sorting a mixed float/str array."""
    from sleap_pipeline.io_utils import read_metrics_csv

    p = tmp_path / "metrics_perframe.csv"
    pd.DataFrame({
        "frame": [0, 1, 2],
        "zone": ["None", "centre", "None"],
    }).to_csv(p, index=False)

    assert pd.read_csv(p)["zone"].isna().any(), "premise no longer holds"

    df = read_metrics_csv(p)
    assert df["zone"].tolist() == ["None", "centre", "None"]
    assert not df["zone"].isna().any()


def test_read_metrics_csv_restores_every_label_column(tmp_path):
    from sleap_pipeline.io_utils import read_metrics_csv

    p = tmp_path / "zone_transitions.csv"
    pd.DataFrame({
        "track_id": [0, 1],
        "from_zone": ["None", "centre"],
        "to_zone": ["centre", "None"],
        "starting_zone": ["None", "None"],
    }).to_csv(p, index=False)

    df = read_metrics_csv(p)
    for col in ("from_zone", "to_zone", "starting_zone"):
        assert not df[col].isna().any(), col


def test_read_metrics_csv_leaves_numeric_nan_alone(tmp_path):
    from sleap_pipeline.io_utils import read_metrics_csv

    p = tmp_path / "m.csv"
    p.write_text("frame,velocity_px_s\n0,\n1,3.5\n")
    df = read_metrics_csv(p)
    assert np.isnan(df["velocity_px_s"].iloc[0])
    assert df["velocity_px_s"].iloc[1] == pytest.approx(3.5)
