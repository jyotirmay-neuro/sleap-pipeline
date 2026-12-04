"""Leader/follower measures on pairs whose answer is known in advance."""
import numpy as np
import pytest

from sleap_pipeline import coupling as cp

FPS = 10.0
LAG = 10                    # B walks A's path 10 frames (1 s) behind


def _leader(n=600, seed=0):
    """A walk that keeps moving right (3 px/frame) with a random sideways wobble."""
    rng = np.random.default_rng(seed)
    steps = np.column_stack([3.0 + rng.normal(0, 1, n), rng.normal(0, 2, n)])
    return np.cumsum(steps, axis=0)


def _pair(n=600):
    a = _leader(n)
    b = np.full_like(a, np.nan)
    b[LAG:] = a[:-LAG]
    return np.stack([a, b], axis=1)            # (frames, animals, 2)


def test_follower_on_the_leaders_path_is_found_with_its_lag():
    table = cp.pair_coupling(_pair(), FPS, ["A1", "A2"])
    ab = table[(table.leader == "A1") & (table.follower == "A2")].iloc[0]
    ba = table[(table.leader == "A2") & (table.follower == "A1")].iloc[0]

    assert ab["trail_share"] > 0.95
    assert ab["best_trail_lag_s"] == pytest.approx(LAG / FPS)
    assert ab["velocity_lag_s"] == pytest.approx(LAG / FPS)
    assert ab["velocity_xcorr"] > 0.95
    # The reverse direction: A is never where B was, and B's motion trails A's.
    assert ba["trail_share"] < 0.05
    assert ba["velocity_lag_s"] == pytest.approx(-LAG / FPS)


def test_walking_side_by_side_is_proximity_not_following():
    a = _leader()
    pos = np.stack([a, a + (0.0, 5.0)], axis=1)          # always 5 px apart
    row = cp.pair_coupling(pos, FPS)
    assert (row["trail_share"] == 0).all()
    assert row["best_trail_lag_s"].isna().all()
    # Moving together is still perfectly correlated, at lag 0.
    assert (row["velocity_lag_s"] == 0).all()


def test_untracked_frames_are_left_out():
    pos = _pair()
    tracked = np.ones(pos.shape[:2], dtype=bool)
    tracked[:, 1] = False
    tracked[:40, 1] = True                    # too few frames for the pair
    table = cp.pair_coupling(pos, FPS, tracked=tracked)
    assert table["trail_share"].isna().all()
    assert (table["frames_used"] < cp.DEFAULTS["min_frames"]).all()


def test_speed_series_has_no_gaps():
    pos = _pair()
    tracked = np.ones(pos.shape[:2], dtype=bool)
    tracked[100:120, 0] = False
    series = cp.speed_series(pos, FPS, tracked)
    assert series.shape == (2, pos.shape[0])
    assert np.isfinite(series).all()


def test_directed_summary_keeps_only_matching_statistics():
    import pandas as pd
    long = pd.DataFrame({"spi": ["te_kraskov", "cov_EmpiricalCovariance", "gc_gaussian"],
                         "source": ["A1"] * 3, "target": ["A2"] * 3, "value": [1.0, 2.0, 3.0]})
    assert list(cp.directed_summary(long)["spi"]) == ["te_kraskov", "gc_gaussian"]


def test_without_pyspi_the_built_in_measures_still_come_back(monkeypatch):
    monkeypatch.setattr(cp, "pyspi_available", lambda: False)
    out = cp.session_coupling(_pair(), FPS, ["A1", "A2"], use_pyspi=True)
    assert set(out) == {"pairs"}


def test_pyspi_table_is_long_form():
    pytest.importorskip("pyspi")
    series = cp.speed_series(_pair(300), FPS)
    table = cp.pyspi_table(series, ["A1", "A2"], config="fast")
    assert {"spi", "source", "target", "value"} <= set(table.columns)
    assert set(zip(table.source, table.target)) == {("A1", "A2"), ("A2", "A1")}


def test_time_shift_controls_break_known_following():
    positions = _pair(1000)
    actual = cp.pair_coupling(positions, FPS)
    actual_r = actual.iloc[0]["velocity_xcorr"]
    null = []
    for shift in (150, 300, 450, 600):
        shifted = positions.copy()
        shifted[:, 1] = np.roll(shifted[:, 1], shift, axis=0)
        null.append(cp.pair_coupling(shifted, FPS).iloc[0]["velocity_xcorr"])
    assert actual_r > .99
    assert max(null) < .3


def test_pyspi_directed_orientation(tmp_path):
    pytest.importorskip("pyspi")
    config = tmp_path / "directed.yaml"
    config.write_text(
        ".statistics.var:\n  ConditionalGrangerCausality:\n"
        "    configs:\n      - order: 1\n", encoding="utf-8")
    rng = np.random.default_rng(321)
    source = rng.normal(size=1000)
    target = np.zeros(1000)
    target[1:] = 1.5 * source[:-1] + rng.normal(scale=.2, size=999)
    table = cp.pyspi_table(np.stack([source, target]), ["leader", "follower"],
                           config=str(config), n_jobs=1)
    forward = table[(table.source == "leader") & (table.target == "follower")].value.iloc[0]
    reverse = table[(table.source == "follower") & (table.target == "leader")].value.iloc[0]
    assert np.isfinite(forward) and np.isfinite(reverse)
    assert forward > reverse + 1
    assert len(cp.directed_summary(table)) == 2
