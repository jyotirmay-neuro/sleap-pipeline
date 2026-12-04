"""The linking search scores each setting by the manual work it would leave."""
import copy

import numpy as np
import pandas as pd
import pytest

from sleap_pipeline import tuning

NODES = ["c1", "c2", "c3"]


def _cfg():
    from sleap_pipeline.config import DEFAULTS
    cfg = copy.deepcopy(DEFAULTS)
    cfg["tracking"]["max_real_animals"] = 2
    cfg["tracking"]["part_distances"] = [["c1", "c2", 10.0], ["c2", "c3", 10.0]]
    return cfg


def _body(t, x0, y0, vx):
    out = np.zeros((len(t), 3, 2), np.float32)
    for k in range(3):
        out[:, k, 0] = x0 + vx * t + (1 - k) * 10
        out[:, k, 1] = y0
    return out


def _fragmented(n=200, gap=(90, 120)):
    """Two animals; each loses detection for 30 frames and comes back in a new slot."""
    t = np.arange(n, dtype=np.float32)
    tracks = np.full((n, 4, 3, 2), np.nan, np.float32)
    first, second = slice(0, gap[0]), slice(gap[1], n)
    tracks[first, 0] = _body(t[first], 100, 100, 0.5)
    tracks[first, 1] = _body(t[first], 100, 300, 0.5)
    tracks[second, 2] = _body(t[second], 100, 100, 0.5)
    tracks[second, 3] = _body(t[second], 100, 300, 0.5)
    return tracks


def test_apply_plan_moves_values_into_linked_slots():
    values = np.arange(6, dtype=float).reshape(2, 3)          # (frames, sources)
    plan = np.array([[2, -1], [0, 1]])
    out = tuning._apply_plan(values, plan, np.nan)
    np.testing.assert_array_equal(out[0], [2.0, np.nan])
    np.testing.assert_array_equal(out[1], [3.0, 4.0])


def test_score_counts_joins_jumps_duplicates_and_losses():
    report = pd.DataFrame({"pieces": [2, 1], "jumps_over_2_bodies": [1, 0],
                           "duplicate_frames": [10, 0], "frames_placed": [80, 100]})
    weights = {"jump": 5.0, "duplicate_sec": 1.0, "lost_sec": 0.5}
    score = tuning.score_report(report, packed_joins=3, placed_before=200, fps=10.0,
                                weights=weights)
    assert score["packed_joins"] == 3 and score["jumps"] == 1
    assert score["duplicate_sec"] == pytest.approx(1.0)
    assert score["lost_sec"] == pytest.approx(2.0)
    assert score["cost"] == pytest.approx(3 + 5 + 1 + 1)


def test_a_gap_longer_than_max_stitch_gap_costs_more():
    problem = tuning.LinkingProblem(_fragmented(), NODES, _cfg(), fps=10.0)
    base = {"stitch_dist_thresh": 100.0, "heading_weight": 0.3, "no_link_cost": 150.0}
    bridged = problem.evaluate({**base, "max_stitch_gap": 60})
    broken = problem.evaluate({**base, "max_stitch_gap": 10})
    assert bridged["packed_joins"] == 0          # both gaps linked with confidence
    assert broken["packed_joins"] == 2           # each animal's return joined by guess
    assert broken["cost"] > bridged["cost"]


def test_search_starts_from_the_current_config_and_leaves_it_alone():
    pytest.importorskip("optuna")
    cfg = _cfg()
    before = copy.deepcopy(cfg["stitching"])
    problem = tuning.LinkingProblem(_fragmented(), NODES, cfg, fps=10.0)
    table = tuning.tune_linking(problem, {"trials": 8})
    assert len(table) == 8
    assert table["is_current_config"].sum() == 1
    assert table["cost"].is_monotonic_increasing
    assert set(tuning.PARAMS) <= set(table.columns)
    assert cfg["stitching"] == before


@pytest.mark.parametrize("count", [1, 3])
def test_baseline_preserves_settings_outside_search(count):
    pytest.importorskip("optuna")
    cfg = _cfg()
    cfg["stitching"]["stitch_dist_thresh"] = 900.0
    problem = tuning.LinkingProblem(_fragmented(), NODES, cfg, fps=10.0)
    expected = problem.evaluate(cfg["stitching"])
    table = tuning.tune_linking(problem, {"trials": count})
    baseline = table.loc[table.is_current_config].iloc[0]
    assert len(table) == count
    assert baseline.stitch_dist_thresh == 900.0
    assert baseline.cost == pytest.approx(expected["cost"])
    assert table.loc[~table.is_current_config, "stitch_dist_thresh"].le(300).all()
