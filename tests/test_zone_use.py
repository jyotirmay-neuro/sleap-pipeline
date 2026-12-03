"""Zone and object use across conditions: the toolkit port of workflow 04 (cross_session.py)."""
import json

import numpy as np
import pandas as pd
import pytest

from sleap_pipeline import cross_session as cs

FPS = 10.0
# Target zone covers x 0..100 (stored [row, col] = [y, x]); dish at (50, 50), 20 px wide.
ZONE = {"name": "target", "coordinates": [[0, 0], [200, 0], [200, 100], [0, 100]]}
DISH = {"name": "target", "coordinates": [[40, 40], [60, 40], [60, 60], [40, 60]]}


def _positions(n, inside_frac):
    """One animal: the first inside_frac of frames at the dish, the rest outside the zone."""
    pos = np.zeros((n, 1, 2))
    k = int(n * inside_frac)
    pos[:k, 0] = [50, 50]
    pos[k:, 0] = [300, 50]
    return pos


def _session(name, cond, inside_frac, n=600, tracked=None):
    return cs.make_session(name, _positions(n, inside_frac), FPS, [ZONE], [DISH],
                           ["A1"], tracked, body_px=20.0, condition=cond)


def test_shares_and_ratio():
    m = cs.session_measures(_session("v1", "ctrl", 0.25))
    row = m.iloc[0]
    assert row["target_share"] == pytest.approx(0.25)
    assert row["neutral_share"] == pytest.approx(0.75)
    assert row["target_ratio"] == pytest.approx(0.25)
    assert row["interaction_share"] == pytest.approx(0.25)
    assert row["target_entries"] == 1
    assert np.isnan(row["neutral_zone_share"])


def test_tracked_only_values_differ_when_fill_carries_the_result():
    tracked = np.zeros((600, 1), bool)
    tracked[150:] = True                     # the time at the dish was all filled in
    row = cs.session_measures(_session("v1", "ctrl", 0.25, tracked=tracked)).iloc[0]
    assert row["target_share"] == pytest.approx(0.25)
    assert row["target_share_tracked"] == pytest.approx(0.0)
    assert row["tracked_share_of_frames"] == pytest.approx(0.75)


def test_a_zone_named_neutral_is_reported_apart():
    neutral = {"name": "Neutral", "coordinates": [[0, 250], [200, 250], [200, 400], [0, 400]]}
    s = cs.make_session("v", _positions(100, 0.5), FPS, [ZONE, neutral], [DISH], ["A1"])
    row = cs.session_measures(s).iloc[0]
    assert row["target"] == "target"
    assert row["neutral_zone_share"] == pytest.approx(0.5)


def test_cutoff_sensitivity_grows_with_the_circle():
    pos = np.zeros((3, 1, 2))
    pos[:, 0] = [[50, 50], [50, 65], [50, 75]]      # 0, 15 and 25 px from the dish centre
    s = cs.make_session("v", pos, FPS, [ZONE], [DISH], ["A1"], body_px=20.0)
    sens = cs.cutoff_sensitivity(s).set_index("circle_diameters_of_object")
    assert list(sens["interaction_share"]) == pytest.approx([1 / 3, 2 / 3, 1.0])
    assert sens.loc[2.0, "radius_px"] == pytest.approx(20.0)


def test_rolling_and_slopes():
    roll = cs.rolling_windows(_session("v", "c", 0.5, n=6000),
                              {"window_min": 2.0, "step_min": 1.0})
    assert len(roll) == 9
    slopes = cs.learning_slopes(roll)
    assert slopes["target_share_per_hour"].iloc[0] < 0     # leaves the zone over time


def test_compare_groups_finds_the_difference():
    sessions = ([_session(f"c{i}", "ctrl", 0.2 + 0.01 * i) for i in range(5)]
                + [_session(f"d{i}", "drug", 0.7 + 0.01 * i) for i in range(5)])
    measures = pd.concat([cs.session_measures(s) for s in sessions])
    rolling = pd.concat([cs.rolling_windows(s, {"window_min": 0.5}) for s in sessions])
    stats = cs.compare_groups(measures, rolling, [("ctrl", "drug")])
    row = stats[stats["metric"] == "target_share"].iloc[0]
    assert row["p_two_sided"] < 0.05
    assert row["rank_biserial"] == pytest.approx(-1.0)
    assert row["ci95_high"] < 0


def test_block_bootstrap_and_mann_whitney_edge_cases():
    assert np.isnan(cs.mann_whitney([1.0], [2.0, 3.0])[1])
    assert np.isnan(cs.block_bootstrap_ci([], [1.0])[0])
    assert np.isnan(cs.theil_sen_slope([1, 2], [1, 2]))


def test_analyzer_end_to_end(tmp_path):
    from sleap_pipeline.experiment import Experiment
    from sleap_pipeline.experiment_analyzer import ExperimentAnalyzer
    from sleap_pipeline.expansion import save_position_source
    from sleap_pipeline.io_utils import numpy_to_labels, save_slp

    exp = Experiment.create(tmp_path / "exp", name="t", conditions=["ctrl", "drug"])
    src = tmp_path / "src"
    src.mkdir()
    rng = np.random.default_rng(0)
    for cond, frac in (("ctrl", 0.2), ("drug", 0.8)):
        for rep in (1, 2):
            vid = exp.add_video(src, cond, rep)
            vid_id = vid["id"] if isinstance(vid, dict) else vid
            vdir = exp.get_video_dir(vid_id)
            (vdir / "data").mkdir(parents=True, exist_ok=True)
            n = 400
            tracks = np.zeros((n, 2, 3, 2), np.float32)
            for a in range(2):
                centre = _positions(n, frac)[:, 0] + rng.normal(0, 1, (n, 2))
                for k in range(3):
                    tracks[:, a, k] = centre + [(1 - k) * 10, 0]
            save_slp(numpy_to_labels(tracks, ["c1", "c2", "c3"], track_names=["A1", "A2"]),
                     vdir / "data" / "full_length_tracks.slp")
            save_position_source(vdir, np.ones((n, 2), np.uint8))
            (vdir / "analysis_config.json").write_text(json.dumps(
                {"fps": FPS, "zones": [ZONE], "objects": [DISH]}))

    written = ExperimentAnalyzer(exp).run_zone_use()
    measures = pd.read_csv(written["per_animal_measures"])
    assert len(measures) == 8
    assert set(measures["condition"]) == {"ctrl", "drug"}
    stats = pd.read_csv(written["group_stats"])
    assert {"ctrl", "drug"} == {stats["condition_a"].iloc[0], stats["condition_b"].iloc[0]}
    assert "Mann-Whitney" in written["methods"].read_text()
