"""04_cross_session.py measures sessions that are then compared with each other.

The numbers go into a talk and into group statistics, so every measure is checked
here against a session whose answer is known in advance: animals parked at fixed
places for a fixed share of the frames, a dish of known size, a known time course.
"""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

WF = Path(__file__).resolve().parent.parent / "workflow_scripts"
FPS = 10.0
N_FRAMES = 1200                       # two minutes at 10 fps

# Target zone: the square 0..100 on both axes. The dish: a 20 px square at its
# centre, so its diameter is 20 and the reported circle (2x the diameter across)
# has a radius of 20 px around (50, 50).
TARGET_XY = np.array([[0, 0], [100, 0], [100, 100], [0, 100]], dtype=float)
DISH_XY = np.array([[40, 40], [60, 40], [60, 60], [40, 60]], dtype=float)
NEUTRAL_XY = np.array([[250, 250], [350, 250], [350, 350], [250, 350]], dtype=float)


def _load(name, filename):
    pytest.importorskip("h5py")
    pytest.importorskip("matplotlib")
    spec = importlib.util.spec_from_file_location(name, WF / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def cross():
    return _load("wf_cross_session", "04_cross_session.py")


@pytest.fixture(scope="module")
def post():
    pytest.importorskip("cv2")
    return _load("wf_post_for_cross", "03_post_processing.py")


def _session(neutral_zone=False):
    """Two animals whose every share is known.

    A1 sits on the dish for the first 300 frames, then in the open arena at
    (300, 300) for the other 900: a quarter in the target zone and at the dish.
    A2 sits inside the zone 25 px from the dish centre the whole time, so it is
    in the zone but outside the reported circle (radius 20) and inside the 3x one
    (radius 30); its first 100 frames have no position. Only A1's first 600
    frames were tracked.
    """
    positions = np.empty((N_FRAMES, 2, 2), dtype=np.float32)
    positions[:300, 0] = (50, 50)
    positions[300:, 0] = (300, 300)
    positions[:, 1] = (75, 50)
    positions[:100, 1] = np.nan
    placed = ~np.isnan(positions[:, :, 0])
    tracked = np.ones((N_FRAMES, 2), dtype=bool)
    tracked[600:, 0] = False
    zones = [{"name": "Target", "xy": TARGET_XY}]
    if neutral_zone:
        zones.append({"name": "Neutral", "xy": NEUTRAL_XY})
    return dict(name="synthetic", path=Path("."), positions=positions,
                support=np.full((N_FRAMES, 2), 5, dtype=np.int8), placed=placed,
                tracked=tracked, fps=FPS, zones=zones,
                objects=[{"name": "Target", "xy": DISH_XY}],
                track_names=["A1", "A2"], body_px=60.0, n_frames=N_FRAMES, n_animals=2)


def _row(measures, track):
    return measures[measures["track"] == track].iloc[0]


def test_zone_and_dish_shares_come_out_as_laid_out(cross):
    measures = cross.session_measures(_session())
    a1, a2 = _row(measures, "A1"), _row(measures, "A2")

    assert a1["target_share"] == pytest.approx(0.25)
    assert a1["neutral_share"] == pytest.approx(0.75)
    assert a1["target_ratio"] == pytest.approx(0.25)
    assert a1["interaction_share"] == pytest.approx(0.25)
    assert a1["target_min"] == pytest.approx(300 / FPS / 60)

    # A2's missing frames are left out of its shares rather than counted as away.
    assert a2["target_share"] == pytest.approx(1.0)
    assert a2["neutral_share"] == pytest.approx(0.0)
    assert a2["interaction_share"] == pytest.approx(0.0)


def test_tracked_only_columns_count_only_tracked_frames(cross):
    a1 = _row(cross.session_measures(_session()), "A1")
    # Tracked frames 0..599: 300 at the dish, 300 in the open.
    assert a1["target_share_tracked"] == pytest.approx(0.5)
    assert a1["interaction_share_tracked"] == pytest.approx(0.5)
    assert a1["tracked_share_of_frames"] == pytest.approx(0.5)


def test_the_dish_circle_is_twice_its_diameter_across(cross):
    assert cross.object_diameter(DISH_XY) == pytest.approx(20.0)
    centre = DISH_XY.mean(axis=0)
    radius = cross.REPORTED_DIAMETER * cross.object_diameter(DISH_XY) / 2
    near = np.array([[centre + (radius - 0.1, 0.0), centre + (radius + 0.1, 0.0)]])
    assert list(cross.within_circle(near, centre, radius)[0]) == [True, False]


def test_cutoff_table_shows_the_share_at_every_circle_width(cross):
    table = cross.cutoff_sensitivity(_session())
    a2 = table[table["track"] == "A2"].set_index("circle_diameters_of_object")
    assert a2.loc[1.0, "radius_px"] == pytest.approx(10.0)
    assert a2.loc[2.0, "radius_px"] == pytest.approx(20.0)
    assert a2.loc[2.0, "radius_body_lengths"] == pytest.approx(20.0 / 60.0)
    assert a2.loc[1.0, "interaction_share"] == pytest.approx(0.0)
    assert a2.loc[2.0, "interaction_share"] == pytest.approx(0.0)
    assert a2.loc[3.0, "interaction_share"] == pytest.approx(1.0)     # 25 px < 30 px


def test_a_marked_neutral_zone_is_reported_beside_the_complement(cross):
    a1 = _row(cross.session_measures(_session(neutral_zone=True)), "A1")
    assert a1["neutral_zone_share"] == pytest.approx(0.75)    # (300, 300) is in it
    # Neutral itself still means "outside every target zone", as in every session.
    assert a1["neutral_share"] == pytest.approx(0.75)
    assert set(cross.session_measures(_session(neutral_zone=True))["target"]) == {"Target"}


def test_bouts_only_count_runs_long_enough(cross):
    mask = np.zeros(100, dtype=bool)
    mask[0:3] = True            # 0.3 s: too short
    mask[10:20] = True          # 1.0 s
    mask[30:31] = True          # 0.1 s: too short
    count, mean_sec = cross.bouts(mask, FPS, min_sec=0.5)
    assert (count, mean_sec) == (1, pytest.approx(1.0))


def test_rolling_windows_follow_the_time_course(cross):
    rolling = cross.rolling_windows(_session(), window_min=1.0, step_min=0.5)
    a1 = rolling[rolling["track"] == "A1"].sort_values("window_start_min")
    assert list(a1["window_start_min"]) == pytest.approx([0.0, 0.5, 1.0])
    # A1 is at the dish for the first 300 frames (0.5 min) only.
    assert list(a1["target_share"]) == pytest.approx([0.5, 0.0, 0.0])
    assert list(a1["interaction_share"]) == pytest.approx([0.5, 0.0, 0.0])
    assert list(a1["window_mid_min"]) == pytest.approx([0.5, 1.0, 1.5])


def test_group_comparison_keeps_each_dish_to_itself(cross):
    import pandas as pd

    measures = pd.DataFrame({
        "session": ["s1"] * 4 + ["s2"] * 4,
        "track": ["A1", "A2"] * 4,
        "target": ["Target", "Target", "Control", "Control"] * 2,
        "target_share": [0.9, 0.8, 0.1, 0.2, 0.3, 0.2, 0.9, 0.8],
    })
    rolling = measures.assign(window_mid_min=1.0)
    stats = cross.compare_groups(measures, rolling, {"a": ["s1"], "b": ["s2"]},
                                 ["target_share"], target="Target")
    row = stats.iloc[0]
    assert (row["n_animals_a"], row["n_animals_b"]) == (2, 2)
    assert row["median_a"] == pytest.approx(0.85)
    assert row["median_b"] == pytest.approx(0.25)


def test_bootstrap_interval_holds_a_constant_difference(cross):
    diff, low, high = cross.block_bootstrap_ci(np.full(40, 0.6), np.full(30, 0.2))
    assert (diff, low, high) == (pytest.approx(0.4), pytest.approx(0.4), pytest.approx(0.4))


def test_learning_slope_is_per_hour(cross):
    minutes = np.arange(0, 60, 1.0)
    assert cross.theil_sen_slope(minutes, 0.001 * minutes) == pytest.approx(0.06)


def test_groups_keep_only_sessions_that_exist(cross):
    groups = cross.build_groups(["pre_blocked", "post_open", "full_open"])
    assert groups["blocked->open (recording) [pre_blocked, post_open]"] == ["pre_blocked", "post_open"]
    assert "full open [full_open]" in groups
    assert not any(label.startswith("open->blocked") for label in groups)


def test_a_session_is_read_from_its_files_with_zones_in_yx_order(cross, post, tmp_path):
    """load_session reads 03's h5 and 01's config, where outlines are stored [y, x]."""
    nodes = ["c1", "c2", "c3", "c4", "c5"]
    tracks = np.empty((50, 1, 5, 2), dtype=np.float32)
    for f in range(50):
        for n in range(5):
            tracks[f, 0, n] = (200.0 + 15.0 * n + f, 120.0)     # a straight body, moving right
    source = np.full((50, 1), post.TRACKED, dtype=np.uint8)
    source[25:] = post.HELD
    post.save_h5(tmp_path / "full_length_tracks.h5", tracks, nodes, ["A1"], source)
    yx = lambda xy: [[float(y), float(x)] for x, y in xy]     # noqa: E731
    (tmp_path / "analysis_config.json").write_text(json.dumps({
        "fps": FPS,
        "zones": [{"name": "Target", "coordinates": yx([[0, 0], [400, 0], [400, 300], [0, 300]])}],
        "objects": [{"name": "Target", "coordinates": yx(DISH_XY)}],
    }))

    session = cross.load_session("s", tmp_path, post, {"anchor_node": "c3"})

    np.testing.assert_allclose(session["positions"][:, 0], tracks[:, 0, 2], atol=1e-3)
    np.testing.assert_allclose(session["zones"][0]["xy"][2], [400, 300])
    assert session["track_names"] == ["A1"]
    assert session["tracked"][:, 0].sum() == 25
    assert session["body_px"] == pytest.approx(60.0)
    assert _row(cross.session_measures(session), "A1")["target_share"] == pytest.approx(1.0)
