"""Body placement, anchor resolution and the linker built on them."""
import numpy as np
import pytest

from sleap_pipeline.body import (
    animal_names, body_pose, body_positions, expected_distances,
    resolve_anchor, track_quality_report,
)
from sleap_pipeline.stitcher import GlobalStitcher

NODES = ["c1", "c2", "c3", "c4", "c5"]
LINK = 10.0


def _cfg(**tracking):
    t = {"max_real_animals": 2,
         "part_distances": [[NODES[i], NODES[i + 1], LINK] for i in range(4)]}
    t.update(tracking)
    return {"tracking": t,
            "stitching": {"max_stitch_gap": 30, "stitch_dist_thresh": 60.0,
                          "heading_weight": 0.5, "no_link_cost": 80.0}}


def _animal(n_frames, start, velocity, facing=(1.0, 0.0)):
    """A straight 5-part body, c1 at the front, moving at constant velocity."""
    facing = np.asarray(facing, float) / np.linalg.norm(facing)
    centre = np.asarray(start, float) + np.arange(n_frames)[:, None] * np.asarray(velocity, float)
    offsets = np.array([(2 - k) * LINK for k in range(5)])          # c1 +20 .. c5 -20
    return centre[:, None, :] + offsets[None, :, None] * facing[None, None, :]


# ── anchor ──

def test_anchor_prefers_config_then_thorax_then_middle():
    assert resolve_anchor(NODES, _cfg(anchor_node="c2")) == 1
    assert resolve_anchor(["head", "thorax", "tail"], {"tracking": {}}) == 1
    assert resolve_anchor(NODES, {"tracking": {}}) == 2


def test_expected_distances_sum_along_the_chain():
    exp, source = expected_distances(NODES, _cfg())
    assert exp[0, 4] == pytest.approx(40.0)
    assert exp[1, 3] == pytest.approx(20.0)
    assert "config" in source


def test_expected_distances_measured_when_not_configured():
    tracks = _animal(20, (100, 100), (1, 0))[:, None]
    exp, source = expected_distances(NODES, {"tracking": {}}, tracks)
    assert exp[0, 1] == pytest.approx(LINK)
    assert "medians" in source


# ── placement ──

def test_hidden_anchor_still_places_the_animal():
    tracks = _animal(10, (100, 100), (2, 0))[:, None].copy()
    truth = tracks[:, 0, 2].copy()
    tracks[:, 0, 2] = np.nan                                         # anchor c3 hidden
    pos, heading, support = body_pose(tracks, NODES, _cfg(anchor_node="c3"))
    np.testing.assert_allclose(pos[:, 0], truth, atol=1e-4)
    assert (support[:, 0] == 4).all()
    np.testing.assert_allclose(heading[:, 0], [[1, 0]] * 10, atol=1e-5)


def test_a_part_on_another_animal_is_outvoted():
    tracks = _animal(5, (100, 100), (0, 0))[:, None].copy()
    tracks[:, 0, 4] = [400, 400]                                     # c5 swapped away
    pos, _, support = body_pose(tracks, NODES, _cfg(anchor_node="c3"))
    np.testing.assert_allclose(pos[:, 0], [[100, 100]] * 5, atol=1e-4)
    assert (support[:, 0] == 4).all()


def test_a_lone_non_anchor_part_is_not_a_position():
    tracks = np.full((3, 1, 5, 2), np.nan)
    tracks[:, 0, 0] = [10, 10]
    pos, support = body_positions(tracks, NODES, _cfg(anchor_node="c3"))
    assert np.isnan(pos).all() and (support == 0).all()
    tracks[:, 0, 2] = [50, 50]                                       # lone anchor counts
    pos, support = body_positions(tracks, NODES, _cfg(anchor_node="c3"))
    np.testing.assert_allclose(pos[:, 0], [[50, 50]] * 3)
    assert (support[:, 0] == 1).all()


def test_quality_report_counts_pieces_and_jumps():
    tracks = _animal(40, (100, 100), (1, 0))[:, None].copy()
    tracks[20:25] = np.nan
    pos, support = body_positions(tracks, NODES, _cfg())
    exp, _ = expected_distances(NODES, _cfg())
    report = track_quality_report(pos, support, exp, fps=20.0, track_names=animal_names(1))
    row = report.iloc[0]
    assert row["track"] == "A1"
    assert row["pieces"] == 2
    assert row["frames_placed"] == 35


def test_animal_names():
    assert animal_names(3) == ["A1", "A2", "A3"]


# ── linker ──

def test_linker_rejoins_an_animal_split_across_slots():
    """Animal 0 vanishes and reappears in slot 2; it must come back as one track."""
    F = 60
    a = _animal(F, (100, 100), (2, 0))
    b = _animal(F, (100, 400), (-1, 0))
    tracks = np.full((F, 3, 5, 2), np.nan)
    tracks[:25, 0] = a[:25]
    tracks[30:, 2] = a[30:]
    tracks[:, 1] = b
    out, stats = GlobalStitcher(NODES, _cfg()).stitch(tracks)
    assert out.shape == (F, 2, 5, 2)
    assert stats["n_links_made"] >= 1
    # One output slot holds all of animal a, the other all of b.
    slot_a = 0 if np.nanmax(np.abs(out[:25, 0, 2] - a[:25, 2])) < 1e-6 else 1
    np.testing.assert_allclose(out[30:, slot_a], a[30:])
    np.testing.assert_allclose(out[:, 1 - slot_a], b)


def test_plan_matches_stitch():
    F = 40
    tracks = np.full((F, 3, 5, 2), np.nan)
    a = _animal(F, (50, 50), (1, 1))
    tracks[:18, 0] = a[:18]
    tracks[22:, 2] = a[22:]
    tracks[:, 1] = _animal(F, (300, 50), (0, 1))
    stitcher = GlobalStitcher(NODES, _cfg())
    out, _ = stitcher.stitch(tracks)
    plan = stitcher.stitch_plan(tracks)
    for f in range(F):
        for slot in range(2):
            src = plan[f, slot]
            if src < 0:
                assert np.isnan(out[f, slot]).all()
            else:
                np.testing.assert_array_equal(out[f, slot], tracks[f, src])
