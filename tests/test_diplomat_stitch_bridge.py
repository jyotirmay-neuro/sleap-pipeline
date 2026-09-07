"""Replaying post-processing's identity assignment onto DIPLOMAT's state file.

The correction editor works on raw per-chunk identities; the tracks a user
analyses come out of Step 5 after fragment linking has repacked them. These
cover the translation between the two, which is what lets a reviewer correct
the identities their analysis actually uses.
"""

import numpy as np
import pytest

from sleap_pipeline.diplomat_stitch_bridge import (
    is_identity, plan_change_points, plan_to_permutation,
)


# ── Permutation ───────────────────────────────────────────────────────────


def test_full_plan_becomes_that_permutation():
    assert plan_to_permutation([2, 0, 1], 3) == [2, 0, 1]


def test_identity_plan_is_identity():
    assert plan_to_permutation([0, 1, 2, 3], 4) == [0, 1, 2, 3]


def test_unassigned_sources_are_parked_not_dropped():
    """A plan names at most max_animals sources. The rest are still real
    detections, and losing them would silently destroy data in the state file."""
    perm = plan_to_permutation([3, 1], 4)
    assert perm[0] == 3 and perm[1] == 1
    assert sorted(perm) == [0, 1, 2, 3], "result must stay a bijection"


def test_empty_slots_are_filled_from_the_leftovers():
    perm = plan_to_permutation([-1, 2, -1], 3)
    assert perm[1] == 2
    assert sorted(perm) == [0, 1, 2]


def test_result_is_always_a_bijection():
    for row in ([1, 0], [-1, -1], [1, -1], [0, -1]):
        perm = plan_to_permutation(row, 2)
        assert sorted(perm) == [0, 1]


def test_plan_naming_one_source_twice_is_rejected():
    """Two output slots fed by the same track is not a partial assignment, it
    is an ambiguous one, and silently picking a winner would corrupt tracks."""
    with pytest.raises(ValueError, match="more than one slot"):
        plan_to_permutation([1, 1], 3)


def test_plan_naming_a_source_that_does_not_exist_is_rejected():
    with pytest.raises(ValueError, match="only 2 exist"):
        plan_to_permutation([5, 0], 2)


def test_plan_wider_than_the_state_is_truncated():
    """max_animals can exceed the tracker's body count; extra slots are ignored
    rather than raising."""
    assert sorted(plan_to_permutation([1, 0, 2, 3], 2)) == [0, 1]


# ── Change points ─────────────────────────────────────────────────────────


def test_change_points_include_the_first_frame():
    plan = np.zeros((10, 2), dtype=np.int64)
    assert plan_change_points(plan).tolist() == [0]


def test_change_points_find_each_transition():
    plan = np.zeros((10, 2), dtype=np.int64)
    plan[4:, 0] = 1
    plan[7:, 1] = 1
    assert plan_change_points(plan).tolist() == [0, 4, 7]


def test_change_points_on_empty_plan():
    assert plan_change_points(np.zeros((0, 3), dtype=np.int64)).size == 0


# ── Identity detection ────────────────────────────────────────────────────


def test_identity_plan_detected():
    plan = np.tile(np.arange(4), (20, 1))
    assert is_identity(plan)


def test_plan_with_empty_slots_still_counts_as_identity():
    """-1 means "nothing assigned here", which changes no existing slot."""
    plan = np.tile(np.arange(4), (5, 1))
    plan[:, 2] = -1
    assert is_identity(plan)


def test_a_real_swap_is_not_identity():
    plan = np.tile(np.arange(4), (5, 1))
    plan[3:, [0, 1]] = plan[3:, [1, 0]]
    assert not is_identity(plan)


# ── Against the stitcher it mirrors ───────────────────────────────────────


def test_plan_reproduces_what_the_stitcher_actually_did():
    """The plan is only useful if replaying it gives the stitcher's own output.
    Built here from real fragments so the two cannot drift apart silently."""
    from sleap_pipeline.stitcher import GlobalStitcher

    n_frames, n_tracks, n_nodes = 60, 3, 3
    rng = np.random.default_rng(0)
    tracks = np.full((n_frames, n_tracks, n_nodes, 2), np.nan)
    # Three animals in separate lanes, each present for a different span.
    for t in range(n_tracks):
        span = slice(t * 5, n_frames - t * 3)
        base = np.arange(n_frames)[span, None] * 2.0
        for n in range(n_nodes):
            tracks[span, t, n, 0] = base[:, 0] + n * 6
            tracks[span, t, n, 1] = t * 120.0 + n

    cfg = {
        "tracking": {"max_real_animals": 3},
        "stitching": {"max_stitch_gap": 30, "stitch_dist_thresh": 200.0,
                      "heading_weight": 0.3, "no_link_cost": 300.0},
    }
    stitcher = GlobalStitcher(["head", "thorax", "cercal"], cfg)
    stitched, _ = stitcher.stitch(tracks)
    plan = stitcher.stitch_plan(tracks)

    assert plan.shape == (n_frames, 3)

    # Every frame the stitcher filled must be traceable to the source the plan
    # names, with identical coordinates.
    checked = 0
    for f in range(n_frames):
        for slot in range(3):
            if np.all(np.isnan(stitched[f, slot, :, 0])):
                continue
            src = plan[f, slot]
            assert src >= 0, f"frame {f} slot {slot} filled but plan says empty"
            np.testing.assert_allclose(stitched[f, slot], tracks[f, src])
            checked += 1
    assert checked > 0, "test built no filled frames to compare"
