"""Triage engine: rank tracking errors by how much trajectory they corrupt.

These are the guarantees the correction worklist is built on. The engine is
pure numpy, so it is tested directly on synthetic trajectories where the right
answer is known by construction.
"""

import numpy as np
import pytest

from diplomat.wx_gui import triage
from diplomat.wx_gui.triage import GAP, SWAP, TELEPORT


def _straight(n_frames=200, n_bodies=2, n_parts=1, speed=3.0, spacing=100.0):
    """Animals walking right in parallel lanes, all parts present."""
    poses = np.zeros((n_frames, n_bodies, n_parts, 3), dtype=float)
    t = np.arange(n_frames)
    for b in range(n_bodies):
        for p in range(n_parts):
            poses[:, b, p, 0] = t * speed
            poses[:, b, p, 1] = b * spacing
            poses[:, b, p, 2] = 1.0
    return poses


# ── Layout ────────────────────────────────────────────────────────────────


def test_poses_to_array_matches_diplomat_layout():
    """Flat table is part-major with the body index varying fastest."""
    n_frames, n_bodies, n_parts = 4, 3, 2
    flat = np.arange(n_frames * n_parts * n_bodies * 3, dtype=float).reshape(
        n_frames, n_parts * n_bodies * 3)

    arr = triage.poses_to_array(flat, n_bodies, n_parts)
    assert arr.shape == (n_frames, n_bodies, n_parts, 3)

    # Reproduce one element by hand from the documented ordering.
    f, body, part, chan = 2, 1, 1, 2
    expected = flat[f, (part * n_bodies + body) * 3 + chan]
    assert arr[f, body, part, chan] == expected


# ── Swaps ─────────────────────────────────────────────────────────────────


def test_swap_at_a_crossing_is_detected():
    """The case that matters: identities exchange where the paths meet.

    At the crossing frame both animals occupy nearly the same point, so a
    single-frame position comparison cannot tell the assignments apart. Only
    velocity continuity across the event can.
    """
    poses = _straight(n_frames=100, n_bodies=2)
    # Make them converge and cross at frame 50.
    t = np.arange(100)
    poses[:, 0, 0, 1] = 50 + (t - 50) * 1.0
    poses[:, 1, 0, 1] = 50 - (t - 50) * 1.0
    # Swap the identities from frame 50 onward.
    tail = slice(50, None)
    y0 = poses[tail, 0, 0, 1].copy()
    poses[tail, 0, 0, 1] = poses[tail, 1, 0, 1]
    poses[tail, 1, 0, 1] = y0

    issues = triage.analyse(poses, anchor_part=0, include=(SWAP,))
    assert issues, "swap at a crossing was missed"
    best = issues[0]
    assert best.kind == SWAP
    assert abs(best.frame - 50) <= 2
    assert set(best.bodies) == {0, 1}


def test_parallel_motion_produces_no_swap():
    """Animals travelling in step must not be flagged; that is the false positive
    that would destroy trust in the list."""
    poses = _straight(n_frames=200, n_bodies=3)
    assert triage.analyse(poses, anchor_part=0, include=(SWAP,)) == []


# ── Teleports ─────────────────────────────────────────────────────────────


def test_teleport_is_detected_and_located():
    poses = _straight(n_frames=120, n_bodies=1)
    poses[60:, 0, 0, 0] += 800.0          # instantaneous jump

    issues = triage.analyse(poses, anchor_part=0, include=(TELEPORT,))
    assert len(issues) == 1
    assert issues[0].kind == TELEPORT
    assert issues[0].frame == 60


def test_smooth_motion_produces_no_teleport():
    poses = _straight(n_frames=150, n_bodies=2, speed=7.0)
    assert triage.analyse(poses, anchor_part=0, include=(TELEPORT,)) == []


# ── Gaps ──────────────────────────────────────────────────────────────────


def test_gap_is_detected_with_its_length():
    poses = _straight(n_frames=100, n_bodies=1)
    poses[30:55, 0, 0, 2] = 0.0           # likelihood 0 == not detected

    issues = triage.analyse(poses, anchor_part=0, include=(GAP,))
    assert len(issues) == 1
    gap = issues[0]
    assert gap.kind == GAP
    assert gap.frame == 30
    assert gap.impact == pytest.approx(25)


def test_short_gaps_are_actionable_and_long_ones_are_not():
    """A long gap means the detector never saw the animal. No amount of
    reviewing creates data that was never captured, so the queue must be able
    to tell the two apart."""
    poses = _straight(n_frames=400, n_bodies=1)
    poses[10:18, 0, 0, 2] = 0.0           # 8 frames - bridgeable
    poses[100:300, 0, 0, 2] = 0.0         # 200 frames - a detection failure

    issues = triage.analyse(poses, anchor_part=0, include=(GAP,))
    by_frame = {i.frame: i for i in issues}
    assert by_frame[10].actionable is True
    assert by_frame[100].actionable is False


# ── Ranking ───────────────────────────────────────────────────────────────


def test_issues_are_ranked_by_impact():
    poses = _straight(n_frames=300, n_bodies=2)
    poses[100:, 0, 0, 0] += 900.0         # teleport
    poses[200:210, 1, 0, 2] = 0.0         # small gap

    issues = triage.analyse(poses, anchor_part=0)
    impacts = [i.impact for i in issues]
    assert impacts == sorted(impacts, reverse=True)


def test_cumulative_impact_is_monotonic_and_bounded():
    poses = _straight(n_frames=200, n_bodies=2)
    poses[50:, 0, 0, 0] += 700.0
    poses[80:120, 1, 0, 2] = 0.0

    issues = triage.analyse(poses, anchor_part=0)
    total = triage.total_trajectory_frames(poses)
    cum = triage.cumulative_impact(issues, total)

    assert len(cum) == len(issues)
    assert all(0.0 <= c <= 1.0 for c in cum)
    assert cum == sorted(cum)


def test_total_trajectory_frames_counts_every_animal():
    poses = _straight(n_frames=120, n_bodies=4)
    assert triage.total_trajectory_frames(poses) == 120 * 4


# ── Reporting ─────────────────────────────────────────────────────────────


def test_effort_summary_separates_unfixable_damage():
    """Damage from missing detections is real but not repairable by hand; the
    summary must not bill the reviewer for time they cannot usefully spend."""
    poses = _straight(n_frames=500, n_bodies=1)
    poses[100:400, 0, 0, 2] = 0.0         # 300-frame detection failure

    issues = triage.analyse(poses, anchor_part=0)
    text = triage.effort_summary(issues, triage.total_trajectory_frames(poses))
    assert "missing detections" in text
    assert "not" in text and "repairable" in text


def test_effort_summary_handles_a_clean_recording():
    poses = _straight(n_frames=200, n_bodies=2)
    issues = triage.analyse(poses, anchor_part=0)
    assert triage.effort_summary(
        issues, triage.total_trajectory_frames(poses)) == "No issues detected."


# ── Ribbon ────────────────────────────────────────────────────────────────


def test_ribbon_states_shape_and_coverage():
    poses = _straight(n_frames=100, n_bodies=3)
    poses[20:40, 1, 0, 2] = 0.0

    issues = triage.analyse(poses, anchor_part=0)
    states = triage.ribbon_states(poses, issues, anchor_part=0)

    assert states["tracked"].shape == (3, 100)
    assert states["tracked"][1, 30] == 0        # inside the gap
    assert states["tracked"][0, 30] == 1        # other animal unaffected


# ── Repair ────────────────────────────────────────────────────────────────


def test_swap_order_exchanges_the_pair_in_every_part_group():
    """One animal owns one slot per body part, so a swap must touch them all;
    exchanging only the first group would tear the animal apart."""
    n_bodies, n_parts = 4, 3
    order = triage.swap_order(n_bodies, n_parts, 1, 2)

    assert len(order) == n_bodies * n_parts
    for group in range(n_parts):
        base = group * n_bodies
        assert order[base + 1] == base + 2
        assert order[base + 2] == base + 1
        assert order[base + 0] == base + 0      # untouched
        assert order[base + 3] == base + 3


def test_swap_order_is_its_own_inverse():
    order = triage.swap_order(5, 2, 0, 4)
    assert [order[i] for i in order] == list(range(len(order)))


def test_swap_order_is_a_permutation():
    order = triage.swap_order(6, 3, 2, 5)
    assert sorted(order) == list(range(18))


@pytest.mark.parametrize("a,b", [(1, 1), (-1, 2), (0, 9)])
def test_degenerate_swaps_do_nothing(a, b):
    """A malformed issue must not scramble the tracks."""
    assert triage.swap_order(4, 2, a, b) == list(range(8))
