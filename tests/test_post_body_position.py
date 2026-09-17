"""An animal's position must survive its anchor being hidden or misplaced.

Post-processing read every position off c3 alone: linking, stitching, velocity
and freezing. A hidden anchor therefore lost the animal, and an anchor that had
been dragged onto a neighbour took the animal's whole position with it, even
when the other four parts still sat in a perfectly good body. The parts are
tracked for redundancy, so the position now comes from whichever of them agree
with the labelled geometry.
"""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

WF = Path(__file__).resolve().parent.parent / "workflow_scripts"
NODES = ["c1", "c2", "c3", "c4", "c5"]
CHAIN = [16.2, 14.8, 15.5, 14.7]          # labelled distances, c1-c2 ... c4-c5
CUMULATIVE = np.concatenate([[0.0], np.cumsum(CHAIN)])
ANCHOR = 2                                 # c3
CFG = {"diplomat": {"predictor_settings": {"full_passes": [
    ["ClusterFrames", {}],
    ["CreateSkeleton", {"part_weights": [["c1", "c2", 16.2], ["c2", "c3", 14.8],
                                         ["c3", "c4", 15.5], ["c4", "c5", 14.7]]}],
]}}}


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def post():
    pytest.importorskip("cv2")
    pytest.importorskip("h5py")
    return _load("wf_post_processing", WF / "03_post_processing.py")


def _body(x=100.0, y=200.0):
    """One animal lying straight along x, with c1 at (x, y)."""
    return np.stack([x + CUMULATIVE, np.full(5, y)], axis=1).astype(np.float32)


def _tracks(*bodies, frames=1):
    """(frames, animals, 5, 2) from one body per animal, held still."""
    arr = np.stack(bodies, axis=0)[None].repeat(frames, axis=0)
    return arr.astype(np.float32)


# ── the labelled geometry ────────────────────────────────────────────────────

def test_distances_come_from_the_labelled_skeleton(post):
    expected, source = post.expected_link_distances(NODES, CFG)
    assert expected[0, 1] == pytest.approx(16.2)
    assert expected[1, 2] == pytest.approx(14.8)
    # Not listed directly, so taken along the chain: c1-c2 + c2-c3.
    assert expected[0, 2] == pytest.approx(31.0)
    assert expected[0, 4] == pytest.approx(61.2)
    assert "config" in source


def test_distances_fall_back_to_the_data_when_the_config_has_none(post):
    expected, source = post.expected_link_distances(NODES, {}, _tracks(_body(), frames=4))
    assert expected[0, 1] == pytest.approx(16.2, abs=0.01)
    assert expected[0, 4] == pytest.approx(61.2, abs=0.01)
    assert "median" in source


def test_no_geometry_at_all_is_an_error_not_a_guess(post):
    with pytest.raises(ValueError):
        post.expected_link_distances(NODES, {})


# ── position from the parts that agree ───────────────────────────────────────

def test_a_whole_body_is_placed_at_its_anchor(post):
    pos, support = post.body_positions(_tracks(_body()), NODES, CFG, ANCHOR)
    assert support[0, 0] == 5
    assert pos[0, 0] == pytest.approx(_body()[ANCHOR], abs=1e-3)


def test_a_hidden_anchor_still_places_the_animal(post):
    tracks = _tracks(_body())
    tracks[:, 0, ANCHOR, :] = np.nan
    pos, support = post.body_positions(tracks, NODES, CFG, ANCHOR)
    assert support[0, 0] == 4
    assert pos[0, 0] == pytest.approx(_body()[ANCHOR], abs=0.5)


def test_two_parts_are_enough(post):
    tracks = _tracks(_body())
    tracks[:, 0, [0, 1, 2], :] = np.nan          # only c4 and c5 left
    pos, support = post.body_positions(tracks, NODES, CFG, ANCHOR)
    assert support[0, 0] == 2
    assert pos[0, 0] == pytest.approx(_body()[ANCHOR], abs=0.5)


def test_a_stray_part_is_outvoted(post):
    tracks = _tracks(_body())
    tracks[:, 0, 0, :] = [900.0, 900.0]          # c1 lands on something else
    pos, support = post.body_positions(tracks, NODES, CFG, ANCHOR)
    assert support[0, 0] == 4
    assert pos[0, 0] == pytest.approx(_body()[ANCHOR], abs=1e-3)


def test_a_misplaced_anchor_does_not_drag_the_animal(post):
    tracks = _tracks(_body())
    tracks[:, 0, ANCHOR, :] = [900.0, 900.0]
    pos, support = post.body_positions(tracks, NODES, CFG, ANCHOR)
    assert support[0, 0] == 4
    # Where the anchor should be, not where it was found.
    assert pos[0, 0] == pytest.approx(_body()[ANCHOR], abs=0.5)


def test_parts_agreeing_on_nothing_fall_back_to_the_anchor_alone(post):
    tracks = np.full((1, 1, 5, 2), np.nan, dtype=np.float32)
    tracks[0, 0, 0, :] = [0.0, 0.0]
    tracks[0, 0, ANCHOR, :] = [500.0, 500.0]     # 700 px apart: no agreement
    pos, support = post.body_positions(tracks, NODES, CFG, ANCHOR)
    assert support[0, 0] == 1                    # reported as unverified
    assert pos[0, 0] == pytest.approx([500.0, 500.0])


def test_scattered_parts_without_an_anchor_place_nothing(post):
    tracks = np.full((1, 1, 5, 2), np.nan, dtype=np.float32)
    tracks[0, 0, 0, :] = [0.0, 0.0]
    tracks[0, 0, 4, :] = [800.0, 800.0]
    pos, support = post.body_positions(tracks, NODES, CFG, ANCHOR)
    assert support[0, 0] == 0
    assert np.isnan(pos[0, 0, 0])


def test_the_larger_group_wins_when_a_body_splits(post):
    """Three parts on the animal beat two that drifted onto its neighbour."""
    tracks = _tracks(_body())
    far = _body(x=900.0)
    tracks[:, 0, 3, :] = far[3]
    tracks[:, 0, 4, :] = far[4]
    pos, support = post.body_positions(tracks, NODES, CFG, ANCHOR)
    assert support[0, 0] == 3
    assert pos[0, 0] == pytest.approx(_body()[ANCHOR], abs=1e-3)


# ── what the phases do with it ───────────────────────────────────────────────

def test_a_blinking_anchor_no_longer_cuts_a_track_in_two(post):
    tracks = _tracks(_body(), frames=10)
    tracks[4:6, 0, ANCHOR, :] = np.nan
    expected, _ = post.expected_link_distances(NODES, CFG)
    pos, _ = post.body_positions(tracks, NODES, CFG, ANCHOR, expected=expected)

    assert len(post._extract_fragments(tracks, ANCHOR)) == 2        # anchor alone
    assert len(post._extract_fragments(tracks, ANCHOR, pos)) == 1   # whole body


def test_chunks_join_on_the_body_when_the_anchor_is_hidden(post):
    """The boundary frame is matched on the body, so identities carry across."""
    first = _tracks(_body(x=100.0), _body(x=600.0), frames=3)
    second = _tracks(_body(x=610.0), _body(x=110.0), frames=3)   # tracks swapped
    second[0, :, ANCHOR, :] = np.nan                             # anchor hidden there
    expected, _ = post.expected_link_distances(NODES, CFG)

    merged = post.stitch_chunks([first, second], NODES, 2, 150.0, ANCHOR, expected)

    # Track 0 stays the animal near x=100 across the join.
    assert merged[3, 0, 0, 0] == pytest.approx(110.0, abs=1.0)
    assert merged[3, 1, 0, 0] == pytest.approx(610.0, abs=1.0)


def test_quality_report_counts_duplicates_and_jumps(post):
    expected, _ = post.expected_link_distances(NODES, CFG)
    positions = np.zeros((10, 2, 2), dtype=np.float32)
    positions[:, 0, :] = [100.0, 100.0]
    positions[:, 1, :] = [105.0, 100.0]          # second track on the same animal
    positions[5, 0, :] = [900.0, 900.0]          # and one jump
    support = np.full((10, 2), 5, dtype=np.int8)

    report = post.track_quality_report(positions, support, expected, fps=20.0)

    assert report.loc[1, "duplicate_frames"] == 9    # every frame but the jump
    assert report.loc[0, "jumps_over_2_bodies"] == 2  # out and back
    assert report.loc[0, "coverage"] == 1.0


def test_metrics_follow_the_body_not_the_anchor(post):
    """Velocity used to vanish whenever the anchor blinked."""
    tracks = np.stack([_body(x=float(10 * f)) for f in range(3)])[:, None]
    tracks[1, 0, ANCHOR, :] = np.nan
    expected, _ = post.expected_link_distances(NODES, CFG)
    pos, support = post.body_positions(tracks, NODES, CFG, ANCHOR, expected=expected)

    df = post.compute_basic_metrics(tracks, NODES, fps=20.0, anchor_idx=ANCHOR,
                                    positions=pos, support=support)

    assert df["track0_velocity_px_s"].iloc[1] == pytest.approx(200.0, abs=1.0)
    assert df["track0_parts"].iloc[1] == 4


# ── review findings ──────────────────────────────────────────────────────────
# Each of these reproduces a defect found in review of the first version.

def test_an_anchor_pulled_off_its_body_is_left_out(post):
    """c3 snapped 25 px sideways still agreed with c1 and c5 through the long
    skip links, so the old chained grouping reported the displaced point with
    full support. Every pair must agree now, and c3 disagrees with c2 and c4."""
    tracks = _tracks(_body())
    tracks[:, 0, ANCHOR, 1] += 25.0
    pos, support = post.body_positions(tracks, NODES, CFG, ANCHOR)
    assert support[0, 0] == 4
    assert pos[0, 0] == pytest.approx(_body()[ANCHOR], abs=0.5)


def test_parts_of_a_neighbour_do_not_join_the_body(post):
    """c4 and c5 taken from an animal 40 px below agreed with c1 through the
    long links; the old grouping merged all five and put the animal between."""
    tracks = _tracks(_body(x=0.0, y=0.0))
    below = _body(x=0.0, y=40.0)
    tracks[:, 0, 3, :] = below[3]
    tracks[:, 0, 4, :] = below[4]
    pos, support = post.body_positions(tracks, NODES, CFG, ANCHOR)
    assert support[0, 0] == 3
    assert pos[0, 0] == pytest.approx(_body(x=0.0, y=0.0)[ANCHOR], abs=1e-3)


def test_two_bodies_in_one_track_with_no_anchor_place_nothing(post):
    """With c3 hidden, a pair from each animal ties: a coin flip between two
    bodies would teleport the track, so it is left unplaced instead."""
    tracks = _tracks(_body(x=0.0, y=0.0))
    below = _body(x=0.0, y=40.0)
    tracks[:, 0, 3, :] = below[3]
    tracks[:, 0, 4, :] = below[4]
    tracks[:, 0, ANCHOR, :] = np.nan
    pos, support = post.body_positions(tracks, NODES, CFG, ANCHOR)
    assert support[0, 0] == 0
    assert np.isnan(pos[0, 0, 0])


def test_a_lone_part_other_than_the_anchor_is_not_used(post):
    """It sits somewhere along the body, so using it moved a still animal by
    half a body between frames and reported that as speed."""
    tracks = _tracks(_body(), frames=3)
    tracks[1, 0, [0, 1, 2, 3], :] = np.nan        # only c5 on the middle frame
    pos, support = post.body_positions(tracks, NODES, CFG, ANCHOR)
    assert support[1, 0] == 0
    assert np.isnan(pos[1, 0, 0])


def test_a_bent_body_still_agrees(post):
    """Shrinking distances are how a body bends, so they must still count."""
    tracks = _tracks(_body())
    tracks[:, 0, 4, :] = tracks[:, 0, 3, :] + [0.0, 14.7]    # tail turned 90 degrees
    pos, support = post.body_positions(tracks, NODES, CFG, ANCHOR)
    assert support[0, 0] == 5


def _two_animals(frames, swap_at, gap=(), hide_anchor=()):
    """Two animals walking right, A at y=100 and B at y=500. DIPLOMAT resumes
    them on swapped track ids at `swap_at`; `gap` frames have neither."""
    tracks = np.full((frames, 2, 5, 2), np.nan, dtype=np.float32)
    for f in range(frames):
        if f in gap:
            continue
        a, b = _body(x=100.0 + f, y=100.0), _body(x=100.0 + f, y=500.0)
        tracks[f, 0], tracks[f, 1] = (a, b) if f < swap_at else (b, a)
    for f in hide_anchor:
        tracks[f, :, ANCHOR, :] = np.nan
    return tracks


def test_linking_follows_the_body_across_a_hidden_anchor(post):
    """Fragments were cut on the body but costed on the anchor, so a fragment
    ending on a hidden-anchor frame could not link and identities swapped."""
    tracks = _two_animals(60, swap_at=32, gap=(30, 31), hide_anchor=(28, 29, 32, 33))
    expected, _ = post.expected_link_distances(NODES, CFG)
    pos, _ = post.body_positions(tracks, NODES, CFG, ANCHOR, expected=expected)

    out = post.global_stitch(tracks, ANCHOR, 30, 200.0, 0.3, 300.0, 2, pos)

    slot_a = int(np.argmin([abs(out[10, s, 0, 1] - 100.0) for s in range(2)]))
    assert out[45, slot_a, 0, 1] == pytest.approx(100.0, abs=1.0)   # still animal A


def test_an_unlinkable_chain_goes_to_the_animal_it_continues(post):
    """Beyond the linking gap, chains used to fill the first free slot, which
    handed animal B's later stretch to animal A's track."""
    tracks = _two_animals(80, swap_at=60, gap=tuple(range(20, 60)))
    expected, _ = post.expected_link_distances(NODES, CFG)
    pos, _ = post.body_positions(tracks, NODES, CFG, ANCHOR, expected=expected)

    out = post.global_stitch(tracks, ANCHOR, 30, 200.0, 0.3, 300.0, 2, pos)

    slot_a = int(np.argmin([abs(out[10, s, 0, 1] - 100.0) for s in range(2)]))
    assert out[70, slot_a, 0, 1] == pytest.approx(100.0, abs=1.0)


def test_a_gap_is_not_counted_as_a_jump(post):
    expected, _ = post.expected_link_distances(NODES, CFG)
    positions = np.full((100, 1, 2), np.nan, dtype=np.float32)
    positions[:40, 0] = [100.0, 100.0]
    positions[60:, 0] = [400.0, 100.0]          # walked there while unseen
    support = np.where(np.isnan(positions[:, :, 0]), 0, 5).astype(np.int8)

    report = post.track_quality_report(positions, support, expected, fps=20.0)

    assert report.loc[0, "jumps_over_2_bodies"] == 0


def test_heading_share_is_of_placed_frames(post):
    expected, _ = post.expected_link_distances(NODES, CFG)
    positions = np.full((100, 1, 2), np.nan, dtype=np.float32)
    positions[:80, 0] = [100.0, 100.0]
    support = np.where(np.isnan(positions[:, :, 0]), 0, 5).astype(np.int8)

    report = post.track_quality_report(positions, support, expected, fps=20.0)

    assert report.loc[0, "coverage"] == pytest.approx(0.8)
    assert report.loc[0, "heading_usable"] == pytest.approx(1.0)
