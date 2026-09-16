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
