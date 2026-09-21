"""Filled-in positions must be distinguishable from tracked ones.

Expanding tracks back to the original timeline interpolates short gaps and
holds a position through the stretches motion detection removed. Read back, all
three look alike: a plot draws a straight line across the arena as if the animal
walked it, and a talk cannot say which frames were seen. 03 now records, per
frame and animal, where the position came from, and saves it beside the tracks:
tracked, interpolated between neighbours, held forward, or missing entirely.
"""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

WF = Path(__file__).resolve().parent.parent / "workflow_scripts"
NODES = ["c1", "c2"]


@pytest.fixture(scope="module")
def post():
    pytest.importorskip("cv2")
    pytest.importorskip("h5py")
    spec = importlib.util.spec_from_file_location("wf_post_source", WF / "03_post_processing.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _short(n_frames=6, n_tracks=1, n_nodes=2):
    tracks = np.full((n_frames, n_tracks, n_nodes, 2), np.nan, dtype=np.float32)
    for f in range(n_frames):
        tracks[f, 0] = [[10.0 + 10 * f, 20.0], [12.0 + 10 * f, 20.0]]
    return tracks


def test_tracked_interpolated_and_held_are_told_apart(post):
    short = _short(n_frames=4)
    short[2, 0] = np.nan                       # a gap the tracker left
    # Frames 0..3 of the shortened timeline sit at 0, 2, 4, 6 of the original;
    # the odd frames are the ones motion detection removed.
    short_to_orig = {0: 0, 1: 2, 2: 4, 3: 6}

    full, source = post.reconstruct_full_timeline(short, short_to_orig, 8, max_interp_frames=5)

    assert source.shape == (8, 1)
    assert source[0, 0] == post.TRACKED and source[2, 0] == post.TRACKED
    assert source[4, 0] == post.INTERPOLATED          # the tracker's gap, filled between
    assert source[1, 0] == post.INTERPOLATED          # motion-removed, inside a short gap
    assert source[7, 0] == post.HELD                  # after the last tracked frame
    assert np.all(~np.isnan(full[source[:, 0] != post.MISSING, 0, 0, 0]))


def test_frames_before_the_first_position_are_missing(post):
    short = _short(n_frames=3)
    short[0, 0] = np.nan
    full, source = post.reconstruct_full_timeline(short, {0: 0, 1: 1, 2: 2}, 3,
                                                  max_interp_frames=5)
    assert source[0, 0] == post.MISSING
    assert np.all(np.isnan(full[0, 0, :, 0]))
    assert list(source[1:, 0]) == [post.TRACKED, post.TRACKED]


def test_a_gap_too_long_to_interpolate_is_held(post):
    short = _short(n_frames=8)
    short[2:7, 0] = np.nan
    full, source = post.reconstruct_full_timeline(short, {i: i for i in range(8)}, 8,
                                                  max_interp_frames=2)
    assert list(source[2:7, 0]) == [post.HELD] * 5
    np.testing.assert_array_equal(full[2, 0], full[1, 0])       # held, not moved


def test_the_record_is_saved_and_labelled(post, tmp_path):
    h5py = pytest.importorskip("h5py")
    short = _short(n_frames=3)
    full, source = post.reconstruct_full_timeline(short, {0: 0, 1: 1, 2: 2}, 4,
                                                  max_interp_frames=2)
    path = tmp_path / "full.h5"
    post.save_h5(path, full, NODES, ["a0"], source)
    with h5py.File(path, "r") as fh:
        assert "position_source" in fh
        np.testing.assert_array_equal(fh["position_source"][:], source)
        codes = [c.decode() for c in fh["position_source"].attrs["codes"]]
    assert sorted(codes) == sorted(f"{code}={name}" for name, code in post.SOURCE_CODES.items())


def test_files_can_still_be_saved_without_it(post, tmp_path):
    h5py = pytest.importorskip("h5py")
    path = tmp_path / "plain.h5"
    post.save_h5(path, _short(), NODES, ["a0"])
    with h5py.File(path, "r") as fh:
        assert "position_source" not in fh


def test_animals_are_named_the_way_the_lab_names_them(post):
    """DIPLOMAT writes Body1..BodyN; every output of this script says A1..An."""
    assert post.animal_names(5) == ["A1", "A2", "A3", "A4", "A5"]
    assert post.animal_names(1) == ["A1"]


def test_saved_tracks_carry_the_lab_names(post, tmp_path):
    h5py = pytest.importorskip("h5py")
    short = _short(n_frames=3, n_tracks=2)
    full, source = post.reconstruct_full_timeline(short, {0: 0, 1: 1, 2: 2}, 3,
                                                  max_interp_frames=2)
    path = tmp_path / "named.h5"
    post.save_h5(path, full, NODES, post.animal_names(full.shape[1]), source)
    with h5py.File(path, "r") as fh:
        assert [n.decode() for n in fh["track_names"][:]] == ["A1", "A2"]
