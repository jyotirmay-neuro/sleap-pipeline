"""Gap filling must carry the body across, not let each node cut the corner.

Interpolating every node's x and y independently treats an animal as a set of
unrelated points. When it rotates across a gap each node takes the straight-line
shortcut while the real body swings round an arc, so the animal is squashed --
producing exactly the implausible segment lengths the pose-plausibility check
flags, and corrupting every metric built on heading or body orientation.
"""

import numpy as np
import pytest

from sleap_pipeline.stitcher import interpolate_gaps


def _rotating_animal(n_frames=20, length=20.0, turn=np.pi):
    """Two nodes a fixed distance apart, rotating about the stationary one."""
    tracks = np.full((n_frames, 1, 2, 2), np.nan, dtype=np.float32)
    for f in range(n_frames):
        ang = turn * (f / (n_frames - 1))
        tracks[f, 0, 1] = (100.0, 100.0)
        tracks[f, 0, 0] = (100 + length * np.cos(ang),
                           100 + length * np.sin(ang))
    return tracks


def _seg_len(tracks):
    return np.linalg.norm(tracks[:, 0, 0] - tracks[:, 0, 1], axis=1)


def test_rotation_across_a_gap_preserves_body_length():
    tracks = _rotating_animal()
    tracks[6:15, 0, :, :] = np.nan

    out, _ = interpolate_gaps(tracks, 15)
    filled = _seg_len(out)[6:15]

    assert np.all(np.isfinite(filled))
    np.testing.assert_allclose(filled, 20.0, atol=0.01)


def test_translation_across_a_gap_still_fills_linearly():
    """A body that only moves must land on the straight line between anchors."""
    tracks = np.full((12, 1, 2, 2), np.nan, dtype=np.float32)
    for f in range(12):
        tracks[f, 0, 0] = (f * 10.0, 0.0)
        tracks[f, 0, 1] = (f * 10.0 - 20.0, 0.0)
    tracks[4:8, 0, :, :] = np.nan

    out, _ = interpolate_gaps(tracks, 10)
    np.testing.assert_allclose(out[4:8, 0, 0, 0], [40, 50, 60, 70], atol=0.01)
    np.testing.assert_allclose(_seg_len(out)[4:8], 20.0, atol=0.01)


def test_anchor_frames_are_never_modified():
    tracks = _rotating_animal()
    before = tracks.copy()
    tracks[6:15, 0, :, :] = np.nan

    out, _ = interpolate_gaps(tracks, 15)
    np.testing.assert_allclose(out[5, 0], before[5, 0], atol=1e-4)
    np.testing.assert_allclose(out[15, 0], before[15, 0], atol=1e-4)


def test_gap_longer_than_the_limit_is_left_alone():
    tracks = _rotating_animal()
    tracks[4:17, 0, :, :] = np.nan

    out, _ = interpolate_gaps(tracks, 5)
    assert np.isnan(out[10, 0, 0, 0]), "an over-long gap must stay a gap"


def test_partial_gap_uses_the_per_node_path():
    """When some nodes were detected they already hold the shape, so those
    frames are not whole-animal gaps and must still be filled."""
    tracks = _rotating_animal()
    tracks[8:12, 0, 0, :] = np.nan          # head only; thorax still present

    out, _ = interpolate_gaps(tracks, 15)
    assert np.all(np.isfinite(out[8:12, 0, 0, 0]))
    np.testing.assert_allclose(out[8:12, 0, 1], 100.0, atol=0.01)


def test_gap_at_the_very_start_is_not_filled():
    tracks = _rotating_animal()
    tracks[:5, 0, :, :] = np.nan
    out, _ = interpolate_gaps(tracks, 15)
    assert np.isnan(out[0, 0, 0, 0]), "no anchor before the gap to carry from"


def test_stats_still_count_filled_frames():
    tracks = _rotating_animal()
    tracks[6:15, 0, :, :] = np.nan
    _, stats = interpolate_gaps(tracks, 15)
    assert stats["total_frames_interpolated"] == 9
    assert stats["max_gap_frames"] == 9


def test_multiple_animals_are_filled_independently():
    tracks = np.full((16, 2, 2, 2), np.nan, dtype=np.float32)
    for f in range(16):
        for t in range(2):
            tracks[f, t, 1] = (100.0 + t * 500, 100.0)
            ang = np.pi * (f / 15) * (1 if t == 0 else -1)
            tracks[f, t, 0] = (100.0 + t * 500 + 20 * np.cos(ang),
                               100.0 + 20 * np.sin(ang))
    tracks[5:11, 0, :, :] = np.nan          # only animal 0 has a gap

    out, _ = interpolate_gaps(tracks, 15)
    lens = np.linalg.norm(out[:, :, 0] - out[:, :, 1], axis=2)
    np.testing.assert_allclose(lens[5:11, 0], 20.0, atol=0.01)
    np.testing.assert_allclose(lens[:, 1], 20.0, atol=0.01)
