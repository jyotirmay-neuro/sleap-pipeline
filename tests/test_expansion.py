"""Expansion to the original timeline with a record of where positions came from."""
import numpy as np

from sleap_pipeline.expansion import (
    HELD, INTERPOLATED, MISSING, TRACKED, expand_to_timeline, hold_positions,
    load_position_source, save_position_source, summarise_sources,
)


def _line(n, start=0.0):
    t = np.zeros((n, 1, 2, 2), dtype=np.float32)
    t[:, 0, 0, 0] = start + np.arange(n)
    t[:, 0, 1, 0] = start + np.arange(n) - 5
    t[..., 1] = 50
    return t


def test_short_gap_is_interpolated_not_held():
    tracks = _line(20)
    tracks[8:11] = np.nan
    full, source = expand_to_timeline(tracks, None, None, max_interp_frames=5)
    assert not np.isnan(full).any()
    assert (source[8:11, 0] == INTERPOLATED).all()
    np.testing.assert_allclose(full[9, 0, 0, 0], 9.0, atol=1e-4)
    assert (source[:8, 0] == TRACKED).all()


def test_long_gap_and_leading_frames_are_held():
    tracks = _line(40)
    tracks[:3] = np.nan
    tracks[10:30] = np.nan
    full, source = expand_to_timeline(tracks, None, None, max_interp_frames=5)
    assert not np.isnan(full).any()
    assert (source[:3, 0] == HELD).all()
    assert (source[10:30, 0] == HELD).all()
    np.testing.assert_allclose(full[20, 0], full[9, 0])          # carried forward
    np.testing.assert_allclose(full[0, 0], full[3, 0])           # carried back


def test_removed_frames_go_back_to_their_places():
    short = _line(4)
    full, source = expand_to_timeline(short, [0, 1, 10, 11], 14, max_interp_frames=2)
    assert full.shape[0] == 14
    np.testing.assert_allclose(full[10, 0, 0, 0], 2.0)
    assert (source[[0, 1, 10, 11], 0] == TRACKED).all()
    assert (source[2:10, 0] == HELD).all()                       # longer than 2
    assert (source[12:, 0] == HELD).all()


def test_an_animal_never_seen_stays_missing():
    tracks = np.concatenate([_line(10), np.full((10, 1, 2, 2), np.nan, np.float32)], axis=1)
    _, source = expand_to_timeline(tracks, None, None, 5)
    assert (source[:, 1] == MISSING).all()
    assert "missing 50%" in summarise_sources(source)


def test_hold_is_per_part():
    tracks = _line(5)
    tracks[3:, 0, 1] = np.nan                                     # one part lost
    held = hold_positions(tracks)
    np.testing.assert_allclose(held[4, 0, 1], tracks[2, 0, 1])
    np.testing.assert_allclose(held[4, 0, 0], tracks[4, 0, 0])


def test_source_round_trip(tmp_path):
    assert load_position_source(tmp_path) is None
    src = np.array([[1, 2], [3, 0]], dtype=np.uint8)
    save_position_source(tmp_path, src)
    np.testing.assert_array_equal(load_position_source(tmp_path), src)
