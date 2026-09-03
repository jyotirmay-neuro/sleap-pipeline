"""Rendering maths for the per-animal metric timeline.

A recording is far longer than the widget is wide, so every pixel column stands
for many frames. How those frames are collapsed, and how metrics are scaled
against each other, decides whether the view says anything true.
"""

import numpy as np
import pytest

pytest.importorskip("wx")

from diplomat.wx_gui.track_ribbon import (  # noqa: E402
    bin_regions, bin_trace, normalise, spans,
)


# ── Trace binning ─────────────────────────────────────────────────────────


def test_bin_trace_returns_requested_width():
    assert bin_trace(np.ones(5000), 200).shape == (200,)


def test_bin_trace_keeps_a_real_spike_visible():
    """A sustained excursion must survive binning; it is the whole signal."""
    row = np.zeros(1000)
    row[500:520] = 10.0
    binned = bin_trace(row, 20)          # 50 frames per column
    assert binned.max() > 0.0


def test_bin_trace_does_not_saturate_on_single_frame_noise():
    """Maximum-binning made every column an outlier and drew a solid band.
    A high percentile must leave a mostly-quiet signal mostly quiet."""
    rng = np.random.default_rng(0)
    row = np.zeros(10000)
    row[rng.integers(0, 10000, 200)] = 50.0     # 2% impulse noise

    binned = bin_trace(row, 100)                # 100 frames per column
    assert (binned == 0).mean() > 0.5


def test_bin_trace_ignores_nan():
    row = np.full(100, np.nan)
    row[10:20] = 4.0
    out = bin_trace(row, 10)
    assert np.all(np.isfinite(out))
    assert out[1] == pytest.approx(4.0)


def test_bin_trace_handles_degenerate_sizes():
    assert bin_trace(np.ones(100), 0).shape == (0,)
    assert bin_trace(np.zeros(0), 10).shape == (10,)
    assert np.all(np.isfinite(bin_trace(np.ones(3), 50)))


# ── Region binning ────────────────────────────────────────────────────────


def test_bin_regions_uses_any_so_short_flags_survive():
    mask = np.zeros(4000, dtype=bool)
    mask[1234] = True
    binned = bin_regions(mask, 10)
    assert binned[3]
    assert binned.sum() == 1


def test_bin_regions_degenerate_sizes():
    assert bin_regions(np.ones(10, dtype=bool), 0).shape == (0,)
    assert bin_regions(np.zeros(0, dtype=bool), 5).shape == (5,)


# ── Normalisation ─────────────────────────────────────────────────────────


def test_normalise_is_shared_across_animals():
    """Per-animal scaling would make a calm animal's noise look like a
    troubled animal's spikes. The comparison is the point of the view."""
    values = np.zeros((2, 100))
    values[0] = 1.0            # calm animal, small constant
    values[1] = 100.0          # troubled animal, large constant

    out = normalise(values)
    assert out[0].max() < out[1].max()


def test_normalise_is_bounded_and_finite_with_nan():
    values = np.array([[0.0, np.nan, 5.0, 10.0]])
    out = normalise(values)
    assert np.all(np.isfinite(out))
    assert out.min() >= 0.0 and out.max() <= 1.0


def test_normalise_survives_a_constant_metric():
    """A metric that never varies must not divide by zero."""
    out = normalise(np.full((2, 50), 7.0))
    assert np.all(np.isfinite(out))


def test_normalise_clips_an_extreme_outlier():
    """One huge value must not flatten every other trace to the baseline."""
    values = np.concatenate([np.linspace(0, 1, 999), [1e9]]).reshape(1, -1)
    out = normalise(values)
    assert out[0, :999].max() == pytest.approx(1.0, abs=1e-6)
    assert out[0, -1] == pytest.approx(1.0)


def test_normalise_empty_input():
    assert normalise(np.full((2, 5), np.nan)).shape == (2, 5)


# ── Spans ─────────────────────────────────────────────────────────────────


def test_spans_finds_contiguous_runs():
    mask = np.array([0, 1, 1, 0, 0, 1, 0], dtype=bool)
    assert spans(mask) == [(1, 3), (5, 6)]


def test_spans_handles_edges():
    assert spans(np.array([1, 1, 0, 1], dtype=bool)) == [(0, 2), (3, 4)]
    assert spans(np.ones(4, dtype=bool)) == [(0, 4)]


def test_spans_empty_cases():
    assert spans(np.zeros(5, dtype=bool)) == []
    assert spans(np.zeros(0, dtype=bool)) == []


# ── Viewport ──────────────────────────────────────────────────────────────

from diplomat.wx_gui.track_ribbon import (  # noqa: E402
    FIT_ALL_LIMIT, SLIDER_STEPS, ZOOM_PRESETS, frames_to_slider,
    slider_to_frames,
)


def test_presets_cover_close_working_and_whole():
    labels = [lbl for lbl, _ in ZOOM_PRESETS]
    assert labels == ["10 s", "5 min", "Fit all"]
    assert ZOOM_PRESETS[-1][1] == 0          # 0 seconds means fit everything


def test_slider_top_means_fit_all():
    assert slider_to_frames(SLIDER_STEPS, 100000, 25.0) == 0


def test_slider_is_monotonic():
    n, fps = 1_080_000, 25.0
    sizes = [slider_to_frames(p, n, fps) for p in range(0, SLIDER_STEPS, 50)]
    assert sizes == sorted(sizes)


def test_slider_spends_its_travel_usefully():
    """Logarithmic, not linear: the useful range runs from seconds to hours, and
    a linear slider would put every workable window in its first 1%."""
    n, fps = 1_080_000, 25.0
    quarter = slider_to_frames(SLIDER_STEPS // 4, n, fps)
    half = slider_to_frames(SLIDER_STEPS // 2, n, fps)
    # A linear map would make the half-way point half the recording.
    assert half < n / 10
    assert quarter < half


def test_slider_round_trips_through_frames():
    n, fps = 1_080_000, 25.0
    for pos in (0, 137, 500, 862, SLIDER_STEPS):
        frames = slider_to_frames(pos, n, fps)
        assert frames_to_slider(frames, n, fps) == pos


def test_slider_never_returns_a_degenerate_window():
    for n in (10, 1000, 500000):
        for pos in (0, 1, 250):
            frames = slider_to_frames(pos, n, fps=25.0)
            assert frames == 0 or frames >= 2


def test_fit_all_limit_is_a_frame_count():
    assert isinstance(FIT_ALL_LIMIT, int) and FIT_ALL_LIMIT > 0


class _Ribbon:
    """The viewport maths, lifted off the widget so it needs no display."""

    from diplomat.wx_gui.track_ribbon import TrackRibbon

    view_span = TrackRibbon.view_span
    _centre_on_location = TrackRibbon._centre_on_location

    def __init__(self, n_frames, view_frames, start=0, location=0):
        self._n_frames = n_frames
        self._view_frames = view_frames
        self._view_start = start
        self._location = location
        self.invalidated = 0

    def _invalidate(self):
        self.invalidated += 1


def test_view_span_covers_everything_when_unwindowed():
    assert _Ribbon(1000, 0).view_span() == (0, 1000)
    assert _Ribbon(1000, 5000).view_span() == (0, 1000)


def test_view_span_is_clamped_to_the_recording():
    r = _Ribbon(1000, 100, start=9999)
    start, end = r.view_span()
    assert (start, end) == (900, 1000)


def test_view_span_never_starts_before_zero():
    r = _Ribbon(1000, 100, start=-50)
    assert r.view_span()[0] == 0


def test_centring_puts_the_playhead_mid_window():
    r = _Ribbon(10000, 200, location=5000)
    r._centre_on_location()
    start, end = r.view_span()
    assert start <= 5000 < end
    assert abs((start + end) // 2 - 5000) <= 1


def test_centring_at_the_start_does_not_go_negative():
    r = _Ribbon(10000, 200, location=10)
    r._centre_on_location()
    assert r.view_span()[0] == 0


def test_centring_at_the_end_keeps_a_full_window():
    r = _Ribbon(10000, 200, location=9995)
    r._centre_on_location()
    start, end = r.view_span()
    assert end == 10000
    assert end - start == 200


def test_recentring_invalidates_the_render_cache():
    """Moving the window changes what must be binned; a stale cache would draw
    the previous window's data under the new playhead."""
    r = _Ribbon(10000, 200, location=5000)
    r._centre_on_location()
    assert r.invalidated == 1


# ── Windows narrower than the panel ───────────────────────────────────────


def test_short_window_fills_the_panel_width():
    """A 10-second window is far fewer frames than the panel is pixels wide.
    Padding the remainder with zeros drew a short trace followed by a flat
    line to the edge; the data must be stretched across the panel instead."""
    row = np.linspace(1.0, 2.0, 250)          # 250 frames, 1500 columns
    out = bin_trace(row, 1500)
    assert out.shape == (1500,)
    assert out[-1] > 0.0, "right-hand columns must carry data, not padding"
    assert out[0] == pytest.approx(1.0, abs=1e-6)
    assert out[-1] == pytest.approx(2.0, abs=1e-2)


def test_short_window_is_monotonic_when_the_data_is():
    out = bin_trace(np.linspace(0.0, 10.0, 120), 900)
    assert np.all(np.diff(out) >= -1e-9)


def test_short_window_regions_reach_the_panel_edge():
    mask = np.zeros(200, dtype=bool)
    mask[-5:] = True
    out = bin_regions(mask, 1200)
    assert out[-1], "a flag at the end of the window must render at the edge"
    assert not out[0]


def test_equal_frames_and_columns_is_identity():
    row = np.arange(64, dtype=float)
    assert np.allclose(bin_trace(row, 64), row)
