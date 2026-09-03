"""A per-animal timeline carrying every quality metric at once.

The score graphs answer "how bad is the current frame?", one aggregated line at
a time. They cannot answer "which animal is bad, on which measure, and for how
long?" — and on a multi-animal recording that is the question that decides
where the time goes.

Layout: one block per animal, and inside each block every metric is drawn as
its own trace. Colour encodes the **metric**, not the animal, and is identical
in every block — so reading down a column compares one metric across animals,
and reading across a block compares metrics within an animal. Traces are drawn
as lines with no fill, because filled areas occlude each other as soon as more
than one metric shares a block.

Flagged spans are marked twice over: a light wash of the metric's own colour
across the span, plus a solid bar on a per-metric row beneath the traces. The
wash alone is ambiguous once two metrics flag overlapping spans — the bars give
each metric its own lane, so overlaps stay readable.

Added for the sleap-tracking-pipeline; see src/diplomat/VENDORED.md.
"""

from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence

import warnings

import numpy as np
import wx

BLOCK_HEIGHT = 46          # trace area per animal
BAR_HEIGHT = 3             # one marker lane per metric
BAR_GAP = 1
BLOCK_GAP = 6
LABEL_WIDTH = 78
TOP_PAD = 6

GRID_COLOUR = wx.Colour(0xEA, 0xEA, 0xEA)
BLOCK_BG = wx.Colour(0xFA, 0xFA, 0xFA)
PLAYHEAD_COLOUR = wx.Colour(0x1A, 0x1A, 0x1A)

# Metric colours: fixed by metric, reused in every animal's block. Chosen to
# stay distinguishable when overlaid as thin lines.
METRIC_PALETTE = [
    wx.Colour(0x2B, 0x6C, 0xB0),      # blue
    wx.Colour(0xE0, 0x6C, 0x00),      # orange
    wx.Colour(0x2E, 0x8B, 0x45),      # green
    wx.Colour(0x8E, 0x44, 0xAD),      # purple
    wx.Colour(0xC0, 0x39, 0x2B),      # red
    wx.Colour(0x16, 0xA0, 0x85),      # teal
]


def _float_style(parent) -> int:
    """Frame style, floating above the parent only when there is one.

    wxMSW asserts on wxFRAME_FLOAT_ON_PARENT with a null parent, which would
    take out any caller that hosts these windows standalone (tests, demos, or
    a future non-editor host).
    """
    style = wx.DEFAULT_FRAME_STYLE
    if parent is not None:
        style |= wx.FRAME_FLOAT_ON_PARENT
    return style


def _wash(colour: wx.Colour, amount: float = 0.86) -> wx.Colour:
    """A pale version of a metric's colour, for shading its flagged spans."""
    return wx.Colour(
        int(colour.Red() + (255 - colour.Red()) * amount),
        int(colour.Green() + (255 - colour.Green()) * amount),
        int(colour.Blue() + (255 - colour.Blue()) * amount),
    )


@dataclass
class MetricTrace:
    """One metric, for every animal.

    Parameters
    ----------
    name : str
    values : ndarray, shape (bodies, frames)
        Raw metric values. NaN where the metric is undefined.
    regions : ndarray of bool, shape (bodies, frames), optional
        Frames this metric flags. Drawn as a wash plus a marker bar.
    colour : wx.Colour, optional
        Defaults to the metric's slot in METRIC_PALETTE.
    """

    name: str
    values: np.ndarray
    regions: Optional[np.ndarray] = None
    colour: Optional[wx.Colour] = None
    #: Draw only the wash and marker bar, no trace line. For layers that are
    #: an absence rather than a measurement - "not detected" as a 0/1 line
    #: carries no information but dominates the block.
    regions_only: bool = False
    #: Wash strength, 0..1 toward white. A layer that covers half the
    #: recording has to be fainter than one that flags a few spans, or it
    #: hides everything drawn on top of it.
    wash: float = 0.86


def normalise(values: np.ndarray, high_pct: float = 99.0) -> np.ndarray:
    """Scale a metric to 0..1 across *all* animals at once.

    Shared scaling is the point: normalising each animal separately would make
    a calm animal's noise look identical to a troubled animal's spikes, which
    is exactly the comparison this view exists to support.

    The top of the scale is a high percentile rather than the maximum, so one
    extreme outlier cannot flatten every other trace into the baseline.
    """
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return np.zeros_like(values, dtype=float)
    lo = float(finite.min())
    hi = float(np.percentile(finite, high_pct))
    if not np.isfinite(hi) or hi <= lo:
        hi = float(finite.max())
    if hi <= lo:
        return np.zeros_like(values, dtype=float)
    out = (values.astype(float) - lo) / (hi - lo)
    return np.clip(np.nan_to_num(out, nan=0.0), 0.0, 1.0)


def _stretch_index(n: int, width: int) -> np.ndarray:
    """Column -> frame index when the window holds fewer frames than pixels."""
    return np.minimum((np.arange(width) * n) // max(width, 1), n - 1)


def _reshape_bins(row: np.ndarray, width: int, fill):
    """Pad a row so it divides evenly into `width` bins, shaped (width, k).

    Equal-size bins let the whole reduction run as one vectorised call. The
    per-column Python loop this replaces issued one `np.percentile` per pixel
    column, per metric, per animal — about 22k calls for a six-animal,
    four-metric view — on every repaint, and playback repaints every frame.
    """
    n = row.shape[-1]
    k = int(np.ceil(n / width))
    pad = width * k - n
    if pad:
        row = np.concatenate([row, np.full(pad, fill, dtype=row.dtype)])
    return row.reshape(width, k)


def bin_trace(row: np.ndarray, width: int, pct: float = 90.0) -> np.ndarray:
    """Reduce one animal's per-frame metric to `width` columns.

    A high percentile, not the maximum: each column spans many frames, and on
    a noisy measure the per-column maximum is an outlier nearly every time, so
    maximum-binning saturates every column and draws a solid band instead of a
    trace. A high percentile keeps real spikes visible while letting quiet
    stretches read as quiet. Not the mean either — that would bury the spikes
    this view exists to show.
    """
    n = row.shape[-1]
    if width <= 0 or n == 0:
        return np.zeros(max(width, 0), dtype=float)

    # NaN means the animal is absent, which contributes no movement, so it is
    # zeroed before reducing. Doing it here also lets the reduction below use
    # a partial sort, which np.nanpercentile cannot.
    row = np.nan_to_num(np.asarray(row, dtype=float), nan=0.0)
    if n <= width:
        # Fewer frames than pixels: stretch, do not pad. Padding leaves the
        # right-hand columns at zero, which draws a real 10-second window as a
        # short trace followed by a flat line to the edge of the panel.
        return row[_stretch_index(n, width)]

    binned = _reshape_bins(row, width, 0.0)

    k = binned.shape[1]
    if k == 1:
        return binned[:, 0]
    # np.partition, not np.percentile: percentile fully sorts every bin and
    # measured 3.9 s for a single repaint's worth of binning. A partial sort
    # gives the identical order statistic in linear time.
    idx = int(np.clip(round(pct / 100.0 * (k - 1)), 0, k - 1))
    return np.partition(binned, idx, axis=1)[:, idx]


def bin_regions(row: np.ndarray, width: int) -> np.ndarray:
    """Reduce a per-frame boolean mask to `width` columns with `any`."""
    n = row.shape[-1]
    if width <= 0 or n == 0:
        return np.zeros(max(width, 0), dtype=bool)
    row = np.asarray(row, dtype=bool)
    if n <= width:
        return row[_stretch_index(n, width)]
    return _reshape_bins(row, width, False).any(axis=1)


def spans(mask: np.ndarray) -> List[tuple]:
    """Contiguous True runs as (start, end_exclusive) pairs."""
    if mask.size == 0:
        return []
    padded = np.concatenate(([False], mask.astype(bool), [False]))
    edges = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1)
    return list(zip(starts.tolist(), ends.tolist()))


class TrackRibbon(wx.Panel):
    """Per-animal blocks of overlaid metric traces, with a synced playhead."""

    def __init__(
        self,
        parent: wx.Window,
        body_labels: Sequence[str],
        on_seek: Optional[Callable[[int], None]] = None,
        **kwargs,
    ):
        super().__init__(parent, **kwargs)
        self._labels = list(body_labels)
        self._on_seek = on_seek
        self._traces: List[MetricTrace] = []
        self._n_frames = 0
        self._location = 0
        self._visible = set()
        # Viewport into the timeline. Showing a whole recording at once is only
        # useful for short ones: a 12-hour session is ~1.1M frames, so a single
        # screen-width would average over ~1200 frames per column and the trace
        # would carry no information at all. 0 means "fit everything".
        self._view_start = 0
        self._view_frames = 0
        self._follow = True
        self._scaled = {}
        # Binned columns for the current window. The playhead moves every frame
        # during playback and would otherwise re-bin the whole view each time.
        self._render_cache = None
        self._cache_key = None
        self._static_bmp = None
        self._static_key = None

        self.SetMinSize(wx.Size(420, self.natural_height()))
        self.SetBackgroundStyle(wx.BG_STYLE_PAINT)
        self.Bind(wx.EVT_PAINT, self._on_paint)
        self.Bind(wx.EVT_SIZE, lambda e: (self.Refresh(), e.Skip()))
        self.Bind(wx.EVT_LEFT_DOWN, self._on_click)
        self.Bind(wx.EVT_MOTION, self._on_motion)

    # ── Geometry ──────────────────────────────────────────────────────────

    def _bar_area(self) -> int:
        n = max(len(self._visible_traces()), 1)
        return n * (BAR_HEIGHT + BAR_GAP)

    def _block_height(self) -> int:
        return BLOCK_HEIGHT + self._bar_area()

    def natural_height(self) -> int:
        n = max(len(self._labels), 1)
        return TOP_PAD * 2 + n * (self._block_height() + BLOCK_GAP)

    def _plot_width(self) -> int:
        return max(self.GetClientSize().GetWidth() - LABEL_WIDTH - 8, 1)

    # ── Data ──────────────────────────────────────────────────────────────

    def set_traces(self, traces: Sequence[MetricTrace], n_frames: int) -> None:
        self._traces = []
        for i, t in enumerate(traces):
            if t.colour is None:
                t.colour = METRIC_PALETTE[i % len(METRIC_PALETTE)]
            self._traces.append(t)
        self._n_frames = int(n_frames)
        self._visible = {t.name for t in self._traces}
        self._scaled = {t.name: normalise(t.values) for t in self._traces}
        self._invalidate()
        self.SetMinSize(wx.Size(420, self.natural_height()))
        self.Refresh()

    def _invalidate(self) -> None:
        self._render_cache = None
        self._cache_key = None
        self._static_bmp = None
        self._static_key = None

    def set_visible(self, names: Sequence[str]) -> None:
        self._visible = set(names)
        self._invalidate()
        self.SetMinSize(wx.Size(420, self.natural_height()))
        self.Refresh()

    def _visible_traces(self) -> List[MetricTrace]:
        return [t for t in self._traces if t.name in self._visible]

    # ── Viewport ──────────────────────────────────────────────────────────

    def view_span(self) -> tuple:
        """(start, end) frame indices currently drawn."""
        if self._view_frames <= 0 or self._view_frames >= self._n_frames:
            return 0, self._n_frames
        start = int(np.clip(self._view_start, 0,
                            max(self._n_frames - self._view_frames, 0)))
        return start, start + self._view_frames

    @property
    def view_frames(self) -> int:
        """Frames per screen, or 0 when fitting the whole recording."""
        return self._view_frames

    def set_view(self, start: int, n_frames: int) -> None:
        self._view_start = max(int(start), 0)
        self._view_frames = max(int(n_frames), 0)
        self._invalidate()
        self.Refresh()

    def set_view_start(self, start: int) -> None:
        self._view_start = max(int(start), 0)
        self._invalidate()
        self.Refresh()

    def set_follow(self, follow: bool) -> None:
        """Whether the window recentres itself on the playhead."""
        self._follow = bool(follow)
        if self._follow:
            self._centre_on_location()

    def _centre_on_location(self) -> None:
        if self._view_frames <= 0 or self._view_frames >= self._n_frames:
            return
        self._invalidate()
        self._view_start = int(np.clip(
            self._location - self._view_frames // 2,
            0, max(self._n_frames - self._view_frames, 0)))

    def set_location(self, frame: int) -> None:
        if frame != self._location:
            self._location = int(frame)
            start, end = self.view_span()
            # Only chase the playhead when it leaves the window, so ordinary
            # playback does not make the view slide under the cursor.
            if self._follow and not (start <= self._location < end):
                self._centre_on_location()
                self._invalidate()
            self.Refresh()

    # ── Painting ──────────────────────────────────────────────────────────

    def _build_render_cache(self, width: int, v0: int, v1: int, traces: list):
        """Bin the visible window once per (window, width, metric set).

        Everything below the playhead is static until one of those changes, and
        the playhead moves every frame during playback, so binning on each
        repaint would rebin the whole window sixty times a second.
        """
        n_bodies = max((t.values.shape[0] for t in traces), default=0)
        rows = []
        for t in traces:
            scaled = self._scaled.get(t.name)
            per_body = []
            for b in range(n_bodies):
                ys = None
                if (not t.regions_only and scaled is not None
                        and b < scaled.shape[0]):
                    ys = bin_trace(scaled[b][v0:v1], width)
                cols = None
                if t.regions is not None and b < t.regions.shape[0]:
                    cols = bin_regions(t.regions[b][v0:v1], width)
                per_body.append((ys, cols))
            rows.append(per_body)
        return {"n_bodies": n_bodies, "rows": rows}

    def _on_paint(self, event: wx.Event) -> None:
        dc = wx.AutoBufferedPaintDC(self)

        traces = self._visible_traces()
        if not traces or self._n_frames == 0:
            dc.SetBackground(wx.Brush(self.GetBackgroundColour()))
            dc.Clear()
            dc.SetTextForeground(
                wx.SystemSettings.GetColour(wx.SYS_COLOUR_GRAYTEXT))
            dc.DrawText("No metrics loaded.", 8, TOP_PAD)
            return

        width = self._plot_width()
        v0, v1 = self.view_span()
        block_h = self._block_height()
        size = self.GetClientSize()

        # Only the playhead moves during playback. Re-drawing tens of thousands
        # of polyline points for that measured 136 ms a frame; blitting a
        # pre-rendered bitmap and stroking one line is a couple of milliseconds.
        key = (v0, v1, width, tuple(t.name for t in traces),
               size.GetWidth(), size.GetHeight())
        if self._static_bmp is None or self._static_key != key:
            self._static_bmp = self._render_static(traces, width, v0, v1,
                                                   block_h, size)
            self._static_key = key

        dc.DrawBitmap(self._static_bmp, 0, 0, False)

        n_bodies = self._render_cache["n_bodies"] if self._render_cache else 0
        if v1 > v0 and v0 <= self._location < v1:
            px = LABEL_WIDTH + int(
                (self._location - v0) / max(v1 - v0 - 1, 1) * (width - 1))
            dc.SetPen(wx.Pen(PLAYHEAD_COLOUR, 1))
            dc.DrawLine(px, 0, px, TOP_PAD + n_bodies * (block_h + BLOCK_GAP))

    def _render_static(self, traces, width, v0, v1, block_h, size):
        """Draw everything except the playhead into an off-screen bitmap."""
        bmp = wx.Bitmap(max(size.GetWidth(), 1), max(size.GetHeight(), 1))
        dc = wx.MemoryDC(bmp)
        dc.SetBackground(wx.Brush(self.GetBackgroundColour()))
        dc.Clear()

        key = (v0, v1, width, tuple(t.name for t in traces))
        if self._cache_key != key or self._render_cache is None:
            self._render_cache = self._build_render_cache(width, v0, v1, traces)
            self._cache_key = key
        cache = self._render_cache
        n_bodies = cache["n_bodies"]

        # Region-only layers are backdrops; painting them first keeps the
        # metric washes and traces legible on top of them.
        order = sorted(range(len(traces)), key=lambda i: not traces[i].regions_only)

        dc.SetFont(self.GetFont())

        for b in range(n_bodies):
            top = TOP_PAD + b * (block_h + BLOCK_GAP)
            trace_bottom = top + BLOCK_HEIGHT

            dc.SetPen(wx.Pen(GRID_COLOUR, 1))
            dc.SetBrush(wx.Brush(BLOCK_BG))
            dc.DrawRectangle(LABEL_WIDTH, top, width, BLOCK_HEIGHT)

            label = self._labels[b] if b < len(self._labels) else f"Body {b + 1}"
            dc.SetTextForeground(self.GetForegroundColour())
            dc.DrawText(label[:12], 4, top + BLOCK_HEIGHT // 2 - 8)

            # 1. Washes over flagged spans.
            for ti in order:
                t = traces[ti]
                cols = cache["rows"][ti][b][1]
                if cols is None:
                    continue
                shade = _wash(t.colour, t.wash)
                dc.SetPen(wx.Pen(shade, 1))
                dc.SetBrush(wx.Brush(shade))
                for s, e in spans(cols):
                    dc.DrawRectangle(LABEL_WIDTH + s, top + 1,
                                     max(e - s, 1), BLOCK_HEIGHT - 2)

            # 2. Traces.
            for ti, t in enumerate(traces):
                ys = cache["rows"][ti][b][0]
                if ys is None:
                    continue
                span = BLOCK_HEIGHT - 5
                heights = (trace_bottom - 2 - ys * span).astype(int)
                pts = [wx.Point(LABEL_WIDTH + c, int(heights[c]))
                       for c in range(len(heights))]
                dc.SetPen(wx.Pen(t.colour, 1))
                if len(pts) > 1:
                    dc.DrawLines(pts)

            # 3. Marker lanes: one row per metric directly beneath the block, so
            #    two metrics flagging the same span do not hide each other.
            for ti, t in enumerate(traces):
                cols = cache["rows"][ti][b][1]
                if cols is None:
                    continue
                bar_y = trace_bottom + 1 + ti * (BAR_HEIGHT + BAR_GAP)
                dc.SetPen(wx.Pen(t.colour, 1))
                dc.SetBrush(wx.Brush(t.colour))
                for s, e in spans(cols):
                    dc.DrawRectangle(LABEL_WIDTH + s, bar_y,
                                     max(e - s, 1), BAR_HEIGHT)

        dc.SelectObject(wx.NullBitmap)
        return bmp

    # ── Interaction ───────────────────────────────────────────────────────

    def _frame_at(self, x: int) -> Optional[int]:
        width = self._plot_width()
        if self._n_frames == 0 or x < LABEL_WIDTH:
            return None
        v0, v1 = self.view_span()
        frac = float(np.clip((x - LABEL_WIDTH) / max(width - 1, 1), 0.0, 1.0))
        return int(v0 + frac * max(v1 - v0 - 1, 0))

    def _on_click(self, event: wx.MouseEvent) -> None:
        frame = self._frame_at(event.GetX())
        if frame is not None and self._on_seek is not None:
            self._on_seek(frame)
        event.Skip()

    def _on_motion(self, event: wx.MouseEvent) -> None:
        frame = self._frame_at(event.GetX())
        self.SetToolTip("" if frame is None else f"Frame {frame}")
        event.Skip()



# Zoom presets, in seconds of recording per screen. "Fit all" is kept but is
# only meaningful for short sessions; anything long needs a real window.
ZOOM_SECONDS = [10, 30, 120, 300, 600, 1800, 3600]

# The three presets worth a dedicated button: close enough to read individual
# frames, a working window, and the whole recording.
ZOOM_PRESETS = [("10 s", 10), ("5 min", 300), ("Fit all", 0)]

# Slider resolution. The mapping is logarithmic because the useful range spans
# four orders of magnitude (10 s to 12 h) and a linear slider would spend
# nearly all its travel in the useless end.
SLIDER_STEPS = 1000
MIN_WINDOW_SECONDS = 2.0

# Above this many frames, fitting the whole recording on one screen averages so
# many frames into each pixel column that the traces stop meaning anything, so
# the view opens windowed instead.
FIT_ALL_LIMIT = 20000


def slider_to_frames(pos: int, n_frames: int, fps: float) -> int:
    """Map a slider position to a window size, logarithmically.

    The top of the travel means "fit everything"; a linear map would put every
    useful window in the first few percent of the slider.
    """
    if n_frames <= 0:
        return 0
    if pos >= SLIDER_STEPS:
        return 0                                     # fit all
    lo = max(MIN_WINDOW_SECONDS * fps, 2.0)
    hi = float(n_frames)
    if hi <= lo:
        return int(hi)
    frac = float(np.clip(pos / SLIDER_STEPS, 0.0, 1.0))
    return int(round(lo * (hi / lo) ** frac))


def frames_to_slider(frames: int, n_frames: int, fps: float) -> int:
    """Inverse of :func:`slider_to_frames`, for syncing the slider to presets."""
    if frames <= 0 or n_frames <= 0 or frames >= n_frames:
        return SLIDER_STEPS
    lo = max(MIN_WINDOW_SECONDS * fps, 2.0)
    hi = float(n_frames)
    if hi <= lo:
        return SLIDER_STEPS
    frac = np.log(max(frames, lo) / lo) / np.log(hi / lo)
    return int(round(float(np.clip(frac, 0.0, 1.0)) * SLIDER_STEPS))


class TrackRibbonFrame(wx.Frame):
    """Standalone window hosting a :class:`TrackRibbon`.

    Carries what the ribbon itself does not own: which metrics are shown, how
    much time fits on screen, and where in the recording that window sits.
    """

    def __init__(self, parent: wx.Window, body_labels, on_seek=None,
                 fps: float = 30.0, title: str = "Track Metrics"):
        super().__init__(parent, title=title, style=_float_style(parent))
        self._fps = float(fps) if fps and fps > 0 else 30.0

        outer = wx.Panel(self)
        sizer = wx.BoxSizer(wx.VERTICAL)

        self._legend_sizer = wx.BoxSizer(wx.HORIZONTAL)
        sizer.Add(self._legend_sizer, 0, wx.LEFT | wx.TOP | wx.RIGHT, 6)

        # -- Time controls ------------------------------------------------
        controls = wx.BoxSizer(wx.HORIZONTAL)
        controls.Add(wx.StaticText(outer, label="Zoom:"), 0,
                     wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 4)
        for label, secs in ZOOM_PRESETS:
            btn = wx.Button(outer, label=label, style=wx.BU_EXACTFIT)
            btn.Bind(wx.EVT_BUTTON,
                     lambda e, sec=secs: self._apply_seconds(sec))
            controls.Add(btn, 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 3)

        self._slider = wx.Slider(outer, value=SLIDER_STEPS, minValue=0,
                                 maxValue=SLIDER_STEPS, size=wx.Size(170, -1))
        self._slider.SetToolTip(
            "How much of the recording fits on screen. Logarithmic, because "
            "the useful range runs from a few seconds to many hours; the far "
            "right fits the whole recording.")
        self._slider.Bind(wx.EVT_SLIDER, lambda e: self._on_slider())
        controls.Add(self._slider, 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 12)

        self._follow = wx.CheckBox(outer, label="Follow playhead")
        self._follow.SetValue(True)
        self._follow.SetToolTip(
            "Scroll the window along when the playhead leaves it.")
        self._follow.Bind(
            wx.EVT_CHECKBOX,
            lambda e: self.ribbon.set_follow(self._follow.GetValue()))
        controls.Add(self._follow, 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 12)

        self._span_label = wx.StaticText(outer, label="")
        self._span_label.SetForegroundColour(
            wx.SystemSettings.GetColour(wx.SYS_COLOUR_GRAYTEXT))
        controls.Add(self._span_label, 0, wx.ALIGN_CENTER_VERTICAL)
        sizer.Add(controls, 0, wx.ALL, 6)

        # -- Ribbon, vertically scrolled for many animals ------------------
        self._scroll = wx.ScrolledWindow(outer, style=wx.VSCROLL)
        self._scroll.SetScrollRate(0, 12)
        self.ribbon = TrackRibbon(self._scroll, body_labels, on_seek)
        self._scroll.Bind(wx.EVT_SIZE, self._resize_ribbon)
        inner = wx.BoxSizer(wx.VERTICAL)
        inner.Add(self.ribbon, 1, wx.EXPAND)
        self._scroll.SetSizer(inner)
        sizer.Add(self._scroll, 1, wx.EXPAND | wx.LEFT | wx.RIGHT, 6)

        # -- Time scrollbar ------------------------------------------------
        self._time_bar = wx.ScrollBar(outer, style=wx.SB_HORIZONTAL)
        self._time_bar.Bind(wx.EVT_SCROLL, self._on_time_scroll)
        sizer.Add(self._time_bar, 0, wx.EXPAND | wx.LEFT | wx.RIGHT, 6)

        hint = wx.StaticText(
            outer, label="One block per animal - colour = metric - shaded span "
                         "and bar below = flagged - click a trace to seek")
        hint.SetForegroundColour(
            wx.SystemSettings.GetColour(wx.SYS_COLOUR_GRAYTEXT))
        sizer.Add(hint, 0, wx.LEFT | wx.TOP | wx.BOTTOM, 8)

        outer.SetSizer(sizer)
        frame_sizer = wx.BoxSizer(wx.VERTICAL)
        frame_sizer.Add(outer, 1, wx.EXPAND)
        self.SetSizer(frame_sizer)

        # SetClientSize, not SetSize: the height computed here is content
        # height and must not be eaten by the title bar and borders. The
        # constant covers the legend, the time controls, the horizontal
        # scrollbar and the hint line, all of which sit outside the ribbon --
        # underestimate it and the scrollbar lands off-screen, which hides the
        # only way to move through a long recording.
        self._fit_to_content()
        self.Bind(wx.EVT_CLOSE, self._on_close)

    # -- Data --------------------------------------------------------------

    def set_traces(self, traces, n_frames) -> None:
        self.ribbon.set_traces(traces, n_frames)
        self._build_legend()
        # Fit short recordings; open long ones on a workable window, because a
        # 12-hour session shown whole is a smear that teaches the user the view
        # is useless before they find the zoom control.
        default = 0 if n_frames <= FIT_ALL_LIMIT else int(600 * self._fps)
        self._set_window(min(default, n_frames) if default else 0)
        self._fit_to_content()
        self._resize_ribbon()

    def _fit_to_content(self) -> None:
        """Size the window to the ribbon, without running off the screen.

        Called again after traces arrive: at construction the ribbon has no
        traces yet, so its natural height is a placeholder, and sizing only
        once there leaves the time scrollbar below the bottom edge - which
        hides the only way to move through a long recording.
        """
        # Covers the legend, time controls, horizontal scrollbar and hint line,
        # all of which sit outside the ribbon itself.
        chrome = 186
        try:
            cap = int(wx.GetDisplaySize().GetHeight() * 0.85)
        except Exception:
            cap = 860
        self.SetClientSize(wx.Size(
            1040, min(self.ribbon.natural_height() + chrome, cap)))

    def _resize_ribbon(self, event=None) -> None:
        """Make the ribbon fill the scroller's width and its own natural height.

        Bound to the scroller's size event as well as called directly: the
        window is often resized after the traces are set, and a ribbon left at
        its old width draws the whole recording into a fraction of the panel.
        """
        width = max(self._scroll.GetClientSize().GetWidth(), 200)
        height = self.ribbon.natural_height()
        if (width, height) == getattr(self, "_last_ribbon_size", None):
            if event is not None:
                event.Skip()
            return
        self._last_ribbon_size = (width, height)

        self._scroll.SetVirtualSize(wx.Size(width, height))
        self.ribbon.SetSize(wx.Size(width, height))
        # Deliberately no Layout() here: this also runs from the scroller's own
        # size event, and laying the frame out again from inside it can bounce
        # size events back and forth indefinitely.
        if event is not None:
            event.Skip()

    def _build_legend(self) -> None:
        self._legend_sizer.Clear(delete_windows=True)
        parent = self._legend_sizer.GetContainingWindow()
        self._legend_sizer.Add(
            wx.StaticText(parent, label="Metrics:"), 0,
            wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 6)
        for t in self.ribbon._traces:
            box = wx.CheckBox(parent, label=t.name)
            box.SetValue(True)
            box.SetForegroundColour(t.colour)
            box.Bind(wx.EVT_CHECKBOX, lambda e: self._on_toggle())
            self._legend_sizer.Add(box, 0, wx.RIGHT, 12)
        self.Layout()

    def _on_toggle(self) -> None:
        names = [c.GetWindow().GetLabel()
                 for c in self._legend_sizer.GetChildren()
                 if isinstance(c.GetWindow(), wx.CheckBox)
                 and c.GetWindow().GetValue()]
        self.ribbon.set_visible(names)
        self._resize_ribbon()

    # -- Time --------------------------------------------------------------

    def _apply_seconds(self, seconds: float) -> None:
        """Set the window from a preset. 0 seconds means fit the recording."""
        n = self.ribbon._n_frames
        frames = 0 if seconds == 0 else min(int(seconds * self._fps), n)
        self._set_window(frames)

    def _on_slider(self) -> None:
        frames = slider_to_frames(
            self._slider.GetValue(), self.ribbon._n_frames, self._fps)
        self._set_window(frames, sync_slider=False)

    def _set_window(self, frames: int, sync_slider: bool = True) -> None:
        self.ribbon.set_view(self.ribbon._view_start, frames)
        self.ribbon._centre_on_location()
        if sync_slider:
            self._slider.SetValue(
                frames_to_slider(frames, self.ribbon._n_frames, self._fps))
        self._sync_time_bar()

    def _on_time_scroll(self, event: wx.Event) -> None:
        # Dragging the bar is an explicit request to look somewhere else, so
        # stop chasing the playhead until the user asks for it again.
        if self._follow.GetValue():
            self._follow.SetValue(False)
            self.ribbon.set_follow(False)
        self.ribbon.set_view_start(self._time_bar.GetThumbPosition())
        self._update_span_label()
        event.Skip()

    def _sync_time_bar(self) -> None:
        n = self.ribbon._n_frames
        window = self.ribbon.view_frames
        if window <= 0 or window >= n:
            self._time_bar.SetScrollbar(0, 1, 1, 1)
            self._time_bar.Enable(False)
        else:
            self._time_bar.Enable(True)
            self._time_bar.SetScrollbar(
                self.ribbon.view_span()[0], window, n, max(window // 2, 1))
        self._update_span_label()

    def _clock(self, frame: int) -> str:
        secs = int(frame / self._fps)
        return f"{secs // 3600:d}:{(secs % 3600) // 60:02d}:{secs % 60:02d}"

    def _update_span_label(self) -> None:
        v0, v1 = self.ribbon.view_span()
        if v1 <= v0:
            self._span_label.SetLabel("")
            return
        self._span_label.SetLabel(
            f"frames {v0}-{v1}   {self._clock(v0)}-{self._clock(v1)} "
            f"of {self._clock(self.ribbon._n_frames)}")

    def set_location(self, frame: int) -> None:
        """Move the playhead, scrolling the window if following is on."""
        self.ribbon.set_location(frame)
        self._sync_time_bar()

    def _on_close(self, event: wx.Event) -> None:
        if event.CanVeto():
            event.Veto()
            self.Hide()
        else:
            self.Destroy()

    def toggle(self) -> None:
        if self.IsShown():
            self.Hide()
        else:
            self.Show()
            self.Raise()
