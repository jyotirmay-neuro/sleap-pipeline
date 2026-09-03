"""A configurable, detachable panel of tracking-quality metrics.

DIPLOMAT ships one line per scoring engine, each the maximum across every
animal. That answers "is this frame bad?" but not "which animal is bad?", and
the second question is the one that decides where to look and what to fix. On
a six-animal recording a single spiking line is nearly unreadable: every animal
contributes to it and none can be told apart.

This panel keeps the aggregate as the default view, and lets you break any
metric down per animal, choose which animals and metrics to show, and pop the
whole thing out into its own window (useful on a second monitor, since the
editor's own layout is shared with the video and has little vertical room).

The editor's canonical ``score_displays`` list is deliberately *not* touched by
any of this — breakpoint navigation and score updating keep working off it
exactly as before. Per-animal rows are an additional, view-only layer drawn
from cached matrices.

Added for the sleap-tracking-pipeline; see src/diplomat/VENDORED.md.
"""

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
import wx
from wx.lib.scrolledpanel import ScrolledPanel

from diplomat.wx_gui.probability_displayer import ProbabilityDisplayer

# Aggregate rows use the widget's own default colour; per-animal rows are tinted
# to match the animal's colour in the video, so a spike in the panel and a dot
# on the video read as the same animal without cross-referencing a legend.
AGGREGATE = -1

# Per-animal rows multiply quickly (metrics x animals), so they are drawn
# shorter than the aggregate rows they expand.
COMPACT_ROW_HEIGHT = 30

COMBINED = "combined"
PER_ANIMAL = "per_animal"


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


@dataclass(frozen=True)
class Row:
    """One line to draw: a metric, and either one animal or the aggregate."""

    engine: str
    body: int          # AGGREGATE, or a zero-based animal index

    @property
    def is_aggregate(self) -> bool:
        return self.body == AGGREGATE

    def label(self, body_labels: Optional[Sequence[str]] = None) -> str:
        if self.is_aggregate:
            return self.engine
        if body_labels is not None and 0 <= self.body < len(body_labels):
            name = body_labels[self.body]
        else:
            name = f"Body {self.body + 1}"
        # Engine names are long ("Maximum Jump in Standard Deviations"); leading
        # with the animal keeps the part that differs between rows readable when
        # the label is clipped.
        return f"{name} — {self.engine}"


def build_rows(
    engines: Sequence[str],
    bodies: Sequence[int],
    mode: str,
) -> List[Row]:
    """Decide which lines to draw.

    Ordered metric-major so every animal's version of one metric sits together;
    comparing animals on the same metric is the common reading, and comparing
    metrics for one animal is not.
    """
    if mode == COMBINED:
        return [Row(e, AGGREGATE) for e in engines]

    rows: List[Row] = []
    for e in engines:
        for b in bodies:
            rows.append(Row(e, b))
    return rows


class MetricsPanel(wx.Panel):
    """Metric rows with per-animal breakdown, filtering and pop-out.

    Parameters
    ----------
    parent : wx.Window
    score_displays : sequence of ScoreEngineDisplayer
        The editor's live displays. Read for aggregate data and names only.
    num_bodies : int
        Number of tracked animals.
    per_body_provider : callable
        ``name -> ndarray (frames, num_bodies) or None``. Called at most once
        per engine; the result is cached. Returning None means that engine
        cannot attribute a score to an individual animal, and it is then only
        offered in combined mode.
    body_labels : sequence of str, optional
    body_colours : sequence of wx.Colour, optional
    on_seek : callable, optional
        Called with a frame index when a row is clicked.
    """

    def __init__(
        self,
        parent: wx.Window,
        score_displays: Sequence,
        num_bodies: int,
        per_body_provider: Callable[[str], Optional[np.ndarray]],
        body_labels: Optional[Sequence[str]] = None,
        body_colours: Optional[Sequence[wx.Colour]] = None,
        on_seek: Optional[Callable[[int], None]] = None,
        allow_popout: bool = True,
        **kwargs,
    ):
        super().__init__(parent, **kwargs)
        self._allow_popout = allow_popout

        self._score_displays = list(score_displays)
        self._num_bodies = int(num_bodies)
        self._provider = per_body_provider
        self._body_labels = list(body_labels) if body_labels else None
        self._body_colours = list(body_colours) if body_colours else None
        self._on_seek = on_seek

        self._cache: Dict[str, Optional[np.ndarray]] = {}
        self._widgets: List[ProbabilityDisplayer] = []
        self._rows: List[Row] = []
        self._detached: Optional[wx.Frame] = None
        self._dock_target: Optional[wx.Sizer] = None

        self._engine_names = [d.get_name() for d in self._score_displays]

        outer = wx.BoxSizer(wx.VERTICAL)
        outer.Add(self._build_controls(), 0, wx.EXPAND | wx.ALL, 3)

        self._summary = wx.StaticText(self, label="")
        self._summary.SetForegroundColour(
            wx.SystemSettings.GetColour(wx.SYS_COLOUR_GRAYTEXT))
        outer.Add(self._summary, 0, wx.LEFT | wx.BOTTOM, 6)

        self._scroll = ScrolledPanel(self, style=wx.VSCROLL)
        self._scroll_sizer = wx.BoxSizer(wx.VERTICAL)
        self._scroll.SetSizer(self._scroll_sizer)
        self._scroll.SetAutoLayout(True)
        outer.Add(self._scroll, 1, wx.EXPAND)

        self.SetSizer(outer)
        self.rebuild()

    # ── Controls ──────────────────────────────────────────────────────────

    def _build_controls(self) -> wx.Sizer:
        bar = wx.BoxSizer(wx.HORIZONTAL)

        self._mode = wx.Choice(self, choices=["All animals combined",
                                              "Per animal"])
        self._mode.SetSelection(0)
        self._mode.SetToolTip(
            "Combined shows one line per metric, the worst animal at each "
            "frame — the classic view. Per animal splits each metric so you "
            "can see which animal is responsible.")
        self._mode.Bind(wx.EVT_CHOICE, lambda e: self.rebuild())
        bar.Add(wx.StaticText(self, label="View:"), 0,
                wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 3)
        bar.Add(self._mode, 0, wx.RIGHT, 10)

        self._metric_btn = wx.Button(self, label="Metrics ▾")
        self._metric_btn.Bind(wx.EVT_BUTTON, self._on_pick_metrics)
        bar.Add(self._metric_btn, 0, wx.RIGHT, 4)

        self._animal_btn = wx.Button(self, label="Animals ▾")
        self._animal_btn.Bind(wx.EVT_BUTTON, self._on_pick_animals)
        bar.Add(self._animal_btn, 0, wx.RIGHT, 10)

        self._popout = wx.Button(self, label="Pop out")
        self._popout.SetToolTip("Move this panel into its own window.")
        self._popout.Bind(wx.EVT_BUTTON, lambda e: self.toggle_detached())
        bar.Add(self._popout, 0)
        # Already in its own window: there is nowhere to pop out to.
        self._popout.Show(self._allow_popout)

        bar.AddStretchSpacer(1)

        # Everything starts selected, so the default view is exactly the
        # aggregate-per-metric layout this panel replaces.
        self._selected_metrics = set(self._engine_names)
        self._selected_bodies = set(range(self._num_bodies))
        return bar

    def _on_pick_metrics(self, event: wx.Event) -> None:
        choices = self._engine_names
        if not choices:
            return
        dlg = wx.MultiChoiceDialog(self, "Metrics to display:", "Metrics",
                                   choices)
        dlg.SetSelections([i for i, c in enumerate(choices)
                           if c in self._selected_metrics])
        if dlg.ShowModal() == wx.ID_OK:
            picked = {choices[i] for i in dlg.GetSelections()}
            # An empty panel looks broken and there is no way back from it
            # except this dialog, so refuse to deselect everything.
            self._selected_metrics = picked or set(choices)
            self.rebuild()
        dlg.Destroy()

    def _on_pick_animals(self, event: wx.Event) -> None:
        choices = [self._label_for(b) for b in range(self._num_bodies)]
        if not choices:
            return
        dlg = wx.MultiChoiceDialog(self, "Animals to display:", "Animals",
                                   choices)
        dlg.SetSelections(sorted(self._selected_bodies))
        if dlg.ShowModal() == wx.ID_OK:
            picked = set(dlg.GetSelections())
            self._selected_bodies = picked or set(range(self._num_bodies))
            self.rebuild()
        dlg.Destroy()

    def _label_for(self, body: int) -> str:
        if self._body_labels and 0 <= body < len(self._body_labels):
            return self._body_labels[body]
        return f"Body {body + 1}"

    # ── Data ──────────────────────────────────────────────────────────────

    def _per_body(self, engine: str) -> Optional[np.ndarray]:
        """Per-animal matrix for an engine, computed once and cached."""
        if engine not in self._cache:
            try:
                self._cache[engine] = self._provider(engine)
            except Exception:
                # A metric that cannot decompose must not take the panel down
                # with it; it simply stays combined-only.
                self._cache[engine] = None
        return self._cache[engine]

    def _display_for(self, engine: str):
        for d in self._score_displays:
            if d.get_name() == engine:
                return d
        return None

    def _row_data(self, row: Row) -> Optional[np.ndarray]:
        disp = self._display_for(row.engine)
        if disp is None:
            return None
        if row.is_aggregate:
            return np.asarray(disp.get_data(), dtype=float)

        mat = self._per_body(row.engine)
        if mat is None or row.body >= mat.shape[1]:
            return None
        return np.asarray(mat[:, row.body], dtype=float)

    def _row_bad(self, row: Row, data: np.ndarray) -> np.ndarray:
        disp = self._display_for(row.engine)
        if disp is None:
            return np.array([], dtype=np.int64)
        if row.is_aggregate:
            return np.asarray(disp.get_bad_locations(), dtype=np.int64)
        # Re-thresholding the animal's own line keeps its markers consistent
        # with the threshold spinner the user sees for that metric.
        try:
            return np.asarray(disp.compute_bad_indexes(data), dtype=np.int64)
        except Exception:
            return np.array([], dtype=np.int64)

    # ── Layout ────────────────────────────────────────────────────────────

    def rebuild(self) -> None:
        """Recompute which rows to show and redraw them."""
        mode = COMBINED if self._mode.GetSelection() == 0 else PER_ANIMAL
        engines = [e for e in self._engine_names if e in self._selected_metrics]
        bodies = sorted(self._selected_bodies)

        if mode == PER_ANIMAL:
            # Engines that cannot decompose still deserve a line; show their
            # aggregate rather than dropping them silently.
            rows: List[Row] = []
            for e in engines:
                if self._per_body(e) is None:
                    rows.append(Row(e, AGGREGATE))
                else:
                    rows.extend(Row(e, b) for b in bodies)
        else:
            rows = build_rows(engines, bodies, COMBINED)

        self._rows = rows
        self._scroll_sizer.Clear(delete_windows=True)
        self._widgets = []

        for row in rows:
            data = self._row_data(row)
            if data is None:
                continue
            widget = ProbabilityDisplayer(
                self._scroll,
                data=data,
                bad_locations=self._row_bad(row, data),
                text=row.label(self._body_labels),
                height=(ProbabilityDisplayer.DEF_HEIGHT if row.is_aggregate
                        else COMPACT_ROW_HEIGHT),
            )
            if not row.is_aggregate and self._body_colours:
                colour = self._body_colours[row.body % len(self._body_colours)]
                widget.SetForegroundColour(colour)
                widget.set_accent_colour(colour)
            self._scroll_sizer.Add(widget, 0, wx.EXPAND)
            self._widgets.append(widget)

        self._scroll.SetupScrolling(scroll_x=False)
        self._scroll.Layout()
        self.Layout()

        n_animals = len(bodies) if mode == PER_ANIMAL else self._num_bodies
        self._summary.SetLabel(
            f"{len(self._widgets)} line(s) · {len(engines)} metric(s) · "
            f"{n_animals} animal(s)")

    def set_location(self, frame: int) -> None:
        """Move every row's playhead. Safe to call from the editor's tick."""
        for w in self._widgets:
            w.set_location(frame)
            w.Refresh()

    def refresh_data(self) -> None:
        """Drop cached per-animal matrices and redraw.

        Call after frame passes re-run: the underlying poses changed, so every
        cached matrix is stale.
        """
        self._cache.clear()
        self.rebuild()

    # ── Dock / detach ─────────────────────────────────────────────────────

    def toggle_detached(self) -> None:
        """Move between the editor's layout and a standalone window."""
        if self._detached is None:
            self.detach()
        else:
            self.dock()

    def detach(self) -> None:
        if self._detached is not None:
            return
        host = self.GetParent()
        self._dock_target = host.GetSizer() if host is not None else None

        frame = wx.Frame(
            self.GetTopLevelParent(), title="Tracking Metrics",
            size=(900, 420),
            style=_float_style(parent),
        )
        self.Reparent(frame)
        sizer = wx.BoxSizer(wx.VERTICAL)
        sizer.Add(self, 1, wx.EXPAND)
        frame.SetSizer(sizer)
        # Closing the window docks the panel again rather than destroying it —
        # destroying would take the editor's metrics away with no way back.
        frame.Bind(wx.EVT_CLOSE, lambda e: self.dock())
        frame.Show()

        self._detached = frame
        self._popout.SetLabel("Dock")
        if self._dock_target is not None:
            self._dock_target.Layout()
        host_top = self.GetTopLevelParent()
        if host_top is not None:
            host_top.Layout()

    def dock(self) -> None:
        if self._detached is None:
            return
        frame, self._detached = self._detached, None
        target = self._dock_target

        if target is not None:
            parent = target.GetContainingWindow()
            self.Reparent(parent)
            target.Add(self, 1, wx.EXPAND)
            target.Layout()

        self._popout.SetLabel("Pop out")
        frame.Destroy()
        top = self.GetTopLevelParent()
        if top is not None:
            top.Layout()


class MetricsFrame(wx.Frame):
    """A standalone window hosting a :class:`MetricsPanel`.

    Closing hides rather than destroys, so the toolbar can toggle it and the
    chosen metrics, animals and view mode survive.
    """

    def __init__(self, parent: wx.Window, *args, title: str = "Tracking Metrics",
                 **kwargs):
        super().__init__(
            parent, title=title, size=(960, 500),
            style=_float_style(parent),
        )
        self.panel = MetricsPanel(self, *args, allow_popout=False, **kwargs)
        sizer = wx.BoxSizer(wx.VERTICAL)
        sizer.Add(self.panel, 1, wx.EXPAND)
        self.SetSizer(sizer)
        self.Bind(wx.EVT_CLOSE, self._on_close)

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
