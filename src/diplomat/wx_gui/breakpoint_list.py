"""A ranked worklist of frames that need attention.

DIPLOMAT already computes per-frame scores and draws them as a graph beneath
the video, with Alt+Left/Right to step to the next flagged frame. That is good
for browsing but poor for *working through* a video: you cannot see how many
problems remain, which are worst, or which you have already dealt with.

This panel offers two ways to rank the work, because they answer different
questions:

**Detector severity** turns the editor's own scores into a sorted table. It
reflects where the *tracker* is least confident.

**Metric damage** ranks by how many trajectory-frames each problem corrupts.
Model confidence and scientific impact are not the same thing: a hesitant
frame in the middle of a stationary animal barely moves any statistic, while a
silent identity swap corrupts everything downstream of it. Since the goal is
usually the best data for the least time, this mode also reports where to stop
— and separates damage a reviewer *cannot* repair (animals the detector never
found) from damage they can, so nobody spends an afternoon on frames that hold
nothing to correct.

Added for the sleap-tracking-pipeline; see src/diplomat/VENDORED.md.
"""

from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np
import wx

from diplomat.wx_gui import triage
from diplomat.wx_gui.score_lib import ScoreEngineDisplayer

# Severity is relative to the spread of flagged scores in the video rather than
# absolute: engines report on different scales (entropy vs standard deviations),
# and what counts as "bad" differs between recordings.
SEVERITY_LABELS = ("minor", "moderate", "severe")
SEVERITY_COLOURS = (
    wx.Colour(0x44, 0x66, 0x00),
    wx.Colour(0xB0, 0x6A, 0x00),
    wx.Colour(0xC0, 0x20, 0x20),
)

MODE_SEVERITY = "Detector severity"
MODE_DAMAGE = "Metric damage"

# (label, width) per mode.
COLUMNS = {
    MODE_SEVERITY: (("Frame", 70), ("Severity", 85), ("Score", 85),
                    ("Detector", 300)),
    MODE_DAMAGE: (("Frame", 70), ("Impact", 80), ("Cumulative", 90),
                  ("Type", 80), ("What is wrong", 300)),
}

# Unfixable rows are shown but greyed: the damage is real and worth seeing,
# yet there is nothing on screen for a reviewer to drag.
UNFIXABLE_COLOUR = wx.Colour(0x88, 0x88, 0x88)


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


class Breakpoint:
    """One flagged frame from one scoring engine."""

    __slots__ = ("frame", "engine", "score", "severity", "resolved")

    def __init__(self, frame: int, engine: str, score: float, severity: int):
        self.frame = int(frame)
        self.engine = engine
        self.score = float(score)
        self.severity = int(severity)
        self.resolved = False


def collect_breakpoints(
    score_displays: Sequence[ScoreEngineDisplayer],
) -> List[Breakpoint]:
    """Build the worklist from the editor's score displays.

    Severity comes from each engine's own distribution of flagged scores, split
    at the 50th and 80th percentiles. Comparing engines on a shared absolute
    scale would be meaningless, since they do not share units.
    """
    out: List[Breakpoint] = []

    for disp in score_displays:
        try:
            name = disp.get_name()
            data = np.asarray(disp.get_data(), dtype=float)
            bad = np.asarray(disp.get_bad_locations(), dtype=np.int64)
        except Exception:
            continue

        bad = bad[(bad >= 0) & (bad < len(data))]
        if bad.size == 0:
            continue

        scores = data[bad]
        finite = np.isfinite(scores)
        bad, scores = bad[finite], scores[finite]
        if bad.size == 0:
            continue

        if scores.size >= 5:
            mid, high = np.percentile(scores, [50, 80])
        else:
            mid = high = np.inf     # too few to rank; call them all minor

        for frame, score in zip(bad, scores):
            severity = 2 if score >= high else (1 if score >= mid else 0)
            out.append(Breakpoint(int(frame), name, float(score), severity))

    # Worst first, then in playback order so equal-severity work reads top to
    # bottom as you scrub through the video.
    out.sort(key=lambda b: (-b.severity, b.frame))
    return out


class BreakpointList(wx.Frame):
    """Floating worklist of flagged frames, rankable two ways.

    Deliberately a separate top-level window rather than a docked pane: the
    editor's splitter layout is shared with the video and score graph, and a
    detachable list can sit on a second monitor while you work.

    Parameters
    ----------
    parent : wx.Window
    score_displays : sequence of ScoreEngineDisplayer
        Live displays from the editor; re-read on every refresh.
    on_jump : callable
        Called with a frame index when a row is activated.
    poses_provider : callable, optional
        ``() -> (poses, anchor_part)`` where poses is
        ``(frames, bodies, parts, 3)``. Required for damage ranking; without
        it that mode is not offered.
    """

    def __init__(
        self,
        parent: wx.Window,
        score_displays: Sequence[ScoreEngineDisplayer],
        on_jump: Callable[[int], None],
        poses_provider: Optional[Callable[[], Tuple[np.ndarray, int]]] = None,
        on_apply_fix: Optional[Callable[[triage.Issue], bool]] = None,
        title: str = "Breakpoints",
    ):
        super().__init__(
            parent, title=title, size=(720, 620),
            style=_float_style(parent),
        )
        self._score_displays = score_displays
        self._on_jump = on_jump
        self._poses_provider = poses_provider
        self._on_apply_fix = on_apply_fix
        self._all: List[Breakpoint] = []
        self._shown: List[Breakpoint] = []
        self._issues: List[triage.Issue] = []
        self._shown_issues: List[triage.Issue] = []
        self._cum: List[float] = []
        self._total_tf = 0
        self._done_frames = set()

        panel = wx.Panel(self)
        outer = wx.BoxSizer(wx.VERTICAL)

        # ── Ranking mode ──────────────────────────────────────────────────
        modes = [MODE_SEVERITY]
        if poses_provider is not None:
            modes.append(MODE_DAMAGE)
        top = wx.BoxSizer(wx.HORIZONTAL)
        top.Add(wx.StaticText(panel, label="Rank by:"), 0,
                wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 4)
        self._mode_choice = wx.Choice(panel, choices=modes)
        self._mode_choice.SetSelection(len(modes) - 1)   # damage when available
        self._mode_choice.SetToolTip(
            "Detector severity ranks by where the tracker is least confident. "
            "Metric damage ranks by how much trajectory each problem corrupts "
            "— usually the better guide to what is worth your time.")
        self._mode_choice.Bind(wx.EVT_CHOICE, lambda e: self.refresh())
        top.Add(self._mode_choice, 0, wx.RIGHT, 12)

        self._hide_unfixable = wx.CheckBox(panel, label="Fixable only")
        self._hide_unfixable.SetValue(True)
        self._hide_unfixable.SetToolTip(
            "Hide long gaps where the detector never found the animal. There "
            "is nothing to correct in those frames — they need a better model "
            "or more training data, not review time.")
        self._hide_unfixable.Bind(wx.EVT_CHECKBOX, lambda e: self._apply_filters())
        top.Add(self._hide_unfixable, 0, wx.ALIGN_CENTER_VERTICAL)
        outer.Add(top, 0, wx.EXPAND | wx.ALL, 6)

        # ── Filters ───────────────────────────────────────────────────────
        controls = wx.BoxSizer(wx.HORIZONTAL)
        controls.Add(wx.StaticText(panel, label="Detector:"), 0,
                     wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 4)
        self._engine_choice = wx.Choice(panel, choices=["All"])
        self._engine_choice.SetSelection(0)
        self._engine_choice.Bind(wx.EVT_CHOICE, lambda evt: self._apply_filters())
        controls.Add(self._engine_choice, 1, wx.EXPAND | wx.RIGHT, 8)

        self._hide_resolved = wx.CheckBox(panel, label="Hide done")
        self._hide_resolved.Bind(wx.EVT_CHECKBOX, lambda evt: self._apply_filters())
        controls.Add(self._hide_resolved, 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 8)

        refresh = wx.Button(panel, label="Refresh")
        refresh.SetToolTip("Recompute the list from the current tracking. "
                           "Do this after re-running frame passes.")
        refresh.Bind(wx.EVT_BUTTON, lambda evt: self.refresh())
        controls.Add(refresh, 0)
        outer.Add(controls, 0, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.BOTTOM, 6)

        # ── List ──────────────────────────────────────────────────────────
        self._list = wx.ListCtrl(
            panel, style=wx.LC_REPORT | wx.LC_SINGLE_SEL | wx.BORDER_SUNKEN)
        self._list.Bind(wx.EVT_LIST_ITEM_ACTIVATED, self._on_activate)
        self._list.Bind(wx.EVT_LIST_ITEM_SELECTED, self._on_activate)
        outer.Add(self._list, 1, wx.EXPAND | wx.LEFT | wx.RIGHT, 6)

        # ── Status + actions ──────────────────────────────────────────────
        self._status = wx.StaticText(panel, label="No breakpoints.")
        outer.Add(self._status, 0, wx.ALL, 6)

        actions = wx.BoxSizer(wx.HORIZONTAL)
        mark = wx.Button(panel, label="Mark done")
        mark.SetToolTip("Mark the selected frame as dealt with. This only "
                        "affects this list, never the tracking data.")
        mark.Bind(wx.EVT_BUTTON, self._on_mark_done)
        actions.Add(mark, 0, wx.RIGHT, 6)

        clear = wx.Button(panel, label="Clear done")
        clear.Bind(wx.EVT_BUTTON, self._on_clear_done)
        actions.Add(clear, 0, wx.RIGHT, 12)

        self._fix_btn = wx.Button(panel, label="Apply fix")
        self._fix_btn.SetToolTip(
            "Repair the selected issue directly. For an identity swap this "
            "exchanges the two animals from that frame onward — the same "
            "operation as the Swap Identities dialog, with the pair and frame "
            "already chosen. Undoable.")
        self._fix_btn.Bind(wx.EVT_BUTTON, self._on_apply_fix_clicked)
        self._fix_btn.Enable(False)
        actions.Add(self._fix_btn, 0)
        outer.Add(actions, 0, wx.LEFT | wx.RIGHT | wx.BOTTOM, 6)

        panel.SetSizer(outer)

        # Closing hides rather than destroys, so the toolbar can toggle it and
        # the "done" marks survive.
        self.Bind(wx.EVT_CLOSE, self._on_close)

        self.refresh()

    # ── Mode ──────────────────────────────────────────────────────────────

    @property
    def mode(self) -> str:
        return self._mode_choice.GetStringSelection() or MODE_SEVERITY

    def _set_columns(self) -> None:
        self._list.ClearAll()
        for col, (label, width) in enumerate(COLUMNS[self.mode]):
            self._list.InsertColumn(col, label, width=width)

    # ── Data ──────────────────────────────────────────────────────────────

    def refresh(self) -> None:
        """Rebuild from the current tracking, preserving which rows were done."""
        damage = self.mode == MODE_DAMAGE
        self._engine_choice.Enable(not damage)
        self._hide_unfixable.Enable(damage)

        if damage:
            self._refresh_damage()
        else:
            self._refresh_severity()

    def _refresh_severity(self) -> None:
        previously_done = {(b.frame, b.engine) for b in self._all if b.resolved}
        self._all = collect_breakpoints(self._score_displays)
        for b in self._all:
            if (b.frame, b.engine) in previously_done or b.frame in self._done_frames:
                b.resolved = True

        engines = sorted({b.engine for b in self._all})
        selected = self._engine_choice.GetStringSelection()
        self._engine_choice.Set(["All", *engines])
        if selected in ("All", *engines):
            self._engine_choice.SetStringSelection(selected)
        else:
            self._engine_choice.SetSelection(0)

        self._apply_filters()

    def _refresh_damage(self) -> None:
        self._issues = []
        self._total_tf = 0
        if self._poses_provider is None:
            self._apply_filters()
            return
        try:
            poses, anchor = self._poses_provider()
        except Exception:
            poses, anchor = None, 0
        if poses is None:
            self._apply_filters()
            return

        self._issues = triage.analyse(poses, anchor_part=anchor)
        for issue in self._issues:
            if issue.frame in self._done_frames:
                issue.resolved = True
        self._total_tf = triage.total_trajectory_frames(poses)
        self._apply_filters()

    def _apply_filters(self) -> None:
        if self.mode == MODE_DAMAGE:
            hide_done = self._hide_resolved.GetValue()
            fixable_only = self._hide_unfixable.GetValue()
            self._shown_issues = [
                i for i in self._issues
                if not (hide_done and i.resolved)
                and not (fixable_only and not i.actionable)
            ]
            self._cum = triage.cumulative_impact(self._shown_issues,
                                                 max(self._total_tf, 1))
        else:
            engine = self._engine_choice.GetStringSelection()
            hide_done = self._hide_resolved.GetValue()
            self._shown = [
                b for b in self._all
                if (engine in ("", "All") or b.engine == engine)
                and not (hide_done and b.resolved)
            ]
        self._populate()

    def _populate(self) -> None:
        self._set_columns()
        if getattr(self, "_fix_btn", None) is not None:
            self._fix_btn.Enable(False)
        if self.mode == MODE_DAMAGE:
            self._populate_damage()
        else:
            self._populate_severity()

    def _populate_severity(self) -> None:
        for row, b in enumerate(self._shown):
            idx = self._list.InsertItem(row, str(b.frame))
            self._list.SetItem(idx, 1, SEVERITY_LABELS[b.severity])
            self._list.SetItem(idx, 2, f"{b.score:.4g}")
            self._list.SetItem(idx, 3, b.engine)
            self._list.SetItemTextColour(
                idx, wx.Colour(0x90, 0x90, 0x90) if b.resolved
                else SEVERITY_COLOURS[b.severity])

        done = sum(1 for b in self._all if b.resolved)
        if not self._all:
            self._status.SetLabel(
                "No frames flagged - nothing needs attention at the current "
                "detector thresholds.\nLower a threshold beneath the video, "
                "then press Refresh, to look harder.")
        elif not self._shown:
            self._status.SetLabel(
                f"All {len(self._all)} flagged frames are filtered out "
                f"({done} done). Clear the filters to see them.")
        else:
            self._status.SetLabel(
                f"{len(self._shown)} shown - {len(self._all)} total - {done} done")

    def _populate_damage(self) -> None:
        for row, issue in enumerate(self._shown_issues):
            idx = self._list.InsertItem(row, str(issue.frame))
            self._list.SetItem(idx, 1, f"{issue.impact:.0f}")
            self._list.SetItem(idx, 2, f"{self._cum[row] * 100:.1f}%")
            self._list.SetItem(idx, 3, issue.kind)
            self._list.SetItem(idx, 4, issue.detail)
            if issue.resolved:
                self._list.SetItemTextColour(idx, wx.Colour(0x90, 0x90, 0x90))
            elif not issue.actionable:
                self._list.SetItemTextColour(idx, UNFIXABLE_COLOUR)
            else:
                # Severity by rank: the top of a damage-ranked list is where
                # the time goes, regardless of absolute score.
                self._list.SetItemTextColour(
                    idx, SEVERITY_COLOURS[2 if row < 5 else (1 if row < 20 else 0)])

        if not self._issues:
            self._status.SetLabel(
                "No problems detected in the tracking.\nIf that looks wrong, "
                "check that Step 4 ran with enough coverage.")
        elif not self._shown_issues:
            self._status.SetLabel(
                f"All {len(self._issues)} issues are filtered out. "
                "Clear the filters to see them.")
        else:
            self._status.SetLabel(
                triage.effort_summary(self._issues, max(self._total_tf, 1)))

    # ── Events ────────────────────────────────────────────────────────────

    def _selected_frame(self) -> Optional[int]:
        idx = self._list.GetFirstSelected()
        if idx < 0:
            return None
        if self.mode == MODE_DAMAGE:
            if idx < len(self._shown_issues):
                return self._shown_issues[idx].frame
        elif idx < len(self._shown):
            return self._shown[idx].frame
        return None

    def _selected_issue(self) -> Optional[triage.Issue]:
        if self.mode != MODE_DAMAGE:
            return None
        idx = self._list.GetFirstSelected()
        if 0 <= idx < len(self._shown_issues):
            return self._shown_issues[idx]
        return None

    def _update_fix_button(self) -> None:
        issue = self._selected_issue()
        # Only swaps have a mechanical repair. A teleport needs a human to say
        # where the animal actually was, and a gap has nothing to move.
        self._fix_btn.Enable(
            self._on_apply_fix is not None
            and issue is not None
            and issue.kind == triage.SWAP
            and not issue.resolved)

    def _on_activate(self, event: wx.Event) -> None:
        frame = self._selected_frame()
        if frame is not None:
            self._on_jump(frame)
        self._update_fix_button()
        event.Skip()

    def _on_apply_fix_clicked(self, event: wx.Event) -> None:
        issue = self._selected_issue()
        if issue is None or self._on_apply_fix is None:
            return
        try:
            applied = self._on_apply_fix(issue)
        except Exception as exc:
            wx.MessageBox(f"Could not apply the fix: {exc}", "Fix failed",
                          wx.OK | wx.ICON_ERROR)
            return
        if applied:
            issue.resolved = True
            self._done_frames.add(issue.frame)
            # The tracks changed, so every other issue was computed against
            # data that no longer exists.
            self.refresh()

    def _on_mark_done(self, event: wx.Event) -> None:
        frame = self._selected_frame()
        if frame is None:
            return
        # Mark every entry for this frame: the user has looked at the frame,
        # not at one detector's or one detector kind's opinion of it.
        self._done_frames.add(frame)
        for other in self._all:
            if other.frame == frame:
                other.resolved = True
        for issue in self._issues:
            if issue.frame == frame:
                issue.resolved = True
        self._apply_filters()

    def _on_clear_done(self, event: wx.Event) -> None:
        self._done_frames.clear()
        for b in self._all:
            b.resolved = False
        for issue in self._issues:
            issue.resolved = False
        self._apply_filters()

    def _on_close(self, event: wx.Event) -> None:
        if event.CanVeto():
            event.Veto()
            self.Hide()
        else:
            self.Destroy()

    def toggle(self) -> None:
        """Show (refreshed) or hide the window."""
        if self.IsShown():
            self.Hide()
        else:
            self.refresh()
            self.Show()
            self.Raise()
