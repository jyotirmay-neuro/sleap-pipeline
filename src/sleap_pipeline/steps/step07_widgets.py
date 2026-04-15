"""Custom Qt widgets for the Step 9 track review/correction tool.

Provides:
- TimelineWidget: swimlane view of all tracks with breakpoint markers
- BreakpointListWidget: severity-sorted, filterable breakpoint table
- InstancePanelWidget: per-frame instance info and quick-action buttons
- EditToolbar: undo/redo, save, change counter
"""

import logging
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from PyQt5.QtCore import Qt, QRectF, pyqtSignal
from PyQt5.QtGui import QColor, QPainter, QPen, QBrush, QFont, QPainterPath
from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QTableWidget, QTableWidgetItem, QComboBox, QHeaderView,
    QSplitter, QFrame, QAbstractItemView, QSizePolicy,
    QSpinBox, QCheckBox, QGroupBox, QScrollArea,
)


# ── Colour helpers ──────────────────────────────────────────────────────────


def hex_to_qcolor(hex_str: str) -> QColor:
    h = hex_str.lstrip("#")
    return QColor(int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


_SEVERITY_COLORS = {
    3: QColor(220, 40, 40),     # CRITICAL — red
    2: QColor(230, 160, 30),    # HIGH — orange
    1: QColor(200, 200, 50),    # MEDIUM — yellow
    0: QColor(100, 180, 100),   # LOW — green
}

_SEVERITY_LABELS = {3: "CRITICAL", 2: "HIGH", 1: "MEDIUM", 0: "LOW"}


# ── TimelineWidget ──────────────────────────────────────────────────────────


class TimelineWidget(QWidget):
    """Swimlane timeline showing track occupancy and breakpoint markers.

    Displays one horizontal bar per track identity, coloured bars for
    frames where the track is present, gaps as empty space. Breakpoint
    markers (triangles) are drawn on the timeline.

    Signals
    -------
    frame_clicked(int)
        Emitted when the user clicks on the timeline to navigate.
    """

    frame_clicked = pyqtSignal(int)

    def __init__(self, n_frames: int, n_tracks: int,
                 track_colours: List[str],
                 parent: QWidget = None) -> None:
        super().__init__(parent)
        self.n_frames = max(n_frames, 1)
        self.n_tracks = n_tracks
        self.track_colours = [
            hex_to_qcolor(c) for c in track_colours[:n_tracks]
        ]
        # Pad if fewer colours than tracks
        while len(self.track_colours) < n_tracks:
            self.track_colours.append(QColor(180, 180, 180))

        self._occupancy: Optional[np.ndarray] = None  # (n_tracks, n_frames) bool
        self._breakpoints: List[Tuple[int, int, str]] = []  # (frame, severity, desc)
        self._current_frame = 0

        self.setMinimumHeight(60)
        self.setMaximumHeight(200)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)

        # Margins
        self._left_margin = 70  # space for track labels
        self._right_margin = 10
        self._top_margin = 5
        self._bottom_margin = 20  # space for frame numbers

    def set_occupancy(self, tracks: np.ndarray) -> None:
        """Update occupancy from tracks array (n_frames, n_tracks, n_nodes, 2)."""
        n_frames, n_tracks = tracks.shape[:2]
        # Keep scaling factors in sync with the data
        self.n_frames = max(n_frames, 1)
        self.n_tracks = n_tracks
        self._occupancy = np.zeros((n_tracks, n_frames), dtype=bool)
        for t in range(n_tracks):
            # Track is present if any node has finite x AND y
            has_x = ~np.isnan(tracks[:, t, :, 0])
            has_y = ~np.isnan(tracks[:, t, :, 1])
            self._occupancy[t] = np.any(has_x & has_y, axis=1)
        self.update()

    def set_breakpoints(self, breakpoints: List[Tuple[int, int, str]]) -> None:
        """Set breakpoint markers: list of (frame, severity_int, description)."""
        self._breakpoints = breakpoints
        self.update()

    def set_current_frame(self, frame: int) -> None:
        self._current_frame = frame
        self.update()

    def paintEvent(self, event) -> None:
        if self._occupancy is None:
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w = self.width()
        h = self.height()

        timeline_w = w - self._left_margin - self._right_margin
        timeline_h = h - self._top_margin - self._bottom_margin
        if timeline_w <= 0 or timeline_h <= 0:
            p.end()
            return

        n_tracks = min(self.n_tracks, self._occupancy.shape[0])
        row_h = max(timeline_h / max(n_tracks, 1), 4)

        # Draw track swimlanes
        font = QFont("Segoe UI", 8)
        p.setFont(font)
        for t in range(n_tracks):
            y = self._top_margin + t * row_h
            col = self.track_colours[t]

            # Track label
            p.setPen(QPen(col))
            p.drawText(
                0, int(y), self._left_margin - 5, int(row_h),
                Qt.AlignRight | Qt.AlignVCenter, f"Track {t}")

            # Draw occupancy bars
            occ = self._occupancy[t]
            bar_col = QColor(col)
            bar_col.setAlpha(180)
            p.setPen(Qt.NoPen)
            p.setBrush(QBrush(bar_col))

            # Find contiguous occupied ranges for efficient drawing
            in_range = False
            start_f = 0
            for f in range(len(occ)):
                if occ[f] and not in_range:
                    start_f = f
                    in_range = True
                elif not occ[f] and in_range:
                    x0 = self._left_margin + start_f / self.n_frames * timeline_w
                    x1 = self._left_margin + f / self.n_frames * timeline_w
                    # Ensure minimum 1px width so short ranges stay visible
                    bar_w = max(x1 - x0, 1.0)
                    p.drawRect(QRectF(x0, y + 1, bar_w, row_h - 2))
                    in_range = False
            if in_range:
                x0 = self._left_margin + start_f / self.n_frames * timeline_w
                x1 = self._left_margin + timeline_w
                bar_w = max(x1 - x0, 1.0)
                p.drawRect(QRectF(x0, y + 1, bar_w, row_h - 2))

        # Draw breakpoint markers at bottom
        marker_y = h - self._bottom_margin + 2
        for frame, severity, desc in self._breakpoints:
            x = self._left_margin + frame / self.n_frames * timeline_w
            col = _SEVERITY_COLORS.get(severity, QColor(150, 150, 150))
            p.setPen(Qt.NoPen)
            p.setBrush(QBrush(col))
            # Small triangle marker
            path = QPainterPath()
            path.moveTo(x - 3, marker_y + 8)
            path.lineTo(x + 3, marker_y + 8)
            path.lineTo(x, marker_y)
            path.closeSubpath()
            p.drawPath(path)

        # Draw current frame indicator
        cx = self._left_margin + self._current_frame / self.n_frames * timeline_w
        p.setPen(QPen(QColor(255, 255, 255, 200), 2))
        p.drawLine(int(cx), self._top_margin, int(cx), h - self._bottom_margin)

        # Frame number labels
        p.setPen(QPen(QColor(150, 150, 150)))
        p.setFont(QFont("Segoe UI", 7))
        for frac in [0, 0.25, 0.5, 0.75, 1.0]:
            f_num = int(frac * self.n_frames)
            x = self._left_margin + frac * timeline_w
            p.drawText(int(x) - 20, h - 3, f"{f_num}")

        p.end()

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.LeftButton:
            x = event.x() - self._left_margin
            timeline_w = self.width() - self._left_margin - self._right_margin
            if 0 <= x <= timeline_w and timeline_w > 0:
                frame = int(x / timeline_w * self.n_frames)
                frame = max(0, min(frame, self.n_frames - 1))
                self.frame_clicked.emit(frame)

    def mouseMoveEvent(self, event) -> None:
        if event.buttons() & Qt.LeftButton:
            x = event.x() - self._left_margin
            timeline_w = self.width() - self._left_margin - self._right_margin
            if 0 <= x <= timeline_w and timeline_w > 0:
                frame = int(x / timeline_w * self.n_frames)
                frame = max(0, min(frame, self.n_frames - 1))
                self.frame_clicked.emit(frame)


# ── BreakpointListWidget ───────────────────────────────────────────────────


class BreakpointListWidget(QWidget):
    """Scrollable, filterable table of detected breakpoints sorted by severity.

    Signals
    -------
    breakpoint_selected(int)
        Emitted with the frame number when a breakpoint row is clicked.
    """

    breakpoint_selected = pyqtSignal(int)

    def __init__(self, parent: QWidget = None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(2, 2, 2, 2)

        # Header with count and filter
        header = QHBoxLayout()
        self._count_label = QLabel("Breakpoints: 0")
        self._count_label.setStyleSheet("font-weight: bold;")
        header.addWidget(self._count_label)

        self._filter = QComboBox()
        self._filter.addItems(["All", "CRITICAL", "HIGH", "MEDIUM", "LOW"])
        self._filter.currentTextChanged.connect(self._apply_filter)
        header.addWidget(self._filter)
        layout.addLayout(header)

        # Table
        self._table = QTableWidget()
        self._table.setColumnCount(4)
        self._table.setHorizontalHeaderLabels(["Frame", "Track", "Type", "Severity"])
        self._table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self._table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self._table.setSelectionMode(QAbstractItemView.SingleSelection)
        self._table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self._table.cellClicked.connect(self._on_click)
        self._table.setAlternatingRowColors(True)
        layout.addWidget(self._table)

        self._all_breakpoints: List[Tuple[int, int, int, str]] = []
        # (frame, track_id, severity, description)

    def set_breakpoints(self, breakpoints: List[Tuple[int, int, int, str]]) -> None:
        """Set breakpoints: list of (frame, track_id, severity_int, description).

        Sorts by severity (descending) then frame (ascending).
        """
        self._all_breakpoints = sorted(
            breakpoints, key=lambda x: (-x[2], x[0]))
        self._count_label.setText(f"Breakpoints: {len(self._all_breakpoints)}")
        self._apply_filter(self._filter.currentText())

    def _apply_filter(self, text: str) -> None:
        if text == "All":
            filtered = self._all_breakpoints
        else:
            sev_map = {v: k for k, v in _SEVERITY_LABELS.items()}
            sev = sev_map.get(text, -1)
            filtered = [b for b in self._all_breakpoints if b[2] == sev]

        self._table.setRowCount(len(filtered))
        for row, (frame, track_id, severity, desc) in enumerate(filtered):
            self._table.setItem(row, 0, QTableWidgetItem(str(frame)))
            self._table.setItem(row, 1, QTableWidgetItem(str(track_id)))
            self._table.setItem(row, 2, QTableWidgetItem(desc))

            sev_item = QTableWidgetItem(_SEVERITY_LABELS.get(severity, "?"))
            sev_col = _SEVERITY_COLORS.get(severity, QColor(150, 150, 150))
            sev_item.setForeground(sev_col)
            self._table.setItem(row, 3, sev_item)

        # Store frame numbers for click lookup
        self._filtered_frames = [b[0] for b in filtered]

    def _on_click(self, row: int, col: int) -> None:
        if 0 <= row < len(self._filtered_frames):
            self.breakpoint_selected.emit(self._filtered_frames[row])

    def select_nearest(self, frame: int) -> None:
        """Select the breakpoint nearest to the given frame."""
        if not self._filtered_frames:
            return
        best_row = 0
        best_dist = abs(self._filtered_frames[0] - frame)
        for i, f in enumerate(self._filtered_frames):
            d = abs(f - frame)
            if d < best_dist:
                best_dist = d
                best_row = i
        self._table.selectRow(best_row)


# ── InstancePanelWidget ────────────────────────────────────────────────────


class InstancePanelWidget(QWidget):
    """Per-frame instance panel showing all tracks and quick-action buttons.

    Signals
    -------
    action_swap(int, int) — swap track_a, track_b from current frame forward
    action_delete(int) — delete track at current frame
    action_confirm(int) — mark track as reviewed at current frame
    action_interpolate(int) — interpolate gap for track
    action_assign(int, int) — reassign instance from track_a to track_b
    """

    action_swap = pyqtSignal(int, int)
    action_delete = pyqtSignal(int)
    action_confirm = pyqtSignal(int)
    action_interpolate = pyqtSignal(int)
    action_assign = pyqtSignal(int, int)

    def __init__(self, n_tracks: int, track_colours: List[str],
                 node_names: Optional[List[str]] = None,
                 parent: QWidget = None) -> None:
        super().__init__(parent)
        self.n_tracks = n_tracks
        self.track_colours = track_colours
        self.node_names = node_names or []

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)

        # Frame info
        self._frame_label = QLabel("Frame: 0 / 0")
        self._frame_label.setStyleSheet("font-weight: bold; font-size: 12px;")
        layout.addWidget(self._frame_label)

        # Node names header (auto-detected from data)
        if self.node_names:
            nodes_str = ", ".join(self.node_names)
            nodes_label = QLabel(f"Nodes: {nodes_str}")
            nodes_label.setWordWrap(True)
            nodes_label.setStyleSheet(
                "color: #999; font-size: 10px; margin-bottom: 4px;")
            layout.addWidget(nodes_label)

        # Instance rows (one per track)
        self._scroll = QScrollArea()
        self._scroll.setWidgetResizable(True)
        self._instance_container = QWidget()
        self._instance_layout = QVBoxLayout(self._instance_container)
        self._instance_layout.setContentsMargins(0, 0, 0, 0)
        self._scroll.setWidget(self._instance_container)
        layout.addWidget(self._scroll)

        self._track_rows: List[_TrackRow] = []
        for t in range(n_tracks):
            col = track_colours[t] if t < len(track_colours) else "#b0b0b0"
            row = _TrackRow(t, col, n_tracks)
            row.btn_delete.clicked.connect(lambda _, tid=t: self.action_delete.emit(tid))
            row.btn_confirm.clicked.connect(lambda _, tid=t: self.action_confirm.emit(tid))
            row.btn_interpolate.clicked.connect(lambda _, tid=t: self.action_interpolate.emit(tid))
            row.assign_combo.currentIndexChanged.connect(
                lambda idx, tid=t: self._on_assign(tid, idx))
            self._instance_layout.addWidget(row)
            self._track_rows.append(row)

        self._instance_layout.addStretch()

        # Scope control
        scope_group = QGroupBox("Edit Scope")
        scope_layout = QHBoxLayout(scope_group)
        self._scope_current = QPushButton("Current Frame")
        self._scope_future = QPushButton("Future Frames")
        self._scope_range = QPushButton("Custom Range")
        self._scope_current.setCheckable(True)
        self._scope_future.setCheckable(True)
        self._scope_range.setCheckable(True)
        self._scope_future.setChecked(True)
        self._scope_current.clicked.connect(lambda: self._set_scope("current"))
        self._scope_future.clicked.connect(lambda: self._set_scope("future"))
        self._scope_range.clicked.connect(lambda: self._set_scope("range"))
        scope_layout.addWidget(self._scope_current)
        scope_layout.addWidget(self._scope_future)
        scope_layout.addWidget(self._scope_range)
        layout.addWidget(scope_group)

        self._scope = "future"

        # Swap button
        swap_layout = QHBoxLayout()
        self._swap_a = QSpinBox()
        self._swap_a.setPrefix("A: ")
        self._swap_a.setRange(0, n_tracks - 1)
        self._swap_b = QSpinBox()
        self._swap_b.setPrefix("B: ")
        self._swap_b.setRange(0, n_tracks - 1)
        self._swap_b.setValue(min(1, n_tracks - 1))
        self._swap_btn = QPushButton("Swap A <-> B")
        self._swap_btn.clicked.connect(self._on_swap)
        swap_layout.addWidget(self._swap_a)
        swap_layout.addWidget(self._swap_b)
        swap_layout.addWidget(self._swap_btn)
        layout.addLayout(swap_layout)

    @property
    def scope(self) -> str:
        return self._scope

    def update_frame(self, frame: int, total_frames: int,
                     tracks: np.ndarray) -> None:
        """Update the panel for the current frame.

        Parameters
        ----------
        frame : int
        total_frames : int
        tracks : ndarray, shape (n_frames, n_tracks, n_nodes, 2)
        """
        self._frame_label.setText(f"Frame: {frame} / {total_frames - 1}")
        for t, row in enumerate(self._track_rows):
            if t < tracks.shape[1]:
                data = tracks[frame, t]
                present = np.any(~np.isnan(data[:, 0]))
                n_visible = int(np.sum(~np.isnan(data[:, 0])))
                n_nodes = data.shape[0]
                # Build tooltip showing which nodes are visible
                visible_names = []
                missing_names = []
                for ni in range(n_nodes):
                    name = (self.node_names[ni]
                            if ni < len(self.node_names)
                            else f"node_{ni}")
                    if np.isfinite(data[ni, 0]):
                        visible_names.append(name)
                    else:
                        missing_names.append(name)
                tooltip = ""
                if visible_names:
                    tooltip += "Visible: " + ", ".join(visible_names)
                if missing_names:
                    if tooltip:
                        tooltip += "\n"
                    tooltip += "Missing: " + ", ".join(missing_names)
                row.update_status(present, n_visible, n_nodes,
                                  tooltip=tooltip)
            else:
                row.update_status(False, 0, 0)

    def _set_scope(self, scope: str) -> None:
        self._scope = scope
        self._scope_current.setChecked(scope == "current")
        self._scope_future.setChecked(scope == "future")
        self._scope_range.setChecked(scope == "range")

    def _on_swap(self) -> None:
        a = self._swap_a.value()
        b = self._swap_b.value()
        if a != b:
            self.action_swap.emit(a, b)

    def _on_assign(self, from_track: int, combo_idx: int) -> None:
        # combo_idx 0 = current assignment (no change), 1+ = other tracks
        if combo_idx > 0:
            to_track = combo_idx - 1
            if to_track >= from_track:
                to_track += 1  # skip self in the combo list
            if to_track != from_track:
                self.action_assign.emit(from_track, to_track)
            # Reset combo so it can be reused without stale selection
            row = self._track_rows[from_track]
            row.assign_combo.blockSignals(True)
            row.assign_combo.setCurrentIndex(0)
            row.assign_combo.blockSignals(False)


class _TrackRow(QFrame):
    """Single track row in the instance panel."""

    def __init__(self, track_id: int, colour: str,
                 n_tracks: int, parent: QWidget = None) -> None:
        super().__init__(parent)
        self.track_id = track_id
        self.setFrameStyle(QFrame.StyledPanel)
        self.setStyleSheet(f"border-left: 4px solid {colour};")

        layout = QHBoxLayout(self)
        layout.setContentsMargins(6, 2, 4, 2)

        self._label = QLabel(f"Track {track_id}")
        self._label.setStyleSheet(f"color: {colour}; font-weight: bold;")
        self._label.setMinimumWidth(70)
        layout.addWidget(self._label)

        self._status = QLabel("—")
        self._status.setMinimumWidth(90)
        layout.addWidget(self._status)

        self.btn_confirm = QPushButton("✓")
        self.btn_confirm.setToolTip("Mark as reviewed")
        self.btn_confirm.setMaximumWidth(30)
        layout.addWidget(self.btn_confirm)

        self.btn_delete = QPushButton("✕")
        self.btn_delete.setToolTip("Delete from this frame")
        self.btn_delete.setMaximumWidth(30)
        layout.addWidget(self.btn_delete)

        self.btn_interpolate = QPushButton("⟿")
        self.btn_interpolate.setToolTip("Interpolate gap")
        self.btn_interpolate.setMaximumWidth(30)
        layout.addWidget(self.btn_interpolate)

        # Track assignment combo
        self.assign_combo = QComboBox()
        self.assign_combo.setToolTip("Reassign to track...")
        items = ["—"]
        for t in range(n_tracks):
            if t != track_id:
                items.append(f"→ Track {t}")
        self.assign_combo.addItems(items)
        self.assign_combo.setMaximumWidth(100)
        layout.addWidget(self.assign_combo)

    def update_status(self, present: bool, n_visible: int,
                      n_nodes: int, tooltip: str = "") -> None:
        if present:
            self._status.setText(f"{n_visible}/{n_nodes} nodes")
            self._status.setStyleSheet("color: #c0c0c0;")
            self._status.setToolTip(tooltip)
            self.btn_delete.setEnabled(True)
            self.btn_confirm.setEnabled(True)
        else:
            self._status.setText("absent")
            self._status.setStyleSheet("color: #606060;")
            self._status.setToolTip("Track not present at this frame")
            self.btn_delete.setEnabled(False)
            self.btn_confirm.setEnabled(False)


# ── EditToolbar ─────────────────────────────────────────────────────────────


class EditToolbar(QWidget):
    """Toolbar with undo/redo, save, and change counter.

    Signals
    -------
    undo_clicked()
    redo_clicked()
    save_clicked()
    """

    undo_clicked = pyqtSignal()
    redo_clicked = pyqtSignal()
    save_clicked = pyqtSignal()

    def __init__(self, parent: QWidget = None) -> None:
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(4, 2, 4, 2)

        self._undo_btn = QPushButton("Undo (Ctrl+Z)")
        self._undo_btn.clicked.connect(self.undo_clicked)
        layout.addWidget(self._undo_btn)

        self._redo_btn = QPushButton("Redo (Ctrl+Y)")
        self._redo_btn.clicked.connect(self.redo_clicked)
        layout.addWidget(self._redo_btn)

        layout.addStretch()

        self._change_label = QLabel("Changes: 0")
        self._change_label.setStyleSheet("font-weight: bold;")
        layout.addWidget(self._change_label)

        self._save_btn = QPushButton("Save Corrections")
        self._save_btn.setStyleSheet(
            "background-color: #2d8c4e; color: white; font-weight: bold; "
            "padding: 4px 12px;")
        self._save_btn.clicked.connect(self.save_clicked)
        layout.addWidget(self._save_btn)

    def update_state(self, n_changes: int,
                     can_undo: bool, can_redo: bool) -> None:
        self._change_label.setText(f"Changes: {n_changes}")
        self._undo_btn.setEnabled(can_undo)
        self._redo_btn.setEnabled(can_redo)
        self._save_btn.setEnabled(n_changes > 0)


# ── HelpWidget ─────────────────────────────────────────────────────────────


class HelpWidget(QWidget):
    """Scrollable help panel describing all features and shortcuts.

    Toggle visibility with the H key in the napari viewer.
    """

    def __init__(self, parent: QWidget = None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        content = QLabel(_HELP_HTML)
        content.setWordWrap(True)
        content.setTextFormat(Qt.RichText)
        content.setStyleSheet("padding: 6px; font-size: 11px;")
        scroll.setWidget(content)
        layout.addWidget(scroll)
        self.setMinimumWidth(320)


_HELP_HTML = """\
<h2 style="color:#58a6ff">Track Review &amp; Correction — Help</h2>

<h3 style="color:#79c0ff">Workflow</h3>
<ol>
<li>Browse frames using the napari slider or timeline clicks.</li>
<li>Use breakpoint navigation (<b>N</b>/<b>P</b>) to jump to detected issues.</li>
<li>Fix issues using the panel buttons or by dragging points directly.</li>
<li>Save with <b>Ctrl+S</b> when satisfied. Close napari to finish.</li>
<li>This step can be re-opened multiple times. In the TUI, type
    <b>done 8</b> when you are fully satisfied with the tracks.</li>
</ol>

<h3 style="color:#79c0ff">Keyboard Shortcuts</h3>
<table cellpadding="3">
<tr><td><b>N</b></td><td>Next breakpoint (severity-sorted)</td></tr>
<tr><td><b>P</b></td><td>Previous breakpoint</td></tr>
<tr><td><b>Ctrl+N</b></td><td>Next spatial jump</td></tr>
<tr><td><b>Ctrl+P</b></td><td>Previous spatial jump</td></tr>
<tr><td><b>Ctrl+T</b></td><td>Quick swap tracks 0 &lt;-&gt; 1 (forward)</td></tr>
<tr><td><b>Ctrl+Z</b></td><td>Undo last edit</td></tr>
<tr><td><b>Ctrl+Y</b></td><td>Redo</td></tr>
<tr><td><b>Ctrl+S</b></td><td>Save corrections to .slp file</td></tr>
<tr><td><b>H</b></td><td>Toggle this help panel</td></tr>
</table>

<h3 style="color:#79c0ff">Editing Points</h3>
<p>Select a <b>Track N</b> layer in the napari layer list, then switch
to <em>Select</em> mode (arrow icon in the napari toolbar, or press
<b>3</b>). Click and drag points to reposition them. Changes are
automatically recorded and can be undone.</p>

<h3 style="color:#79c0ff">Instance Panel (right)</h3>
<p>Shows all tracks at the current frame with their node visibility.</p>
<ul>
<li><b>&#10003;</b> — mark track as reviewed (visual confirmation)</li>
<li><b>&#10005;</b> — delete track data over the selected scope</li>
<li><b>&#10230;</b> — interpolate the nearest gap for this track</li>
<li><b>&rarr; Track N</b> dropdown — reassign this instance to another
    track identity</li>
</ul>

<h3 style="color:#79c0ff">Edit Scope</h3>
<p>Controls which frames are affected by delete / swap / assign:</p>
<ul>
<li><b>Current Frame</b> — only the displayed frame</li>
<li><b>Future Frames</b> — from current frame to end of video</li>
</ul>

<h3 style="color:#79c0ff">Swap Tracks</h3>
<p>Use the A / B spinboxes at the bottom of the Instance panel to
select two track IDs, then press <b>Swap A &lt;-&gt; B</b>. This
exchanges the identity labels over the selected scope.</p>

<h3 style="color:#79c0ff">Timeline (bottom)</h3>
<p>Horizontal bars show where each track has data (coloured) vs gaps
(empty). Coloured triangles mark breakpoints by severity:</p>
<ul>
<li style="color:#dc2828"><b>Red</b> — CRITICAL: probable ID swap</li>
<li style="color:#e6a01e"><b>Orange</b> — HIGH: spatial jump</li>
<li style="color:#c8c832"><b>Yellow</b> — MEDIUM: tracking gap</li>
<li style="color:#64b464"><b>Green</b> — LOW: track entry/exit</li>
</ul>
<p>Click anywhere on the timeline to jump to that frame.</p>

<h3 style="color:#79c0ff">Breakpoint List (left)</h3>
<p>All detected issues sorted by severity. Click a row to jump to
that frame. Use the dropdown to filter by severity level.</p>

<h3 style="color:#79c0ff">Saving</h3>
<p>Press <b>Ctrl+S</b> or click <em>Save Corrections</em>. The
original .slp is backed up automatically. Corrected frames get
user-Instance objects with from_predicted links for SLEAP
compatibility.</p>
"""
