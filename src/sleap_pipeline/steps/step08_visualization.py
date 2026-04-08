"""Step 9: Interactive track review and correction tool.

Provides a napari-based viewer with:
- Skeleton overlays and trajectory trails (napari Tracks layer)
- Track timeline swimlanes (custom Qt widget, docked bottom)
- Severity-sorted breakpoint list (custom Qt widget, docked left)
- Per-frame instance panel with quick-action buttons (docked right)
- Non-destructive change buffer with full undo/redo
- Keyboard shortcuts matching SLEAP/Argos conventions

Follows SLEAP data conventions:
- Corrections create Instance objects (user-labeled) with from_predicted
- Frames flagged for review use SuggestionFrame
- Saves corrected .slp files preserving SLEAP metadata

Breakpoint navigation concept adapted from Argos review tool
(https://github.com/subhacom/argos, GPL-3.0).
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Track analysis for breakpoint detection (enhanced with severity scoring)
# ---------------------------------------------------------------------------

class TrackAnalyzer:
    """Analyze tracks to identify frames of interest for rapid review.

    Enhanced with severity scoring to prioritise errors by their impact
    on downstream metrics (velocity, zone occupancy, inter-animal distance).

    Severity levels:
        CRITICAL (3): ID swaps — corrupt all per-animal metrics
        HIGH (2):     Spatial jumps — spike velocity, corrupt trajectory
        MEDIUM (1):   Gaps — affect zone occupancy, artificial immobility
        LOW (0):      Extra/missing tracks — less impactful
    """

    def __init__(self, tracks: np.ndarray, node_names: List[str],
                 jump_threshold: float = 200.0,
                 jump_max_frame_gap: int = 5,
                 anchor_node: str = "nose") -> None:
        self.tracks = tracks
        self.node_names = node_names
        self.n_frames, self.n_tracks, self.n_nodes, _ = tracks.shape
        self.jump_threshold = jump_threshold
        self.jump_max_frame_gap = jump_max_frame_gap

        try:
            self.anchor_idx = node_names.index(anchor_node)
        except (ValueError, AttributeError):
            self.anchor_idx = 0

        self._entry_frames: Dict[int, int] = {}
        self._exit_frames: Dict[int, int] = {}
        self._jump_frames: List[Tuple[int, int, float]] = []
        self._swap_frames: List[Tuple[int, int, int]] = []  # (frame, trackA, trackB)
        self._gap_starts: List[Tuple[int, int]] = []
        self._gap_ends: List[Tuple[int, int]] = []

        self._analyze()

    def _analyze(self) -> None:
        """Pre-compute entries, exits, jumps, swaps, and gaps."""
        anchor = self.anchor_idx
        for t in range(self.n_tracks):
            pos = self.tracks[:, t, anchor, :]
            valid = np.isfinite(pos[:, 0])

            if not np.any(valid):
                continue

            valid_indices = np.where(valid)[0]
            self._entry_frames[t] = int(valid_indices[0])
            self._exit_frames[t] = int(valid_indices[-1])

            # Detect jumps
            for i in range(1, len(valid_indices)):
                f_prev = valid_indices[i - 1]
                f_cur = valid_indices[i]
                if f_cur - f_prev > self.jump_max_frame_gap:
                    continue
                dx = pos[f_cur, 0] - pos[f_prev, 0]
                dy = pos[f_cur, 1] - pos[f_prev, 1]
                dist = np.sqrt(dx * dx + dy * dy)
                if dist > self.jump_threshold:
                    self._jump_frames.append((int(f_cur), t, float(dist)))

            # Detect gaps
            in_gap = False
            for f in range(int(valid_indices[0]), int(valid_indices[-1]) + 1):
                is_nan = not valid[f]
                if is_nan and not in_gap:
                    self._gap_starts.append((f, t))
                    in_gap = True
                elif not is_nan and in_gap:
                    self._gap_ends.append((f, t))
                    in_gap = False

        # Detect potential ID swaps (two tracks simultaneously jump toward
        # each other's previous position)
        self._detect_swaps()

        self._jump_frames.sort(key=lambda x: x[0])
        self._gap_starts.sort(key=lambda x: x[0])
        self._gap_ends.sort(key=lambda x: x[0])

    def _detect_swaps(self) -> None:
        """Detect probable ID swaps between pairs of tracks."""
        anchor = self.anchor_idx
        for t1 in range(self.n_tracks):
            for t2 in range(t1 + 1, self.n_tracks):
                pos1 = self.tracks[:, t1, anchor, :]
                pos2 = self.tracks[:, t2, anchor, :]
                v1 = np.isfinite(pos1[:, 0])
                v2 = np.isfinite(pos2[:, 0])
                both_valid = v1 & v2

                for f in range(1, self.n_frames):
                    if not (both_valid[f] and both_valid[f - 1]):
                        continue
                    # Check if tracks crossed: each moved closer to the
                    # other's previous position than its own
                    d11 = np.linalg.norm(pos1[f] - pos1[f - 1])
                    d22 = np.linalg.norm(pos2[f] - pos2[f - 1])
                    d12 = np.linalg.norm(pos1[f] - pos2[f - 1])
                    d21 = np.linalg.norm(pos2[f] - pos1[f - 1])

                    if (d12 < d11 * 0.5 and d21 < d22 * 0.5
                            and d11 > self.jump_threshold * 0.5
                            and d22 > self.jump_threshold * 0.5):
                        self._swap_frames.append((f, t1, t2))

        self._swap_frames.sort(key=lambda x: x[0])

    # -- Navigation queries ---

    def next_jump(self, current_frame: int) -> Optional[Tuple[int, int, float]]:
        for f, t, d in self._jump_frames:
            if f > current_frame:
                return f, t, d
        return None

    def prev_jump(self, current_frame: int) -> Optional[Tuple[int, int, float]]:
        best = None
        for f, t, d in self._jump_frames:
            if f < current_frame:
                best = (f, t, d)
        return best

    def next_gap(self, current_frame: int) -> Optional[Tuple[int, int]]:
        for f, t in self._gap_starts:
            if f > current_frame:
                return f, t
        return None

    def prev_gap(self, current_frame: int) -> Optional[Tuple[int, int]]:
        best = None
        for f, t in self._gap_starts:
            if f < current_frame:
                best = (f, t)
        return best

    def next_new_track(self, current_frame: int) -> Optional[int]:
        for t, f in sorted(self._entry_frames.items(), key=lambda x: x[1]):
            if f > current_frame:
                return f
        return None

    def prev_new_track(self, current_frame: int) -> Optional[int]:
        best = None
        for t, f in self._entry_frames.items():
            if f < current_frame:
                if best is None or f > best:
                    best = f
        return best

    def get_all_breakpoints(self) -> List[Tuple[int, int, int, str]]:
        """Return merged, severity-sorted list of all breakpoints.

        Each entry: (frame, track_id, severity, description).
        """
        bps = []
        # ID swaps — CRITICAL
        for f, t1, t2 in self._swap_frames:
            bps.append((f, t1, 3, f"ID swap: Track {t1} <-> {t2}"))
        # Jumps — HIGH
        for f, t, d in self._jump_frames:
            bps.append((f, t, 2, f"Jump: Track {t} moved {d:.0f}px"))
        # Gaps — MEDIUM
        for f, t in self._gap_starts:
            bps.append((f, t, 1, f"Gap start: Track {t}"))
        for f, t in self._gap_ends:
            bps.append((f, t, 1, f"Gap end: Track {t}"))
        # Entries/exits — LOW
        for t, f in self._entry_frames.items():
            bps.append((f, t, 0, f"Track {t} appears"))
        for t, f in self._exit_frames.items():
            bps.append((f, t, 0, f"Track {t} disappears"))

        # Sort by severity desc, then frame asc
        bps.sort(key=lambda x: (-x[2], x[0]))
        return bps

    def get_timeline_breakpoints(self) -> List[Tuple[int, int, str]]:
        """Return breakpoints as (frame, severity, desc) for timeline widget."""
        return [(f, s, d) for f, _, s, d in self.get_all_breakpoints()]

    @property
    def n_jumps(self) -> int:
        return len(self._jump_frames)

    @property
    def n_gaps(self) -> int:
        return len(self._gap_starts)

    @property
    def n_entries(self) -> int:
        return len(self._entry_frames)

    @property
    def n_swaps(self) -> int:
        return len(self._swap_frames)


# ---------------------------------------------------------------------------
# Step entry point
# ---------------------------------------------------------------------------

def run(slp_path: Path, video_path: Path, output_dir: Path, cfg: dict,
        node_names: List[str], tracks: np.ndarray,
        fps: float = 30.0) -> Tuple[np.ndarray, bool, Set[int]]:
    """Launch interactive napari viewer for track correction.

    Parameters
    ----------
    slp_path : Path
        The .slp file to review (stitched shortened tracks).
    video_path : Path
        Motion-shortened video for display.
    output_dir : Path
    cfg : dict
    node_names : list of str
    tracks : ndarray, shape (n_frames, n_tracks, n_nodes, 2)
    fps : float

    Returns
    -------
    corrected : ndarray
        Corrected tracks.
    changes_made : bool
    corrected_frames : set of int
        Frame indices where corrections were made.
    """
    import napari
    from sleap_pipeline.steps.step08_changes import ChangeBuffer, Severity
    from sleap_pipeline.steps.step08_widgets import (
        TimelineWidget, BreakpointListWidget, InstancePanelWidget,
        EditToolbar, HelpWidget,
    )

    vc = cfg.get("visualization", {})
    track_cols = cfg.get("colours", {}).get("tracks", [])
    jump_thresh = vc.get("outlier_jump_threshold_px", 200.0)
    jump_max_frame_gap = vc.get("jump_max_frame_gap", 5)
    trail_length = vc.get("trail_length", 50)

    n_frames, n_tracks, n_nodes, _ = tracks.shape

    # Validate node_names match data
    if len(node_names) != n_nodes:
        logging.warning(
            f"node_names length ({len(node_names)}) != n_nodes ({n_nodes}); "
            f"generating labels from data")
        node_names = [f"node_{i}" for i in range(n_nodes)]

    # Change buffer (non-destructive editing with undo)
    buffer = ChangeBuffer(tracks)

    # Guard flag: prevents feedback loops when programmatically updating
    # napari point layers (which triggers data-changed events).
    _updating_layers = [False]

    # Build track analyzer for breakpoint navigation
    analyzer = TrackAnalyzer(
        buffer.working, node_names,
        jump_threshold=jump_thresh,
        jump_max_frame_gap=jump_max_frame_gap,
        anchor_node=cfg.get("tracking", {}).get("node_head", "nose"))

    breakpoints = analyzer.get_all_breakpoints()
    logging.info(
        f"Track analysis: {analyzer.n_entries} entries, "
        f"{analyzer.n_jumps} jumps, {analyzer.n_gaps} gaps, "
        f"{analyzer.n_swaps} probable swaps")

    # ── Launch napari viewer ─────────────────────────────────────────────

    viewer = napari.Viewer(title="Track Review & Correction")

    # Video layer (lazy dask loading)
    _add_video_layer(viewer, video_path)

    # Track trails (napari Tracks layer)
    tracks_data = _build_napari_tracks(buffer.working, n_tracks, analyzer.anchor_idx)
    if tracks_data.shape[0] > 0:
        viewer.add_tracks(
            tracks_data,
            name="Trajectories",
            tail_length=trail_length,
            tail_width=2,
            colormap="turbo",
        )

    # Points layers (one per track, for skeleton node display)
    # Each layer carries node_name labels via text properties
    point_layers = []
    for t in range(n_tracks):
        pts, props = _track_to_points(buffer.working, t, n_nodes, node_names)
        col = _hex_to_rgb(track_cols[t % len(track_cols)]) if track_cols else None
        layer = viewer.add_points(
            pts, name=f"Track {t}",
            size=6, face_color=col or "white",
            properties=props, visible=True,
            text={"string": "{node_name}", "size": 8, "color": "white",
                  "anchor": "upper_left", "translation": [0, 5]},
        )
        point_layers.append(layer)

    # ── Custom Qt widgets ────────────────────────────────────────────────

    # Timeline (bottom)
    timeline = TimelineWidget(n_frames, n_tracks, track_cols)
    timeline.set_occupancy(buffer.working)
    timeline.set_breakpoints(analyzer.get_timeline_breakpoints())
    timeline.frame_clicked.connect(
        lambda f: viewer.dims.set_point(0, f))
    viewer.window.add_dock_widget(timeline, name="Timeline",
                                  area="bottom")

    # Breakpoint list (left)
    bp_list = BreakpointListWidget()
    bp_list.set_breakpoints(breakpoints)
    bp_list.breakpoint_selected.connect(
        lambda f: viewer.dims.set_point(0, f))
    viewer.window.add_dock_widget(bp_list, name="Breakpoints",
                                  area="left")

    # Instance panel (right) — with node names for labelling
    inst_panel = InstancePanelWidget(n_tracks, track_cols,
                                     node_names=node_names)
    viewer.window.add_dock_widget(inst_panel, name="Instances",
                                  area="right")

    # Edit toolbar (bottom, above timeline)
    toolbar = EditToolbar()
    viewer.window.add_dock_widget(toolbar, name="Edit Tools",
                                  area="bottom")

    # Help widget (right, hidden by default)
    help_widget = HelpWidget()
    help_dock = viewer.window.add_dock_widget(
        help_widget, name="Help (H)", area="right")
    help_dock.setVisible(False)

    # ── Wire up interactions ─────────────────────────────────────────────

    def _refresh_display():
        """Refresh all visual layers from the working buffer."""
        _updating_layers[0] = True
        try:
            timeline.set_occupancy(buffer.working)
            for t in range(n_tracks):
                pts, props = _track_to_points(
                    buffer.working, t, n_nodes, node_names)
                point_layers[t].data = pts
                point_layers[t].properties = props
            # Update trajectory trails
            td = _build_napari_tracks(
                buffer.working, n_tracks, analyzer.anchor_idx)
            for layer in viewer.layers:
                if layer.name == "Trajectories":
                    layer.data = td
                    break
            # Refresh instance panel for current frame
            frame = int(viewer.dims.point[0])
            inst_panel.update_frame(frame, n_frames, buffer.working)
            toolbar.update_state(
                buffer.n_changes, buffer.can_undo, buffer.can_redo)
        finally:
            _updating_layers[0] = False

    def _on_frame_change(event):
        frame = int(viewer.dims.point[0])
        timeline.set_current_frame(frame)
        inst_panel.update_frame(frame, n_frames, buffer.working)

    viewer.dims.events.current_step.connect(_on_frame_change)

    # ── Capture interactive point edits from napari ──────────────────────
    # When the user drags a point in a Points layer, napari updates the
    # layer's .data array directly.  We detect that change here and feed
    # it into the ChangeBuffer so it is properly recorded (undo-able,
    # save-able, and reflected in the "Changes" counter).

    def _make_point_edit_handler(track_id):
        """Return a callback for one Points layer's data-change event."""
        def _on_data_change(event=None):
            if _updating_layers[0]:
                return
            layer = point_layers[track_id]
            new_pts = layer.data          # (N, 3): [frame, y, x]
            props = layer.properties
            if "frame" not in props or "node" not in props:
                return
            frame_ids = props["frame"]
            node_ids = props["node"]
            if len(new_pts) != len(frame_ids):
                return  # shape mismatch — layer was rebuilt
            # Compare each point against the ChangeBuffer's working array
            changed_any = False
            for i, (pt, f, n) in enumerate(
                    zip(new_pts, frame_ids, node_ids)):
                new_y, new_x = pt[1], pt[2]
                cur_x = buffer.working[f, track_id, n, 0]
                cur_y = buffer.working[f, track_id, n, 1]
                if (np.isfinite(new_x) and np.isfinite(new_y)
                        and (abs(new_x - cur_x) > 0.01
                             or abs(new_y - cur_y) > 0.01)):
                    buffer.move_node(f, track_id, n, float(new_x), float(new_y))
                    changed_any = True
            if changed_any:
                # Refresh toolbar counter (but don't re-push layer data;
                # napari already has the correct positions)
                toolbar.update_state(
                    buffer.n_changes, buffer.can_undo, buffer.can_redo)
                viewer.status = (
                    f"Moved point(s) on Track {track_id} "
                    f"({buffer.n_changes} total changes)")
        return _on_data_change

    for t in range(n_tracks):
        point_layers[t].events.data.connect(_make_point_edit_handler(t))

    # Edit actions
    def _get_frame_range(frame):
        scope = inst_panel.scope
        if scope == "current":
            return frame, frame
        elif scope == "future":
            return frame, n_frames - 1
        else:
            return frame, n_frames - 1

    def _on_swap(track_a, track_b):
        frame = int(viewer.dims.point[0])
        f_start, f_end = _get_frame_range(frame)
        buffer.swap_tracks(track_a, track_b, f_start, f_end)
        _refresh_display()
        viewer.status = (
            f"Swapped Track {track_a} <-> {track_b} "
            f"(frames {f_start}-{f_end})")

    def _on_delete(track_id):
        frame = int(viewer.dims.point[0])
        f_start, f_end = _get_frame_range(frame)
        buffer.delete_range(track_id, f_start, f_end)
        _refresh_display()
        viewer.status = (
            f"Deleted Track {track_id} (frames {f_start}-{f_end})")

    def _on_confirm(track_id):
        frame = int(viewer.dims.point[0])
        viewer.status = f"Track {track_id} confirmed at frame {frame}"

    def _on_interpolate(track_id):
        frame = int(viewer.dims.point[0])
        result = _find_gap_around(buffer.working, track_id, frame)
        if result:
            gap_start, gap_end = result
            buffer.interpolate_gap(track_id, gap_start, gap_end)
            _refresh_display()
            viewer.status = (
                f"Interpolated Track {track_id} "
                f"frames {gap_start}-{gap_end}")
        else:
            viewer.status = (
                f"No gap found for Track {track_id} near frame {frame}")

    def _on_assign(from_track, to_track):
        frame = int(viewer.dims.point[0])
        propagate = inst_panel.scope == "future"
        buffer.assign_track(frame, from_track, to_track,
                            propagate=propagate)
        _refresh_display()
        scope = "future frames" if propagate else "current frame"
        viewer.status = (
            f"Assigned Track {from_track} -> {to_track} ({scope})")

    def _on_undo():
        change = buffer.undo()
        if change:
            _refresh_display()
            viewer.status = f"Undo: {change.description}"
        else:
            viewer.status = "Nothing to undo"

    def _on_redo():
        change = buffer.redo()
        if change:
            _refresh_display()
            viewer.status = f"Redo: {change.description}"
        else:
            viewer.status = "Nothing to redo"

    def _on_save():
        from sleap_pipeline.steps.step08_slp_bridge import (
            save_corrected, get_corrected_frame_set,
        )
        corrected_frames = get_corrected_frame_set(
            buffer.original, buffer.working)
        slp_out = output_dir / "data" / "stitched_shortened_tracks.slp"
        # Back up original
        backup = output_dir / "data" / "stitched_shortened_tracks_backup.slp"
        if slp_out.exists() and not backup.exists():
            import shutil
            shutil.copy2(slp_out, backup)
            logging.info(f"Backed up original -> {backup.name}")

        from sleap_pipeline.steps.step08_slp_bridge import load_for_review
        try:
            _, _, orig_labels = load_for_review(
                backup if backup.exists() else slp_out)
        except Exception:
            orig_labels = None

        if orig_labels is not None:
            save_corrected(
                buffer.working, orig_labels, node_names,
                slp_out, corrected_frames=corrected_frames)
        else:
            from sleap_pipeline.io_utils import numpy_to_labels, save_slp
            labels = numpy_to_labels(buffer.working, node_names)
            save_slp(labels, slp_out)

        n_corr = len(corrected_frames)
        viewer.status = (
            f"Saved: {n_corr} corrected frame(s), "
            f"{buffer.n_changes} edit(s)")
        logging.info(
            f"Step 8 saved: {n_corr} corrected frames to {slp_out.name}")

    inst_panel.action_swap.connect(_on_swap)
    inst_panel.action_delete.connect(_on_delete)
    inst_panel.action_confirm.connect(_on_confirm)
    inst_panel.action_interpolate.connect(_on_interpolate)
    inst_panel.action_assign.connect(_on_assign)
    toolbar.undo_clicked.connect(_on_undo)
    toolbar.redo_clicked.connect(_on_redo)
    toolbar.save_clicked.connect(_on_save)

    # ── Keyboard shortcuts ───────────────────────────────────────────────

    @viewer.bind_key("n")
    def _next_breakpoint(viewer):
        frame = int(viewer.dims.point[0])
        for bp_frame, _, _, desc in breakpoints:
            if bp_frame > frame:
                viewer.dims.set_point(0, bp_frame)
                viewer.status = f"Breakpoint: {desc}"
                bp_list.select_nearest(bp_frame)
                return
        viewer.status = "No more breakpoints"

    @viewer.bind_key("p")
    def _prev_breakpoint(viewer):
        frame = int(viewer.dims.point[0])
        best = None
        for bp_frame, _, _, desc in breakpoints:
            if bp_frame < frame:
                best = (bp_frame, desc)
        if best:
            viewer.dims.set_point(0, best[0])
            viewer.status = f"Breakpoint: {best[1]}"
            bp_list.select_nearest(best[0])
        else:
            viewer.status = "No earlier breakpoints"

    @viewer.bind_key("Control-n")
    def _next_jump(viewer):
        frame = int(viewer.dims.point[0])
        result = analyzer.next_jump(frame)
        if result:
            f, t, d = result
            viewer.dims.set_point(0, f)
            viewer.status = f"Jump: Track {t} moved {d:.0f}px at frame {f}"

    @viewer.bind_key("Control-p")
    def _prev_jump(viewer):
        frame = int(viewer.dims.point[0])
        result = analyzer.prev_jump(frame)
        if result:
            f, t, d = result
            viewer.dims.set_point(0, f)
            viewer.status = f"Jump: Track {t} moved {d:.0f}px at frame {f}"

    @viewer.bind_key("Control-t")
    def _quick_swap(viewer):
        """Quick swap: swap the first two tracks from current frame forward."""
        if n_tracks >= 2:
            frame = int(viewer.dims.point[0])
            buffer.swap_tracks(0, 1, frame, n_frames - 1)
            _refresh_display()
            viewer.status = f"Swapped tracks 0 <-> 1 from frame {frame}"

    @viewer.bind_key("Control-z")
    def _undo_key(viewer):
        _on_undo()

    @viewer.bind_key("Control-y")
    def _redo_key(viewer):
        _on_redo()

    @viewer.bind_key("Control-s")
    def _save_key(viewer):
        _on_save()

    @viewer.bind_key("h")
    def _toggle_help(viewer):
        """Toggle the help panel."""
        help_dock.setVisible(not help_dock.isVisible())

    # Initial state
    inst_panel.update_frame(0, n_frames, buffer.working)
    toolbar.update_state(0, False, False)

    print("\n>>> TRACK REVIEW & CORRECTION <<<")
    print(f"  Tracks: {n_tracks} | Nodes: {', '.join(node_names)} "
          f"| Frames: {n_frames}")
    print(f"  {len(breakpoints)} breakpoints detected "
          f"({analyzer.n_swaps} swaps, {analyzer.n_jumps} jumps, "
          f"{analyzer.n_gaps} gaps)")
    print("  Press H for help  |  Ctrl+S to save  |  "
          "Close napari when done.")
    print()

    napari.run()

    # Determine what changed
    from sleap_pipeline.steps.step08_slp_bridge import get_corrected_frame_set
    corrected_frames = get_corrected_frame_set(buffer.original, buffer.working)
    changes_made = buffer.has_changes

    if changes_made:
        logging.info(f"Step 8: {buffer.n_changes} edits, "
                     f"{len(corrected_frames)} frames modified")
    else:
        logging.info("Step 8: no corrections made")

    return buffer.working, changes_made, corrected_frames


# ---------------------------------------------------------------------------
# Video layer
# ---------------------------------------------------------------------------

def _add_video_layer(viewer, video_path: Path):
    """Add video as a napari image layer with lazy loading."""
    try:
        import dask.array as da
        import cv2

        cap = cv2.VideoCapture(str(video_path))
        n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        cap.release()

        def _read_frame(block, block_info=None):
            if block_info is None:
                return np.zeros((1, h, w, 3), dtype=np.uint8)
            idx = block_info[0]["chunk-location"][0]
            cap = cv2.VideoCapture(str(video_path))
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            cap.release()
            if not ret:
                return np.zeros((1, h, w, 3), dtype=np.uint8)
            return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)[np.newaxis]

        lazy = da.map_blocks(
            _read_frame,
            da.zeros((n_frames, h, w, 3), dtype=np.uint8, chunks=(1, h, w, 3)),
            dtype=np.uint8)
        return viewer.add_image(lazy, name="Video")

    except ImportError:
        logging.warning("dask not available; loading first frame only.")
        import cv2
        cap = cv2.VideoCapture(str(video_path))
        ret, frame = cap.read()
        cap.release()
        if ret:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            return viewer.add_image(frame, name="Video (first frame)")
        return None


# ---------------------------------------------------------------------------
# napari layer helpers
# ---------------------------------------------------------------------------

def _build_napari_tracks(tracks: np.ndarray, n_tracks: int,
                         anchor_idx: int) -> np.ndarray:
    """Build a napari Tracks-compatible array from the tracks data.

    napari Tracks format: (N, 4) array with columns [track_id, frame, y, x].
    """
    rows = []
    n_frames = tracks.shape[0]
    for t in range(n_tracks):
        for f in range(n_frames):
            x = tracks[f, t, anchor_idx, 0]
            y = tracks[f, t, anchor_idx, 1]
            if np.isfinite(x) and np.isfinite(y):
                rows.append([t, f, y, x])
    return np.array(rows) if rows else np.zeros((0, 4))


def _track_to_points(tracks, track_id, n_nodes,
                     node_names: Optional[List[str]] = None):
    """Convert a single track to napari points format.

    Returns points as (N, 3) array [frame, y, x] and properties dict
    with 'frame', 'node' (int), and 'node_name' (str) columns.
    """
    if node_names is None:
        node_names = [f"node_{i}" for i in range(n_nodes)]
    n_frames = tracks.shape[0]
    pts = []
    frame_ids = []
    node_ids = []
    name_ids = []
    for f in range(n_frames):
        for n in range(n_nodes):
            x, y = tracks[f, track_id, n]
            if np.isfinite(x) and np.isfinite(y):
                pts.append([f, y, x])
                frame_ids.append(f)
                node_ids.append(n)
                name_ids.append(node_names[n])
    pts = np.array(pts) if pts else np.zeros((0, 3))
    props = {"frame": frame_ids, "node": node_ids, "node_name": name_ids}
    return pts, props


def _hex_to_rgb(hex_str):
    h = hex_str.lstrip("#")
    return [int(h[i:i+2], 16) / 255.0 for i in (0, 2, 4)]


def _find_gap_around(tracks: np.ndarray, track_id: int,
                     frame: int) -> Optional[Tuple[int, int]]:
    """Find the gap (NaN run) containing or nearest to a frame for a track."""
    n_frames = tracks.shape[0]
    valid = np.any(~np.isnan(tracks[:, track_id, :, 0]), axis=1)

    if valid[frame]:
        # Not in a gap — search forward for next gap
        for f in range(frame, n_frames):
            if not valid[f]:
                # Found gap start — find end
                gap_start = f
                for f2 in range(f, n_frames):
                    if valid[f2]:
                        return gap_start, f2 - 1
                return gap_start, n_frames - 1
        return None

    # Currently in a gap — find boundaries
    gap_start = frame
    while gap_start > 0 and not valid[gap_start - 1]:
        gap_start -= 1
    # Only include NaN frames (not the valid boundary)
    if valid[gap_start]:
        gap_start += 1

    gap_end = frame
    while gap_end < n_frames - 1 and not valid[gap_end + 1]:
        gap_end += 1
    if gap_end < n_frames - 1 and valid[gap_end]:
        gap_end -= 1

    return gap_start, gap_end
