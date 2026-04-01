"""Step 9: Interactive napari visualization for track correction.

Provides a napari-based viewer with skeleton overlays, trajectory trails,
and editing tools (swap tracks, delete, interpolate gaps).
Operates on shortened video data to keep memory manageable.

Breakpoint navigation (inspired by Argos review tool) allows rapid review
by jumping directly to frames where:
  - A new track ID appears or disappears
  - A track makes a large spatial jump (likely ID swap or tracking error)
  - A gap (NaN run) exists in any track
  - The user has made a correction (jump to next/prev edit)

Argos review concepts adapted from:
  https://github.com/subhacom/argos
  Original author: Subhasis Ray <ray.subhasis@gmail.com>
  License: GPL-3.0
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Track analysis for breakpoint detection
# ---------------------------------------------------------------------------

class TrackAnalyzer:
    """Analyze tracks to identify frames of interest for rapid review.

    Inspired by Argos ``TrackReader`` breakpoint/jump detection logic.
    Adapted for the sleap-pipeline HDF5 track format
    (frames x animals x nodes x 2).
    """

    def __init__(self, tracks: np.ndarray, node_names: List[str],
                 jump_threshold: float = 200.0,
                 jump_max_frame_gap: int = 5,
                 anchor_node: str = "nose") -> None:
        """
        Parameters
        ----------
        tracks : ndarray, shape (n_frames, n_tracks, n_nodes, 2)
        node_names : list of str
        jump_threshold : float
            Distance in pixels that constitutes a "jump" (likely error).
        jump_max_frame_gap : int
            Max frame gap between consecutive valid positions when checking
            for spatial jumps. Pairs further apart are skipped.
        anchor_node : str
            Node name to use for position-based calculations. Falls back
            to node 0 if not found.
        """
        self.tracks = tracks
        self.node_names = node_names
        self.n_frames, self.n_tracks, self.n_nodes, _ = tracks.shape
        self.jump_threshold = jump_threshold
        self.jump_max_frame_gap = jump_max_frame_gap

        # Resolve anchor node index
        try:
            self.anchor_idx = node_names.index(anchor_node)
        except (ValueError, AttributeError):
            self.anchor_idx = 0

        # Pre-compute analysis
        self._entry_frames: Dict[int, int] = {}   # track_id -> first frame
        self._exit_frames: Dict[int, int] = {}    # track_id -> last frame
        self._jump_frames: List[Tuple[int, int, float]] = []  # (frame, track, dist)
        self._gap_starts: List[Tuple[int, int]] = []   # (frame, track)
        self._gap_ends: List[Tuple[int, int]] = []     # (frame, track)

        self._analyze()

    def _analyze(self) -> None:
        """Pre-compute entry/exit frames, jumps, and gaps for all tracks."""
        anchor = self.anchor_idx
        for t in range(self.n_tracks):
            # Per-track anchor positions: shape (n_frames, 2)
            pos = self.tracks[:, t, anchor, :]
            valid = np.isfinite(pos[:, 0])

            if not np.any(valid):
                continue

            valid_indices = np.where(valid)[0]
            self._entry_frames[t] = int(valid_indices[0])
            self._exit_frames[t] = int(valid_indices[-1])

            # Detect jumps: large frame-to-frame displacement
            for i in range(1, len(valid_indices)):
                f_prev = valid_indices[i - 1]
                f_cur = valid_indices[i]
                # Only consider consecutive or near-consecutive frames
                if f_cur - f_prev > self.jump_max_frame_gap:
                    continue
                dx = pos[f_cur, 0] - pos[f_prev, 0]
                dy = pos[f_cur, 1] - pos[f_prev, 1]
                dist = np.sqrt(dx * dx + dy * dy)
                if dist > self.jump_threshold:
                    self._jump_frames.append((int(f_cur), t, float(dist)))

            # Detect gaps: runs of NaN within the valid range
            in_gap = False
            for f in range(int(valid_indices[0]), int(valid_indices[-1]) + 1):
                is_nan = not valid[f]
                if is_nan and not in_gap:
                    self._gap_starts.append((f, t))
                    in_gap = True
                elif not is_nan and in_gap:
                    self._gap_ends.append((f, t))
                    in_gap = False

        # Sort all lists by frame
        self._jump_frames.sort(key=lambda x: x[0])
        self._gap_starts.sort(key=lambda x: x[0])
        self._gap_ends.sort(key=lambda x: x[0])

    # -- Navigation queries ---

    def get_entry_exit_summary(self) -> List[Tuple[int, str]]:
        """Return sorted list of (frame, description) for all entries/exits."""
        events = []
        for t, f in self._entry_frames.items():
            events.append((f, f"Track {t} enters"))
        for t, f in self._exit_frames.items():
            events.append((f, f"Track {t} exits"))
        events.sort(key=lambda x: x[0])
        return events

    def next_new_track(self, current_frame: int) -> Optional[int]:
        """Return next frame where a new track ID appears after current_frame."""
        for t, f in sorted(self._entry_frames.items(), key=lambda x: x[1]):
            if f > current_frame:
                return f
        return None

    def prev_new_track(self, current_frame: int) -> Optional[int]:
        """Return previous frame where a new track ID appeared."""
        best = None
        for t, f in self._entry_frames.items():
            if f < current_frame:
                if best is None or f > best:
                    best = f
        return best

    def next_jump(self, current_frame: int) -> Optional[Tuple[int, int, float]]:
        """Return next (frame, track_id, distance) where a jump occurs."""
        for f, t, d in self._jump_frames:
            if f > current_frame:
                return f, t, d
        return None

    def prev_jump(self, current_frame: int) -> Optional[Tuple[int, int, float]]:
        """Return previous (frame, track_id, distance) where a jump occurred."""
        best = None
        for f, t, d in self._jump_frames:
            if f < current_frame:
                best = (f, t, d)
        return best

    def next_gap(self, current_frame: int) -> Optional[Tuple[int, int]]:
        """Return next (frame, track_id) where a gap starts."""
        for f, t in self._gap_starts:
            if f > current_frame:
                return f, t
        return None

    def prev_gap(self, current_frame: int) -> Optional[Tuple[int, int]]:
        """Return previous (frame, track_id) where a gap starts."""
        best = None
        for f, t in self._gap_starts:
            if f < current_frame:
                best = (f, t)
        return best

    def get_all_breakpoints(self) -> List[Tuple[int, str]]:
        """Return a merged, sorted list of all interesting frames.

        Each entry is ``(frame, description)`` — useful for building a
        breakpoint list widget.
        """
        bps = []
        for t, f in self._entry_frames.items():
            bps.append((f, f"Track {t} appears"))
        for t, f in self._exit_frames.items():
            bps.append((f, f"Track {t} disappears"))
        for f, t, d in self._jump_frames:
            bps.append((f, f"Track {t} jumps {d:.0f}px"))
        for f, t in self._gap_starts:
            bps.append((f, f"Track {t} gap starts"))
        for f, t in self._gap_ends:
            bps.append((f, f"Track {t} gap ends"))
        bps.sort(key=lambda x: x[0])
        return bps

    @property
    def n_jumps(self) -> int:
        return len(self._jump_frames)

    @property
    def n_gaps(self) -> int:
        return len(self._gap_starts)

    @property
    def n_entries(self) -> int:
        return len(self._entry_frames)


# ---------------------------------------------------------------------------
# Step entry point
# ---------------------------------------------------------------------------

def run(tracks: np.ndarray, node_names: List[str],
        video_path: Path, output_dir: Path, cfg: dict,
        fps: float = 30.0) -> np.ndarray:
    """Launch interactive napari viewer for track correction.

    Parameters
    ----------
    tracks : ndarray, shape (n_frames, n_tracks, n_nodes, 2)
        Shortened tracks from Step 6.
    node_names : list of str
    video_path : Path
        Motion-shortened video for display.
    output_dir : Path
    cfg : dict
    fps : float

    Returns
    -------
    ndarray
        Corrected tracks (modified in-place or copy).
    """
    import napari

    vc = cfg.get("visualization", {})
    track_cols = cfg.get("colours", {}).get("tracks", [])
    jump_thresh = vc.get("outlier_jump_threshold_px", 200.0)
    jump_max_frame_gap = vc.get("jump_max_frame_gap", 5)

    n_frames, n_tracks, n_nodes, _ = tracks.shape
    corrected = tracks.copy()

    # Build track analyzer for breakpoint navigation
    analyzer = TrackAnalyzer(
        corrected, node_names,
        jump_threshold=jump_thresh,
        jump_max_frame_gap=jump_max_frame_gap,
        anchor_node=cfg.get("tracking", {}).get("node_head", "nose"))

    breakpoints = analyzer.get_all_breakpoints()
    logging.info(
        f"Track analysis: {analyzer.n_entries} track entries, "
        f"{analyzer.n_jumps} jumps, {analyzer.n_gaps} gaps")

    viewer = napari.Viewer(title="Track Correction")

    # Load video lazily with dask if available
    video_layer = _add_video_layer(viewer, video_path)

    # Add points for each track
    point_layers = []
    for t in range(n_tracks):
        pts, props = _track_to_points(corrected, t, n_nodes)
        col = _hex_to_rgb(track_cols[t % len(track_cols)]) if track_cols else None
        layer = viewer.add_points(
            pts, name=f"Track {t}",
            size=5, face_color=col or "white",
            properties=props, visible=True)
        point_layers.append(layer)

    # Add dock widgets
    _add_correction_widget(viewer, corrected, node_names, point_layers,
                           output_dir, vc)
    _add_navigation_widget(viewer, analyzer, corrected, node_names)

    print("\n>>> TRACK CORRECTION MODE <<<")
    print("Review tracks and use the dock widgets to:")
    print("  - Swap track IDs between two animals")
    print("  - Delete spurious tracks from a frame range")
    print("  - Navigate to jumps, gaps, and new tracks")
    print(f"  - {len(breakpoints)} breakpoints detected")
    print("Close napari when done.\n")

    napari.run()

    # Save corrected tracks
    changes_made = _save_corrections(corrected, tracks, output_dir)

    return corrected, changes_made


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

        def _read_frame(dummy_chunk, block_info=None):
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
        logging.warning("dask not available; loading video frame-by-frame.")
        import cv2
        cap = cv2.VideoCapture(str(video_path))
        ret, frame = cap.read()
        cap.release()
        if ret:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            return viewer.add_image(frame, name="Video (first frame)")
        return None


# ---------------------------------------------------------------------------
# Points conversion
# ---------------------------------------------------------------------------

def _track_to_points(tracks, track_id, n_nodes):
    """Convert a single track to napari points format."""
    n_frames = tracks.shape[0]
    pts = []
    frame_ids = []
    node_ids = []
    for f in range(n_frames):
        for n in range(n_nodes):
            x, y = tracks[f, track_id, n]
            if np.isfinite(x) and np.isfinite(y):
                pts.append([f, y, x])  # napari uses (frame, row, col)
                frame_ids.append(f)
                node_ids.append(n)
    pts = np.array(pts) if pts else np.zeros((0, 3))
    props = {"frame": frame_ids, "node": node_ids}
    return pts, props


def _hex_to_rgb(hex_str):
    h = hex_str.lstrip("#")
    return [int(h[i:i+2], 16) / 255.0 for i in (0, 2, 4)]


# ---------------------------------------------------------------------------
# Correction widget (swap / delete)
# ---------------------------------------------------------------------------

def _add_correction_widget(viewer, tracks, node_names, point_layers,
                           output_dir, vc):
    """Add a magicgui dock widget with correction tools."""
    try:
        from magicgui import magicgui

        @magicgui(call_button="Swap Tracks",
                  track_a={"label": "Track A", "min": 0,
                           "max": tracks.shape[1] - 1},
                  track_b={"label": "Track B", "min": 0,
                           "max": tracks.shape[1] - 1},
                  from_frame={"label": "From frame", "min": 0,
                              "max": tracks.shape[0] - 1},
                  to_frame={"label": "To frame", "min": 0,
                            "max": tracks.shape[0] - 1,
                            "value": tracks.shape[0] - 1})
        def swap_tracks(track_a: int, track_b: int,
                        from_frame: int, to_frame: int):
            """Swap two track IDs over a frame range."""
            rng = slice(from_frame, to_frame + 1)
            tmp = tracks[rng, track_a].copy()
            tracks[rng, track_a] = tracks[rng, track_b]
            tracks[rng, track_b] = tmp
            logging.info(
                f"Swapped tracks {track_a} <-> {track_b} "
                f"(frames {from_frame}-{to_frame})")

        @magicgui(call_button="Delete Track Range",
                  track_id={"label": "Track", "min": 0,
                            "max": tracks.shape[1] - 1},
                  from_frame={"label": "From frame", "min": 0,
                              "max": tracks.shape[0] - 1},
                  to_frame={"label": "To frame", "min": 0,
                            "max": tracks.shape[0] - 1,
                            "value": tracks.shape[0] - 1})
        def delete_track_range(track_id: int,
                               from_frame: int, to_frame: int):
            """Set a track to NaN over a frame range."""
            tracks[from_frame:to_frame + 1, track_id] = np.nan
            logging.info(
                f"Deleted track {track_id} "
                f"(frames {from_frame}-{to_frame})")

        viewer.window.add_dock_widget(swap_tracks, name="Swap Tracks")
        viewer.window.add_dock_widget(delete_track_range,
                                      name="Delete Track")

    except ImportError:
        logging.warning(
            "magicgui not available; correction widgets disabled. "
            "Install with: pip install magicgui")


# ---------------------------------------------------------------------------
# Navigation widget (breakpoint jumping)
# ---------------------------------------------------------------------------

def _add_navigation_widget(viewer, analyzer: TrackAnalyzer,
                           tracks: np.ndarray, node_names: List[str]):
    """Add breakpoint navigation widget for rapid review.

    Provides buttons to jump to frames where tracking issues are likely:
    new track appearances, large spatial jumps, and gaps (NaN runs).

    Navigation concept adapted from Argos review tool
    (https://github.com/subhacom/argos, GPL-3.0).
    """
    try:
        from magicgui import magicgui
        from magicgui.widgets import Label

        # State for tracking current position in breakpoint list
        all_bps = analyzer.get_all_breakpoints()
        bp_idx = [0]  # mutable int in list for closure

        def _goto_frame(frame: int):
            """Navigate the viewer to a specific frame."""
            if frame is not None and 0 <= frame < tracks.shape[0]:
                viewer.dims.set_point(0, frame)

        @magicgui(call_button=">> Next Jump")
        def next_jump():
            """Jump to next frame where a track makes a large spatial jump."""
            current = int(viewer.dims.point[0])
            result = analyzer.next_jump(current)
            if result:
                f, t, d = result
                _goto_frame(f)
                viewer.status = f"Jump: Track {t} moved {d:.0f}px at frame {f}"
            else:
                viewer.status = "No more jumps"

        @magicgui(call_button="<< Prev Jump")
        def prev_jump():
            """Jump to previous frame where a track made a large jump."""
            current = int(viewer.dims.point[0])
            result = analyzer.prev_jump(current)
            if result:
                f, t, d = result
                _goto_frame(f)
                viewer.status = f"Jump: Track {t} moved {d:.0f}px at frame {f}"
            else:
                viewer.status = "No earlier jumps"

        @magicgui(call_button=">> Next Gap")
        def next_gap():
            """Jump to next frame where a gap (NaN run) starts."""
            current = int(viewer.dims.point[0])
            result = analyzer.next_gap(current)
            if result:
                f, t = result
                _goto_frame(f)
                viewer.status = f"Gap start: Track {t} at frame {f}"
            else:
                viewer.status = "No more gaps"

        @magicgui(call_button="<< Prev Gap")
        def prev_gap():
            """Jump to previous gap start."""
            current = int(viewer.dims.point[0])
            result = analyzer.prev_gap(current)
            if result:
                f, t = result
                _goto_frame(f)
                viewer.status = f"Gap start: Track {t} at frame {f}"
            else:
                viewer.status = "No earlier gaps"

        @magicgui(call_button=">> Next New Track")
        def next_new():
            """Jump to next frame where a new track ID first appears."""
            current = int(viewer.dims.point[0])
            f = analyzer.next_new_track(current)
            if f is not None:
                _goto_frame(f)
                viewer.status = f"New track appears at frame {f}"
            else:
                viewer.status = "No more new tracks"

        @magicgui(call_button="<< Prev New Track")
        def prev_new():
            """Jump to previous frame where a new track first appeared."""
            current = int(viewer.dims.point[0])
            f = analyzer.prev_new_track(current)
            if f is not None:
                _goto_frame(f)
                viewer.status = f"New track appeared at frame {f}"
            else:
                viewer.status = "No earlier new tracks"

        @magicgui(call_button=">> Next Breakpoint")
        def next_breakpoint():
            """Jump to next breakpoint (any type) in order."""
            if not all_bps:
                viewer.status = "No breakpoints"
                return
            current = int(viewer.dims.point[0])
            for i, (f, desc) in enumerate(all_bps):
                if f > current:
                    bp_idx[0] = i
                    _goto_frame(f)
                    viewer.status = f"[{i+1}/{len(all_bps)}] {desc} (frame {f})"
                    return
            viewer.status = "No more breakpoints"

        @magicgui(call_button="<< Prev Breakpoint")
        def prev_breakpoint():
            """Jump to previous breakpoint (any type)."""
            if not all_bps:
                viewer.status = "No breakpoints"
                return
            current = int(viewer.dims.point[0])
            for i in range(len(all_bps) - 1, -1, -1):
                f, desc = all_bps[i]
                if f < current:
                    bp_idx[0] = i
                    _goto_frame(f)
                    viewer.status = f"[{i+1}/{len(all_bps)}] {desc} (frame {f})"
                    return
            viewer.status = "No earlier breakpoints"

        # Summary label
        summary_text = (
            f"Breakpoints: {len(all_bps)} total | "
            f"Jumps: {analyzer.n_jumps} | "
            f"Gaps: {analyzer.n_gaps} | "
            f"Entries: {analyzer.n_entries}")

        # Build a container with all navigation buttons
        from magicgui.widgets import Container

        container = Container(widgets=[
            next_breakpoint, prev_breakpoint,
            next_jump, prev_jump,
            next_gap, prev_gap,
            next_new, prev_new,
        ], labels=False)

        viewer.window.add_dock_widget(
            container, name="Navigate Breakpoints",
            area="right")

        # Show summary in status
        viewer.status = summary_text
        logging.info(summary_text)

    except ImportError:
        logging.warning(
            "magicgui not available; navigation widgets disabled. "
            "Install with: pip install magicgui")


# ---------------------------------------------------------------------------
# Save corrections
# ---------------------------------------------------------------------------

def _save_corrections(corrected, original, output_dir):
    """Save corrected tracks if any changes were made.

    Returns
    -------
    bool
        True if corrections were saved, False if no changes.
    """
    if not np.array_equal(
            np.nan_to_num(corrected), np.nan_to_num(original)):
        import h5py
        backup = output_dir / "data" / "stitched_shortened_tracks_backup.h5"
        corrected_path = output_dir / "data" / "stitched_shortened_tracks.h5"

        # Back up original if not already backed up
        if corrected_path.exists() and not backup.exists():
            import shutil
            shutil.copy2(corrected_path, backup)
            logging.info(f"Backed up original tracks -> {backup.name}")

        # Overwrite with corrected data
        if corrected_path.exists():
            with h5py.File(corrected_path, "r+") as fh:
                if "tracks" in fh:
                    fh["tracks"][...] = corrected
            logging.info(f"Saved corrected tracks -> {corrected_path.name}")
        else:
            logging.warning("No existing HDF5 to update; skipping save.")

        n_changed = int(np.sum(
            np.nan_to_num(corrected) != np.nan_to_num(original)))
        logging.info(f"Step 9: {n_changed} values changed")
        return True
    else:
        logging.info("Step 9: no corrections made")
        return False
