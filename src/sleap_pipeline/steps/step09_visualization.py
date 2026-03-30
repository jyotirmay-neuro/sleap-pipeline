"""Step 9: Interactive napari visualization for track correction.

Provides a napari-based viewer with skeleton overlays, trajectory trails,
and editing tools (swap tracks, delete, interpolate gaps).
Operates on shortened video data to keep memory manageable.
"""

import logging
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np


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

    n_frames, n_tracks, n_nodes, _ = tracks.shape
    corrected = tracks.copy()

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

    # Add dock widget with correction tools
    _add_correction_widget(viewer, corrected, node_names, point_layers,
                           output_dir, vc)

    print("\n>>> TRACK CORRECTION MODE <<<")
    print("Review tracks and use the dock widget to:")
    print("  - Swap track IDs between two animals")
    print("  - Delete spurious tracks from a frame range")
    print("  - Flag frames for review")
    print("Close napari when done.\n")

    napari.run()

    # Save corrected tracks
    _save_corrections(corrected, tracks, output_dir)

    return corrected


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

        def _read_frame(block_info=None):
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


def _save_corrections(corrected, original, output_dir):
    """Save corrected tracks if any changes were made."""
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
    else:
        logging.info("Step 9: no corrections made")
