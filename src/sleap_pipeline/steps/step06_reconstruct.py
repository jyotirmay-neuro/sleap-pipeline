"""Step 7: Reconstruct full-length tracking from shortened tracks.

Maps shortened-video tracking data back to original video frame indices
and forward-fills removed frames (no movement = same position).
Saves the result as a .slp file.
"""

import logging
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import sleap_io

from sleap_pipeline.frame_remap import FrameRemap
from sleap_pipeline.io_utils import numpy_to_labels, save_slp


def run(shortened_tracks: np.ndarray, node_names: List[str],
        frame_remap: FrameRemap, output_dir: Path, cfg: dict,
        transform=None, merged_video=None,
        skeleton: Optional[sleap_io.Skeleton] = None,
        track_names: Optional[List[str]] = None,
        suffix: str = "") -> Tuple[np.ndarray, Path]:
    """Reconstruct full-length tracks from motion-shortened data.

    Parameters
    ----------
    shortened_tracks : ndarray, shape (n_short_frames, n_tracks, n_nodes, 2)
        Stitched tracks from Step 6.
    node_names : list of str
    frame_remap : FrameRemap
        Mapping from Step 3.
    output_dir : Path
        Session output directory.
    cfg : dict
        Pipeline config.
    transform : CoordTransform, optional
    merged_video : Path, optional
    skeleton : sleap_io.Skeleton, optional
        Reuse skeleton from upstream .slp files.
    track_names : list of str, optional
    suffix : str
        Suffix for output filename (e.g. "_post_edit").

    Returns
    -------
    full_tracks : ndarray, shape (n_original_frames, n_tracks, n_nodes, 2)
    slp_path : Path
    """
    filename = f"full_length_tracks{suffix}.slp"

    if frame_remap.is_identity:
        logging.info("Step 7: identity remap — no reconstruction needed.")
        labels = numpy_to_labels(
            shortened_tracks, node_names,
            video_path=merged_video,
            track_names=track_names,
            skeleton=skeleton,
            provenance={"pipeline_step": "step06_reconstruct"},
        )
        slp_path = output_dir / "data" / filename
        save_slp(labels, slp_path)
        return shortened_tracks, slp_path

    total_frames = frame_remap.total_original_frames
    n_short = shortened_tracks.shape[0]
    _, n_tracks, n_nodes, n_dims = shortened_tracks.shape

    logging.info(
        f"Step 7: reconstructing {total_frames} original frames "
        f"from {n_short} shortened frames")

    full_tracks = np.full(
        (total_frames, n_tracks, n_nodes, n_dims), np.nan,
        dtype=shortened_tracks.dtype)

    # Place shortened data at correct original positions
    kept = frame_remap.get_kept_frames()
    n_place = min(len(kept), n_short)
    for i in range(n_place):
        orig_idx = kept[i]
        if orig_idx < total_frames:
            full_tracks[orig_idx] = shortened_tracks[i]

    # Forward-fill: removed frames inherit previous frame's data
    n_filled = 0
    for f in range(1, total_frames):
        if np.all(np.isnan(full_tracks[f, :, :, 0])):
            full_tracks[f] = full_tracks[f - 1]
            n_filled += 1

    logging.info(f"  Forward-filled {n_filled} removed frames")

    # Save as .slp
    labels = numpy_to_labels(
        full_tracks, node_names,
        video_path=merged_video,
        track_names=track_names,
        skeleton=skeleton,
        provenance={"pipeline_step": "step06_reconstruct"},
    )
    slp_path = output_dir / "data" / filename
    save_slp(labels, slp_path)

    logging.info(
        f"Step 7 complete -> {slp_path.name} "
        f"({full_tracks.shape[0]} frames, "
        f"{full_tracks.nbytes / 1e6:.0f} MB)")
    return full_tracks, slp_path
