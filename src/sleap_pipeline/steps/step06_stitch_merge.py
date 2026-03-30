"""Step 6: Stitch and merge SLEAP prediction chunks.

Loads each chunk's predictions (or corrected versions from argos), harmonises
track IDs at chunk boundaries, runs global stitching, and interpolates short gaps.
"""

import logging
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from sleap_pipeline.io_utils import load_slp_to_array, save_hdf5
from sleap_pipeline.stitcher import ChunkMerger, GlobalStitcher, interpolate_gaps


def run(slp_files: List[Path], output_dir: Path, cfg: dict,
        corrected_csv_dir: Optional[Path] = None
        ) -> Tuple[np.ndarray, List[str], Path]:
    """Stitch chunk predictions into a unified track array.

    Parameters
    ----------
    slp_files : list of Path
        ``.predictions.slp`` files from Step 4.
    output_dir : Path
        Session output directory.
    cfg : dict
        Pipeline config.
    corrected_csv_dir : Path, optional
        Directory with argos-corrected CSVs (not yet implemented).

    Returns
    -------
    tracks : ndarray, shape (n_frames, n_tracks, n_nodes, 2)
    node_names : list of str
    h5_path : Path
        Path to the saved HDF5 file.
    """
    max_animals = cfg["tracking"]["max_real_animals"]

    # Load all chunks
    logging.info(f"Step 6: loading {len(slp_files)} prediction chunks")
    chunk_arrays = []
    canonical_nodes = None

    for i, slp_path in enumerate(slp_files):
        data, nodes = load_slp_to_array(slp_path, node_names_ref=canonical_nodes,
                                        max_animals=max_animals)
        if canonical_nodes is None:
            canonical_nodes = nodes
        chunk_arrays.append({"data": data, "nodes": nodes})
        logging.info(
            f"  Chunk {i}: {data.shape[0]} frames, "
            f"{data.shape[1]} tracks, {data.shape[2]} nodes")

    # Merge chunks with ID harmonisation
    merger = ChunkMerger(cfg, node_names_hint=canonical_nodes)
    merged, node_names = merger.merge_from_arrays(chunk_arrays)
    logging.info(f"  Merged shape: {merged.shape}")

    # Global stitching
    stitcher = GlobalStitcher(node_names, cfg)
    stitched = stitcher.stitch(merged)
    logging.info(f"  Stitched shape: {stitched.shape}")

    # Interpolate short gaps
    max_interp = cfg["interpolation"]["max_interp_frames"]
    tracks = interpolate_gaps(stitched, max_interp)
    logging.info(f"  Interpolated gaps <= {max_interp} frames")

    # Save
    h5_path = save_hdf5(
        output_dir, tracks, node_names,
        fps=cfg["tracking"].get("fps_fallback", 30.0),
        vid_id=output_dir.name,
        frame_map=None, transform=_identity_transform(),
        merged_video=None,
        filename="stitched_shortened_tracks.h5")

    logging.info(f"Step 6 complete -> {h5_path.name}")
    return tracks, node_names, h5_path


def _identity_transform():
    """Return a no-crop CoordTransform for intermediate saves."""
    from sleap_pipeline.coord_transform import CoordTransform
    return CoordTransform(no_crop=True)
