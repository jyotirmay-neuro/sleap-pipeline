"""Step 6: Stitch and merge SLEAP prediction chunks.

Loads each chunk's .slp predictions, harmonises track IDs at chunk boundaries,
runs global stitching, interpolates short gaps, and saves a unified .slp file.
"""

import logging
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import sleap_io

from sleap_pipeline.io_utils import (
    load_slp_to_array, numpy_to_labels, save_slp,
)
from sleap_pipeline.stitcher import ChunkMerger, GlobalStitcher, interpolate_gaps


def run(slp_files: List[Path], output_dir: Path, cfg: dict,
        video_path: Optional[Path] = None,
        ) -> Tuple[np.ndarray, List[str], Path]:
    """Stitch chunk predictions into a unified .slp file.

    Parameters
    ----------
    slp_files : list of Path
        ``.predictions.slp`` files from Step 4.
    output_dir : Path
        Session output directory.
    cfg : dict
        Pipeline config.
    video_path : Path, optional
        Video to reference in the output .slp file.

    Returns
    -------
    tracks : ndarray, shape (n_frames, n_tracks, n_nodes, 2)
    node_names : list of str
    slp_path : Path
        Path to the saved .slp file.
    """
    max_animals = cfg["tracking"]["max_real_animals"]

    # Load all chunks
    logging.info(f"Step 6: loading {len(slp_files)} prediction chunks")
    chunk_arrays = []
    chunk_labels = []
    canonical_nodes = None
    skeleton = None

    for i, slp_path in enumerate(slp_files):
        data, nodes, labels = load_slp_to_array(
            slp_path, node_names_ref=canonical_nodes,
            max_animals=max_animals)
        if canonical_nodes is None:
            canonical_nodes = nodes
        if skeleton is None and labels.skeletons:
            skeleton = labels.skeletons[0]
        chunk_arrays.append({"data": data, "nodes": nodes})
        chunk_labels.append(labels)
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

    # Build track names from config animal count
    n_tracks = tracks.shape[1]
    track_names = [f"animal_{t}" for t in range(n_tracks)]

    # Save as .slp
    labels_out = numpy_to_labels(
        tracks, node_names,
        video_path=video_path,
        track_names=track_names,
        skeleton=skeleton,
        provenance={"pipeline_step": "step05_stitch_merge"},
    )
    slp_out = output_dir / "data" / "stitched_shortened_tracks.slp"
    save_slp(labels_out, slp_out)

    logging.info(f"Step 6 complete -> {slp_out.name}")
    return tracks, node_names, slp_out
