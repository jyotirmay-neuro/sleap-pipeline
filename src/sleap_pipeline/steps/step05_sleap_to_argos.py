"""Step 5: Convert SLEAP predictions to argos CSV format.

Produces per-chunk CSV files with columns ``frame, trackid, x, y, w, h``
so the user can load them into the argos review tool for manual correction.
"""

import logging
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
import sleap_io


def run(slp_files: List[Path], output_dir: Path, cfg: dict,
        node_name: str = "thorax") -> List[Path]:
    """Convert SLEAP ``.slp`` files to argos-compatible CSV format.

    Parameters
    ----------
    slp_files : list of Path
        ``.predictions.slp`` files from Step 4.
    output_dir : Path
        Session output directory.
    cfg : dict
        Pipeline config.
    node_name : str
        Name of the node to use for bounding-box centre (default: thorax).

    Returns
    -------
    list of Path
        Paths to the produced CSV files.
    """
    csv_dir = output_dir / "argos_csv"
    csv_dir.mkdir(parents=True, exist_ok=True)

    csv_outputs: List[Path] = []
    global_frame = 0

    for i, slp_path in enumerate(slp_files):
        stem = f"chunk_{i:03d}_tracks"
        csv_path = csv_dir / f"{stem}.csv"

        # Resume check
        if csv_path.exists() and csv_path.stat().st_size > 0:
            logging.info(f"  {stem}: CSV exists — skipping")
            labels = sleap_io.load_slp(str(slp_path))
            global_frame += len(labels.labeled_frames)
            csv_outputs.append(csv_path)
            continue

        labels = sleap_io.load_slp(str(slp_path))
        node_index = _find_node_index(labels, node_name)

        coords = _extract_thorax(labels, node_index)
        n_frames, n_individuals, _ = coords.shape

        rows = []
        box_size = 20
        for f in range(n_frames):
            for ind in range(n_individuals):
                x, y = coords[f, ind]
                if np.isfinite(x) and np.isfinite(y):
                    rows.append({
                        "frame": global_frame + f,
                        "trackid": ind,
                        "x": x - box_size / 2,
                        "y": y - box_size / 2,
                        "w": box_size,
                        "h": box_size,
                    })

        df = pd.DataFrame(rows)
        df.to_csv(csv_path, index=False)
        csv_outputs.append(csv_path)
        global_frame += n_frames
        logging.info(f"  {stem}: {len(rows)} detections, {n_frames} frames")

    logging.info(f"Step 5 complete: {len(csv_outputs)} CSV files")
    return csv_outputs


def _find_node_index(labels, node_name: str) -> int:
    """Find the index of a named node in the skeleton."""
    if labels.skeletons:
        for i, node in enumerate(labels.skeletons[0].nodes):
            if node.name.lower() == node_name.lower():
                return i
    return 1  # fallback to index 1 (typically thorax)


def _extract_thorax(labels, node_index: int = 1) -> np.ndarray:
    """Extract coordinates for a single node from sleap-io Labels.

    Returns
    -------
    ndarray, shape (n_frames, n_individuals, 2)
        Coordinates with NaN for missing detections.
    """
    lfs = labels.labeled_frames
    if not lfs:
        return np.zeros((0, 0, 2))

    n_individuals = max(len(lf.instances) for lf in lfs)
    n_frames = len(lfs)
    coords = np.full((n_frames, n_individuals, 2), np.nan)

    for f, lf in enumerate(lfs):
        for ind, inst in enumerate(lf.instances):
            if node_index >= len(inst.points):
                continue
            pt = inst.points[node_index]
            x, y = pt["xy"]
            if np.isfinite(x) and np.isfinite(y):
                coords[f, ind] = (x, y)

    return coords
