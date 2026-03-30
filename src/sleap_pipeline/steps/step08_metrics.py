"""Step 8: Metrics calculation and plot generation.

Runs MetricsCalculator on full-length reconstructed tracks and generates
all plots via PlotGenerator.
"""

import logging
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from sleap_pipeline.coord_transform import CoordTransform
from sleap_pipeline.io_utils import save_csvs
from sleap_pipeline.metrics import MetricsCalculator
from sleap_pipeline.plots import PlotGenerator
from sleap_pipeline.utils import extract_arena_frame


def run(tracks: np.ndarray, node_names: List[str],
        output_dir: Path, cfg: dict,
        transform: CoordTransform,
        fps: float,
        zones: list, objects: list,
        merged_video: Optional[Path] = None,
        suffix: str = "") -> dict:
    """Compute metrics and generate plots.

    Parameters
    ----------
    tracks : ndarray, shape (n_frames, n_tracks, n_nodes, 2)
    node_names : list of str
    output_dir : Path
    cfg : dict
    transform : CoordTransform
    fps : float
    zones, objects : list of dict
    merged_video : Path, optional
    suffix : str
        Suffix for output files (e.g. "_corrected").

    Returns
    -------
    dict with keys: perframe_df, rolling_df, cumulative_df, summary_df,
                    interanimal_df, zone_trans_df
    """
    logging.info(f"Step 8: computing metrics ({tracks.shape[0]} frames, "
                 f"{tracks.shape[1]} tracks)")

    # Build the analysis_config dict expected by MetricsCalculator
    analysis_cfg = {"fps": fps, "zones": zones, "objects": objects}

    mc = MetricsCalculator(analysis_cfg, cfg, node_names, transform)
    (perframe_df, rolling_df, cumulative_df, summary_df,
     interanimal_df, zone_trans_df) = mc.compute(tracks)

    # Save CSVs
    save_csvs(output_dir, perframe_df, rolling_df, cumulative_df,
              summary_df, interanimal_df, zone_trans_df, suffix=suffix)

    # Generate plots
    logging.info("Generating plots...")
    arena_frame = None
    if merged_video and merged_video.exists():
        ref_idx = cfg.get("arena", {}).get("reference_frame_index", 0)
        arena_frame = extract_arena_frame(merged_video, ref_idx, transform)

    dirs = {
        "traj": output_dir / "plots" / "trajectories",
        "heatmaps": output_dir / "plots" / "heatmaps",
        "ethogram": output_dir / "plots" / "ethogram",
        "velocity": output_dir / "plots" / "velocity",
        "interanimal": output_dir / "plots" / "interanimal",
    }
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)

    pg = PlotGenerator(
        dirs=dirs, analysis_cfg=analysis_cfg, pipeline_cfg=cfg,
        node_names=node_names, fps=fps, transform=transform,
        arena_frame=arena_frame, suffix=suffix)
    pg.generate_all(tracks, perframe_df, interanimal_df=interanimal_df)

    logging.info(f"Step 8 complete: metrics + plots saved{suffix}")
    return {
        "perframe": perframe_df, "rolling": rolling_df,
        "cumulative": cumulative_df, "summary": summary_df,
        "interanimal": interanimal_df, "zone_transitions": zone_trans_df,
    }
