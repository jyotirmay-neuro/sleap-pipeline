"""Configuration loading, defaults, and archiving."""

import logging
import shutil
import yaml
from datetime import datetime
from pathlib import Path
from typing import Optional

# ── Built-in defaults (ordered by pipeline step) ─────────────────────────────
DEFAULTS: dict = {
    # General
    "tracking": {
        "max_real_animals": 6,
        "node_head": "head",
        "node_thorax": "thorax",
        "fps_fallback": 30.0,
    },
    "pipeline": {
        "max_cpu_workers": None,
        "generate_full_length_video": False,
    },
    "output": {"video_extensions": ["mp4", "avi", "mov", "mkv"]},
    # Step 1: ROI Selection
    "arena": {"no_crop": False, "padding_px": 100, "reference_frame_index": 0},
    # Step 2: Merge + Crop
    "video_merge": {"keep_audio": False, "min_size_bytes": 1_000_000},
    "crop_merge": {
        "strip_audio": True,
        "output_codec": "libx264",
        "output_crf": 18,
    },
    # Step 2 sub-step: Timestamp validation
    "timestamp_validation": {
        "enabled": True,
        "roi_width_px": 600,
        "roi_height_px": 400,
        "max_drift_sec": 2.0,
    },
    # Step 3: Motion Detection (Argos capture parameters)
    "motion_detection": {
        "kernel_width": 21,
        "threshold": 10,
        "min_area": 100,
        "max_frames_per_chunk": 50000,
        "output_format": "MJPG",
    },
    # Step 4: SLEAP Inference
    "sleap_inference": {
        "centroid_model": None,
        "instance_model": None,
        "batch_size": 4,
        "device": "cuda:0",
        "peak_threshold": 0.35,
        "max_instances": 8,
        "ensure_grayscale": True,
        "tracking_window_size": 20,
        "min_instance_peaks": 1,
        "use_flow": True,
        "candidates_method": "fixed_window",
        "track_matching_method": "hungarian",
        "features": "centroids",
        "scoring_method": "euclidean_dist",
        "scoring_reduction": "mean",
        "of_window_size": 13,
        "of_max_levels": 3,
        "of_img_scale": 0.75,
        "min_new_track_points": 1,
        "min_match_points": 1,
        "filter_overlapping": True,
        "filter_overlapping_method": "iou",
        "filter_overlapping_threshold": 0.75,
        "filter_min_mean_node_score": 0.1,
        "filter_min_instance_score": 0.1,
    },
    # Step 6: Stitch + Merge
    "chunk_matching": {"max_link_dist": 80.0},
    "stitching": {
        "max_stitch_gap": 150,
        "stitch_dist_thresh": 100.0,
        "heading_weight": 50.0,
        "no_link_cost": 150.0,
    },
    # Step 7: Reconstruct
    "interpolation": {"max_interp_frames": 15},
    # Step 8: Metrics
    "metrics": {
        "freeze_vel_thresh": 1.0,
        "heading_dist_thresh": 20.0,
        "orientation_angle": 45.0,
        "bin_size_min": 20,
        "interaction_vicinity_px": 50.0,
        "zone_boundary_width_px": 20.0,
        "accustomisation_sec": 0.0,
    },
    "trajectory_similarity": {
        "downsample": 10,
        "sliding_window_min": 20,
        "trail_spatial_kernel_px": 30.0,
        "trail_min_overlap_frac": 0.3,
    },
    "plot_style": {
        "dpi": 300,
        "fig_width": 10,
        "fig_height": 8,
        "font_family": "sans-serif",
        "font_size_axis_label": 11,
        "font_size_tick": 9,
        "font_size_legend": 8,
        "line_width_track": 1.0,
        "line_width_zone": 1.5,
        "line_width_object": 1.5,
        "track_alpha": 0.8,
        "zone_line_alpha": 0.9,
        "object_line_alpha": 0.9,
        "trajectory_cmap": "viridis",
        "heatmap_cmap": "hot",
        "scatter_point_size": 1.0,
        "scatter_alpha": 0.03,
        "background_frame_alpha": 0.5,
        "gif_fps": 10,
        "gif_window_min": 5,
    },
    "colours": {
        "tracks": [
            "#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4",
            "#42d4f4", "#f032e6", "#bfef45", "#fabed4", "#469990",
        ],
        "zones": [
            "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
            "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
        ],
        "objects": [
            "#d62728", "#9467bd", "#8c564b", "#e377c2", "#17becf",
            "#1f77b4", "#ff7f0e", "#2ca02c", "#bcbd22", "#7f7f7f",
        ],
    },
    "custom_metrics": {
        "perframe": [],
        "summary": [],
        "interanimal": [],
        "plots": [],
    },
    # Step 9: Interactive Track Review & Correction
    "visualization": {
        "backend": "napari",
        "outlier_jump_threshold_px": 200,
        "jump_max_frame_gap": 5,
        "trail_length": 50,
    },
    # Step 10: Labelled Video
    "labelled_video": {
        "trail_length_frames": 60,
        "node_radius_px": 3,
        "edge_width_px": 1,
        "node_alpha": 180,
        "trail_alpha_max": 200,
        "trail_alpha_min": 10,
        "output_codec": "mp4v",
        "arena_crop": True,
    },
}

CONFIG_FILENAME = "pipeline_config.yaml"


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge *override* into *base*, returning a new dict."""
    result = base.copy()
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(result.get(k), dict):
            result[k] = _deep_merge(result[k], v)
        else:
            result[k] = v
    return result


def load_config(search_dir: Optional[Path] = None) -> dict:
    """Load pipeline config from YAML, deep-merged with built-in defaults.

    Search order: *search_dir*, CWD, package ``configs/`` directory.
    """
    pkg_configs = Path(__file__).resolve().parent.parent.parent / "configs"
    search = [d for d in [search_dir, Path.cwd(), pkg_configs] if d]
    for d in search:
        c = (d if d.is_dir() else d.parent) / CONFIG_FILENAME
        if c.exists():
            with open(c) as fh:
                user = yaml.safe_load(fh) or {}
            logging.info(f"Config loaded from {c}")
            return _deep_merge(DEFAULTS, user)
    logging.warning(f"{CONFIG_FILENAME} not found; using built-in defaults.")
    return DEFAULTS.copy()


def archive_config(config_source_dir: Path, session_output_dir: Path) -> None:
    """Copy the config file into the session's ``config/`` folder with a timestamp."""
    cfg_out = session_output_dir / "config"
    cfg_out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    dest = cfg_out / f"{CONFIG_FILENAME.replace('.yaml', '')}_{stamp}.yaml"
    pkg_configs = Path(__file__).resolve().parent.parent.parent / "configs"
    for d in [config_source_dir, Path.cwd(), pkg_configs]:
        src = (d if d.is_dir() else d.parent) / CONFIG_FILENAME
        if src.exists():
            shutil.copy2(src, dest)
            return
    # Fallback: dump defaults
    with open(dest, "w") as fh:
        yaml.dump(DEFAULTS, fh, default_flow_style=False)
