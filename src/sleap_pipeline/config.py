"""Configuration loading, defaults, archiving, and session management.

The ``ConfigManager`` class owns the full config lifecycle:

- **Base config** lives at ``output_dir/pipeline_config.yaml`` (user-editable).
- **Snapshots** are immutable copies in ``output_dir/config/`` stamped by date.
- The pipeline always runs from the *active snapshot*, tracked in
  ``pipeline_state.json`` via its metadata API.
"""

import hashlib
import logging
import shutil
import yaml
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# ── Built-in defaults (ordered by pipeline step) ─────────────────────────────
DEFAULTS: dict = {
    # General
    "tracking": {
        "max_real_animals": 6,
        "node_head": "head",
        "node_thorax": "thorax",
        "fps_fallback": 30.0,
        # Body placement (sleap_pipeline.body). null = resolved automatically.
        "anchor_node": None,
        "body_chain": None,
        "part_distances": None,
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
    # Set enabled=False to skip OCR entirely.
    # ocr_region is normally set via the Step 1 napari GUI; roi_width_px /
    # roi_height_px are only used as a fallback when no region was drawn.
    "timestamp_validation": {
        "enabled": True,
        "roi_width_px": 600,   # fallback: width of bottom-right OCR crop
        "roi_height_px": 400,  # fallback: height of bottom-right OCR crop
        "max_drift_sec": 2.0,
    },
    # Step 3: Motion Detection (Argos capture parameters)
    "motion_detection": {
        "kernel_width": 21,
        "threshold": 10,
        "min_area": 100,
        "max_frames_per_chunk": None,   # null = one chunk for DIPLOMAT, 50000 for SLEAP
        "output_format": "MJPG",
    },
    # Step 4: SLEAP Inference
    # ── model_type choices ────────────────────────────────────────────────
    # top_down             2 models: [centroid, centered_instance]
    #                      Full tracking + max_instances supported.
    # multi_class_topdown  1-2 models: [mc_topdown] or [centroid, mc_topdown]
    #                      Adds identity classification. max_instances ignored.
    # bottom_up            1 model:  [multi_instance/PAF model]
    #                      Full tracking + max_instances + PAF params.
    # multi_class_bottomup 1 model:  [mc_bottomup model]
    #                      Adds identity classification. max_instances + PAF ignored.
    # single_instance      1 model:  [single_instance model]
    #                      Tracking and max_instances ignored.
    # movenet              1 string: ["movenet-thunder"] or ["movenet-lightning"]
    #                      Google MoveNet from TF Hub (no disk path needed).
    #                      Tracking and max_instances not supported.
    #
    # Parameter applicability:
    #   param                  td   mc_td  bu   mc_bu  si   movenet
    #   batch_size              ✓     ✓     ✓     ✓     ✓     ✓
    #   peak_threshold          ✓     ✓     ✓     ✓     ✓     ✓
    #   ensure_grayscale        ✓     ✓     ✓     ✓     ✓     ✓
    #   device                  ✓     ✓     ✓     ✓     ✓     ✓
    #   max_instances           ✓     ✗     ✓     ✗     ✗     ✗
    #   tracker / tracking_*    ✓     ✓     ✓     ✓    opt    ✗
    #   max_edge_length_ratio   ✗     ✗     ✓     ✗     ✗     ✗
    #   dist_penalty_weight     ✗     ✗     ✓     ✗     ✗     ✗
    "sleap_inference": {
        "model_type": None,    # null = auto-infer from models list
        "models": [],
        "batch_size": 4,
        "peak_threshold": 0.2,
        "max_instances": 8,
        "ensure_grayscale": True,
        "device": "auto",      # "auto" | "cpu" | "0" | "1" (GPU index) | "cuda:0" (legacy)
        "tracker": "flow",     # "simple" | "flow" | "simplemaxtracks" | "flowmaxtracks" | None
        "tracking_similarity": "instance",  # instance|centroid|iou|normalized_instance|object_keypoint
        "tracking_match": "greedy",         # greedy | hungarian
        "tracking_window": 5,
        "tracking_robust": 1.0,
        "min_new_track_points": 0,
        "min_match_points": 0,
        "target_instance_count": 0,
        "pre_cull_to_target": 0,
        "pre_cull_iou_threshold": 0.0,
        "post_connect_single_breaks": 0,
        "clean_instance_count": 0,
        "clean_iou_threshold": 0.0,
        "of_img_scale": 1.0,
        "of_window_size": 21,
        "of_max_levels": 3,
        "max_edge_length_ratio": 0.25,  # bottom_up only
        "dist_penalty_weight": 1.0,     # bottom_up only
    },
    # Step 4 backend: "sleap" (sleap-track) or "diplomat".
    # Both write sleap_predictions/chunk_NNN.predictions.slp, so the rest of
    # the pipeline is unaffected by the choice.
    # --zone-use: zone and object use across conditions (cross_session.py).
    "cross_session": {
        "window_min": 10.0,              # rolling window width, minutes
        "step_min": 1.0,                 # rolling window step, minutes
        "min_bout_sec": 0.5,             # shortest run that counts as a bout
        "interaction_diameters": [1.0, 2.0, 3.0],  # circle widths, x object diameter
        "reported_diameter": 2.0,        # the one quoted in tables
        "neutral_zone_names": ["neutral"],  # zones reported apart, not as targets
    },
    # --coupling: who follows whom (coupling.py). pyspi is optional.
    "coupling": {
        "max_lag_s": 5.0,                # longest lead/follow delay considered
        "trail_radius_px": 20.0,         # "on the leader's path": within this
        "min_frames": 50,                # pairs with fewer usable frames skipped
        "pyspi_config": "",              # "" = built-in only; "fast", "sonnet", ...
    },
    # --tune-linking: Optuna search over the stitching settings (tuning.py).
    # Reports only; the config is never changed by it.
    "tuning": {
        "trials": 50,
        "seed": 0,
        "max_frames": None,              # score only the first N shortened frames
        "weights": {"jump": 5.0, "duplicate_sec": 1.0, "lost_sec": 0.5},
        "space": {
            "max_stitch_gap": [10, 600],
            "stitch_dist_thresh": [20.0, 300.0],
            "heading_weight": [0.0, 1.0],
            "no_link_cost": [20.0, 400.0],
        },
    },
    "tracking_backend": "diplomat",
    # Step 4, DIPLOMAT backend. Only read when tracking_backend == "diplomat".
    # DIPLOMAT loads SLEAP-NN checkpoints natively, so it reuses
    # sleap_inference.models (each directory needs training_config.yaml +
    # best.ckpt) unless models is set here.
    "diplomat": {
        "models": [],          # empty = reuse sleap_inference.models
        "num_outputs": None,   # null = tracking.max_real_animals
        "batch_size": None,    # null = sleap_inference.batch_size
        "device": None,        # null = sleap_inference.device
        "predictor": "SegmentedFramePassEngine",
        # Frontend (detection) settings.
        "peak_threshold": 0.1,
        "peak_slack": 1.0,
        # Step 6: "tweak" edits Step 5's linked tracks in the light editor and
        # keeps them as they are; "interact" edits the raw .dipui and needs
        # Step 5 to re-link afterwards.
        "correction_mode": "tweak",
        # interact only: replay Step 5's linking onto the .dipui first. Off by
        # default: the replay was not stable across re-runs.
        "apply_stitch_identities": False,
        "refinement_kernel_size": 5,
        # Fast disk for the .dipui while a chunk tracks (moved beside the
        # predictions afterwards). null = write it beside the video.
        "dipui_dir": None,
        # Tracking settings, passed to the predictor verbatim. Stated
        # explicitly so a DIPLOMAT release cannot silently change behaviour.
        # These match DIPLOMAT 0.4.x defaults except include_skeleton — see
        # workflow_scripts/DIPLOMAT_STEP2_ACTIONS.md for the measurements.
        "predictor_settings": {
            "threshold": 0.001,
            # Dominant quality knob: 100 -> 500 took slot coverage
            # 0.501 -> 0.762 and frames-with-all-animals 0.034 -> 0.488
            # on a 9948-frame 6-animal session, while running faster.
            "max_cells_per_frame": 500,
            "sparsification_mode": "OFFSET_DOMINATION",
            "sparse_upscale_spread": 0.1,
            "relaxed_maximum_radius": 0,
            "segment_size": 1000,
            # Anchor segments on frames where some animals are out of view.
            # DIPLOMAT otherwise accepts only frames with every animal
            # detected; on recordings that show part of an arena none
            # qualify, and the whole session runs from one anchor on one core.
            "partial_fix_frames": True,
            "assignment_algorithm": "hungarian",
            "outlier_threshold": 3.0,
            # Must stay disk-backed: the .dipui that `diplomat interact` needs
            # for manual correction is only written when it is.
            "storage_mode": "hybrid",
            "memory_cache_size": 100,
            "thread_count": None,
            "debug": False,
            "export_frame_path": None,
            "export_final_probs": True,
            "export_all_info": False,
            "full_passes": [
                ["ClusterFrames", {
                    "minimum_cluster_size": 0.1,
                    "max_throwaway_count": 10,
                    "clustering_mode": "COMPLETE",
                    "cluster_with": "ALL",
                }],
                ["OptimizeStandardDeviation", {
                    "bin_size": 2,
                    "ignore_bins_below": 1,
                    "std_multiplier": 3,
                    "DEBUG": False,
                }],
                ["CreateSkeleton", {
                    "linked_parts": None,
                    "part_weights": None,
                    "bin_size": 2,
                    "bin_offset": 0,
                    "max_amplitude": 1,
                    "min_amplitude": 0.2,
                    "std_multiplier": 1,
                    "DEBUG": False,
                }],
            ],
            "segmented_passes": [
                ["MITViterbi", {
                    "standard_deviation": "auto",
                    "amplitude": 1,
                    # Occlusion handling, from the workflow scripts
                    # (2026-09-15): a floor under every transition so a hidden
                    # animal can be picked up where it reappears (0 forbade
                    # it), and enough weight on the obscured state that a
                    # covered part is not forced onto the nearest wrong
                    # detection (1e-8 did that).
                    "lowest_value": 1e-06,
                    "obscured_probability": 0.2,
                    "enter_state_probability": 1e-12,
                    "enter_state_exit_probability": 0.9999,
                    "obscured_survival_max": 200,
                    "gaussian_plateau": None,
                    "square_distances": False,
                    "lowest_skeleton_score": float("-inf"),
                    "occluded_transition_probability": 0.7,
                    # Deliberate deviation from DIPLOMAT's default of True.
                    # CreateSkeleton learns skeletal distances over the whole
                    # video; on long, sparse input those statistics degrade and
                    # this term then suppresses correct candidates. Measured on
                    # a 9948-frame video: 0.74 -> 4.14 bodies/frame with it off.
                    # 0.01 goes with part_weights null (distances learned
                    # from the video). With labelled part_weights in
                    # CreateSkeleton the prior can be firm: 9.0 on the 5-node
                    # recording_rl models. Never use 9.0 with null weights.
                    "include_skeleton": True,
                    "skeleton_weight": 0.01,
                }],
            ],
        },
    },
    # Step 6: Stitch + Merge
    "chunk_matching": {"max_link_dist": 80.0},
    "stitching": {
        "max_stitch_gap": 150,
        "stitch_dist_thresh": 100.0,
        "heading_weight": 0.3,   # dimensionless (x stitch_dist_thresh)
        "no_link_cost": 150.0,
    },
    # Step 7: Reconstruct
    "interpolation": {"max_interp_frames": 15},
    # Step 5: Metrics (metrics calculated in step05_stitch_merge)
    "metrics": {
        "freeze_vel_thresh": 1.0,
        "heading_dist_thresh": 20.0,
        "orientation_angle": 45.0,
        "bin_size_min": 20,
        "interaction_vicinity_px": 50.0,
        "zone_boundary_width_px": 20.0,
        "accustomisation_sec": 0.0,
        "speed_smooth_window_s": 0.25,
        "heading_min_speed_px_s": 5.0,
        "freeze_min_duration_s": 1.0,
        "zone_min_dwell_s": 0.5,
        "interaction_min_duration_s": 0.5,
        "time_bin_min": 5.0,
        "px_per_mm": None,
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
    # See sleap_pipeline/palette.py for how these were chosen and validated.
    # Track slot order is colour-vision-deficiency safe; do not reorder or
    # extend it without re-running the palette validator.
    "colours": {
        "tracks": [
            "#2a78d6", "#eb6834", "#1baf7a", "#eda100",
            "#e87ba4", "#008300", "#4a3aa7", "#e34948",
        ],
        # Zones and objects are arena chrome, not measurements: neutral greys
        # so no outline can be mistaken for an animal's identity colour or
        # compete with a heatmap ramp.
        "zones": [
            "#8e8d88", "#6b6a66", "#a9a8a2", "#55544f",
            "#c0bfb9", "#7d7c77", "#9b9a94", "#403f3b",
        ],
        "objects": [
            "#4a3aa7", "#6b6a66", "#8e8d88", "#55544f",
            "#a9a8a2", "#7d7c77", "#403f3b", "#9b9a94",
        ],
    },
    # Step 7: Interactive Track Review & Correction
    "filtering": {
        "method": "median",
        "window_sec": 0.1,
        "confidence_threshold": 0.0,
        "max_interp_gap_frames": 15,
    },
    "visualization": {
        "backend": "napari",
        "outlier_jump_threshold_px": 200,
        "jump_max_frame_gap": 5,
        "trail_length": 50,
        "swap_detection_window": 50,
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
    # Experiment-level settings (multi-video mode)
    "experiment": {
        "expected_fps": None,          # float or None (checked at step02)
        "fps_tolerance": 0.5,          # warn if |detected - expected| > tol
        "accustomisation_sec": 0.0,    # default obs window start
        "exp_duration_sec": None,      # None = full recording
        "max_parallel_videos": 2,      # dispatcher worker count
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


def _strip_defaults(cfg: dict, defaults: dict) -> dict:
    """Return only the keys/values in *cfg* that differ from *defaults*."""
    result: dict = {}
    for k, v in cfg.items():
        dv = defaults.get(k)
        if isinstance(v, dict) and isinstance(dv, dict):
            sub = _strip_defaults(v, dv)
            if sub:
                result[k] = sub
        elif v != dv:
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


def load_with_override(base_path: Path,
                       override_path: Optional[Path] = None) -> dict:
    """Load config from *base_path*, optionally deep-merging a sparse override.

    Used by the dispatcher to give each video its own merged config:
    ``DEFAULTS → base_path (shared) → override_path (per-video sparse)``.

    Parameters
    ----------
    base_path:
        Shared experiment ``pipeline_config.yaml``.
    override_path:
        Per-video ``config_override.yaml`` (optional; may not exist).
    """
    if not base_path.exists():
        logging.warning(f"Base config not found: {base_path}; using defaults.")
        cfg = DEFAULTS.copy()
    else:
        with open(base_path, encoding="utf-8") as fh:
            user = yaml.safe_load(fh) or {}
        cfg = _deep_merge(DEFAULTS, user)
        logging.debug(f"Config loaded from {base_path}")

    if override_path and override_path.exists():
        with open(override_path, encoding="utf-8") as fh:
            override = yaml.safe_load(fh) or {}
        cfg = _deep_merge(cfg, override)
        logging.debug(f"Config override applied from {override_path}")

    return cfg


def archive_config(config_source_dir: Path, session_output_dir: Path) -> None:
    """Copy the config file into the session's ``config/`` folder with a timestamp.

    .. deprecated::
        Use :class:`ConfigManager` instead.  Retained only for backward
        compatibility with scripts that call it directly.
    """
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


# ── Config file hashing ──────────────────────────────────────────────────────

def _file_sha256(path: Path) -> str:
    """Return the SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def _cfg_get(cfg: dict, dotpath: str, default=None):
    """Retrieve a nested config value using dot-separated keys.

    >>> _cfg_get({"a": {"b": 3}}, "a.b")
    3
    """
    keys = dotpath.split(".")
    node = cfg
    for k in keys:
        if not isinstance(node, dict) or k not in node:
            return default
        node = node[k]
    return node


# ── ConfigManager ─────────────────────────────────────────────────────────────

class ConfigManager:
    """Manages pipeline configuration lifecycle for a session.

    Parameters
    ----------
    output_dir : Path
        Session output directory (e.g. ``main_dir/video01_pipeline``).
    state : PipelineState, optional
        If provided, used to persist the active snapshot ID.  When
        *None*, the manager still works but active-config tracking
        across restarts relies on finding the latest snapshot on disk.
    """

    SNAPSHOT_DIR = "config"
    SNAPSHOT_PREFIX = "config_"

    def __init__(self, output_dir: Path, state=None) -> None:
        self.output_dir = output_dir
        self._state = state
        self._base_path = output_dir / CONFIG_FILENAME
        self._snap_dir = output_dir / self.SNAPSHOT_DIR
        self._cfg: Optional[dict] = None
        self._active_id: Optional[str] = None

        # Restore active snapshot from state if available
        if state is not None:
            self._active_id = state.get_metadata("active_config")

    # ── Base config (user-editable) ────────────────────────────────────

    @property
    def base_config_path(self) -> Path:
        return self._base_path

    def ensure_base_config(self) -> Tuple[dict, bool]:
        """Ensure a base config exists in the session directory.

        Returns ``(config_dict, is_new)`` where *is_new* is ``True``
        when the config was just created from defaults (meaning the
        user should be prompted to review it).
        """
        self._cleanup_editor_backups()
        if self._base_path.exists():
            cfg = self._load_yaml(self._base_path)
            return cfg, False

        # First run — create base config from defaults
        self._base_path.parent.mkdir(parents=True, exist_ok=True)
        self._write_defaults_yaml(self._base_path)
        logging.info(f"Created base config at {self._base_path}")
        cfg = self._load_yaml(self._base_path)
        return cfg, True

    def import_config(self, source: Path) -> None:
        """Import an external config file as the new base config.

        Overwrites the session base config and creates a new snapshot.
        """
        if not source.exists():
            raise FileNotFoundError(f"Config file not found: {source}")
        shutil.copy2(source, self._base_path)
        logging.info(f"Imported config from {source}")
        self.snapshot()

    # ── Snapshots (immutable) ──────────────────────────────────────────

    @property
    def active_snapshot_id(self) -> Optional[str]:
        """Return the active snapshot ID, or None if no snapshot exists."""
        if self._active_id:
            return self._active_id
        # Fallback: find the latest snapshot on disk
        snaps = self.list_snapshots()
        if snaps:
            self._active_id = snaps[-1]["id"]
            return self._active_id
        return None

    def snapshot(self) -> str:
        """Create an immutable snapshot of the current base config.

        Returns the snapshot ID (e.g. ``config_20260406_143022``).
        The new snapshot automatically becomes the active config.
        """
        if not self._base_path.exists():
            raise FileNotFoundError(
                f"No base config to snapshot: {self._base_path}")

        self._snap_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        snap_id = f"{self.SNAPSHOT_PREFIX}{stamp}"
        dest = self._snap_dir / f"{snap_id}.yaml"

        # Avoid duplicate if snapshotted within the same second and
        # content is identical
        if dest.exists():
            if _file_sha256(dest) == _file_sha256(self._base_path):
                self._set_active(snap_id)
                return snap_id
            # Same second, different content — append a counter
            for i in range(2, 100):
                snap_id = f"{self.SNAPSHOT_PREFIX}{stamp}_{i}"
                dest = self._snap_dir / f"{snap_id}.yaml"
                if not dest.exists():
                    break

        shutil.copy2(self._base_path, dest)
        self._set_active(snap_id)
        logging.info(f"Config snapshot created: {snap_id}")
        return snap_id

    def snapshot_if_changed(self) -> Optional[str]:
        """Create a snapshot only if the base config differs from the
        active snapshot.  Returns the new snapshot ID, or *None* if
        nothing changed.
        """
        if not self._base_path.exists():
            return None
        active_path = self._active_snapshot_path()
        if active_path and active_path.exists():
            if _file_sha256(self._base_path) == _file_sha256(active_path):
                return None  # No change
        return self.snapshot()

    def switch_to(self, snap_id: str) -> dict:
        """Activate a specific snapshot.  Returns the loaded config."""
        path = self._snap_dir / f"{snap_id}.yaml"
        if not path.exists():
            raise FileNotFoundError(f"Snapshot not found: {snap_id}")
        self._set_active(snap_id)
        self._cfg = None  # force reload
        logging.info(f"Switched to config snapshot: {snap_id}")
        return self.load_active()

    def list_snapshots(self) -> List[Dict]:
        """Return all snapshots sorted by timestamp.

        Each entry: ``{"id": str, "path": Path, "timestamp": str,
        "hash": str, "active": bool}``.
        """
        if not self._snap_dir.exists():
            return []
        snaps = []
        for f in sorted(self._snap_dir.glob(f"{self.SNAPSHOT_PREFIX}*.yaml")):
            snap_id = f.stem
            # Parse timestamp from ID
            ts_part = snap_id[len(self.SNAPSHOT_PREFIX):]
            try:
                ts = datetime.strptime(
                    ts_part[:15], "%Y%m%d_%H%M%S"
                ).strftime("%Y-%m-%d %H:%M:%S")
            except ValueError:
                ts = ts_part
            snaps.append({
                "id": snap_id,
                "path": f,
                "timestamp": ts,
                "hash": _file_sha256(f),
                "active": snap_id == self._active_id,
            })
        return snaps

    # ── Loading the active config ──────────────────────────────────────

    def load_active(self) -> dict:
        """Load the active snapshot, deep-merged with defaults.

        Falls back to the base config if no snapshot exists yet.
        """
        path = self._active_snapshot_path()
        if path and path.exists():
            self._cfg = self._load_yaml(path)
            return self._cfg

        # No snapshot yet — load base config directly
        if self._base_path.exists():
            self._cfg = self._load_yaml(self._base_path)
            return self._cfg

        logging.warning("No config found; using built-in defaults.")
        self._cfg = DEFAULTS.copy()
        return self._cfg

    @property
    def cfg(self) -> dict:
        """The currently loaded config dict (loads on first access)."""
        if self._cfg is None:
            self.load_active()
        return self._cfg

    @property
    def active_config_hash(self) -> Optional[str]:
        """SHA-256 of the active snapshot file, or None."""
        path = self._active_snapshot_path()
        if path and path.exists():
            return _file_sha256(path)
        if self._base_path.exists():
            return _file_sha256(self._base_path)
        return None

    # ── Writing config back ─────────────────────────────────────────────

    def write_base_config(self, cfg: dict) -> None:
        """Write *cfg* to the base config YAML, replacing its contents.

        Call ``snapshot_if_changed()`` afterwards to create an immutable
        snapshot of the new state.
        """
        self._base_path.parent.mkdir(parents=True, exist_ok=True)
        # Strip DEFAULTS layer so the YAML only stores user overrides
        # that differ from built-in defaults.
        user_layer = _strip_defaults(cfg, DEFAULTS)
        with open(self._base_path, "w") as fh:
            yaml.dump(user_layer, fh,
                      default_flow_style=False, sort_keys=False)
        self._cfg = None  # force reload on next access
        self._cleanup_editor_backups()
        logging.info(f"Base config written to {self._base_path}")

    # ── Internals ──────────────────────────────────────────────────────

    def _set_active(self, snap_id: str) -> None:
        self._active_id = snap_id
        if self._state is not None:
            self._state.set_metadata("active_config", snap_id)

    def _active_snapshot_path(self) -> Optional[Path]:
        if self._active_id:
            return self._snap_dir / f"{self._active_id}.yaml"
        return None

    def _load_yaml(self, path: Path) -> dict:
        with open(path) as fh:
            user = yaml.safe_load(fh) or {}
        return _deep_merge(DEFAULTS, user)

    def _cleanup_editor_backups(self) -> None:
        """Remove ``.save`` / ``.save.N`` backup files left by text editors."""
        if not self._base_path.parent.exists():
            return
        stem = self._base_path.name          # pipeline_config.yaml
        for f in self._base_path.parent.iterdir():
            if f.name.startswith(stem + ".save"):
                try:
                    f.unlink()
                    logging.debug(f"Removed editor backup: {f.name}")
                except OSError:
                    pass

    @staticmethod
    def _write_defaults_yaml(path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as fh:
            yaml.dump(
                DEFAULTS, fh,
                default_flow_style=False, sort_keys=False)

    # ── Migration helper ───────────────────────────────────────────────

    def migrate_legacy_configs(self) -> None:
        """Move old ``pipeline_config_TIMESTAMP.yaml`` files into the
        snapshot directory under the new naming convention.

        Idempotent — safe to call on every startup.
        """
        if not self._snap_dir.exists():
            return
        for f in sorted(self._snap_dir.glob("pipeline_config_*.yaml")):
            old_name = f.stem  # e.g. pipeline_config_20260406_143022
            ts_part = old_name.replace("pipeline_config_", "")
            new_id = f"{self.SNAPSHOT_PREFIX}{ts_part}"
            new_path = f.parent / f"{new_id}.yaml"
            if not new_path.exists():
                f.rename(new_path)
                logging.info(f"Migrated legacy config: {old_name} -> {new_id}")
