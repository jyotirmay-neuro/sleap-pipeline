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
