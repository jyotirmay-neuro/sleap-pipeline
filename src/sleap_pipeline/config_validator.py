"""Per-step configuration validation.

Each pipeline step declares which config keys it requires and what
constitutes a valid value.  ``validate_step_config`` is called
before executing a step and returns a list of human-readable error
messages.  An empty list means the config is valid for that step.
"""

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional

from sleap_pipeline.config import _cfg_get

# ── Rule definition ───────────────────────────────────────────────────────────


@dataclass
class ConfigRule:
    """A single validation rule for a config key.

    Parameters
    ----------
    key : str
        Dot-separated config path (e.g. ``"sleap_inference.centroid_model"``).
    check : callable
        ``check(value) -> bool``.  Return *True* when valid.
    message : str
        Human-readable description of what the key should be.
    required : bool
        If *True* the key must be present and non-None.  If *False*
        the check is only applied when the key is present.
    """

    key: str
    check: Callable
    message: str
    required: bool = True


# ── Helpers used in lambdas ───────────────────────────────────────────────────

def _is_positive_int(v) -> bool:
    return isinstance(v, int) and v > 0


def _is_positive_number(v) -> bool:
    return isinstance(v, (int, float)) and v > 0


def _is_non_negative_number(v) -> bool:
    return isinstance(v, (int, float)) and v >= 0


def _is_positive_odd_int(v) -> bool:
    return isinstance(v, int) and v > 0 and v % 2 == 1


def _is_existing_path(v) -> bool:
    return bool(v) and Path(str(v)).exists()


def _is_nonempty_string(v) -> bool:
    return isinstance(v, str) and len(v.strip()) > 0


# ── Per-step validation rules ────────────────────────────────────────────────
#
# Steps without entries (1, 6, 10) have no config requirements
# or only use values that always have safe defaults.

STEP_VALIDATIONS: Dict[int, List[ConfigRule]] = {
    2: [
        ConfigRule(
            "tracking.fps_fallback",
            _is_positive_number,
            "tracking.fps_fallback must be a positive number"),
    ],
    3: [
        ConfigRule(
            "motion_detection.kernel_width",
            _is_positive_odd_int,
            "motion_detection.kernel_width must be a positive odd integer "
            "(e.g. 5, 11, 21)"),
        ConfigRule(
            "motion_detection.threshold",
            _is_positive_int,
            "motion_detection.threshold must be a positive integer"),
        ConfigRule(
            "motion_detection.min_area",
            _is_positive_int,
            "motion_detection.min_area must be a positive integer"),
        ConfigRule(
            "motion_detection.max_frames_per_chunk",
            _is_positive_int,
            "motion_detection.max_frames_per_chunk must be a positive integer"),
    ],
    4: [
        ConfigRule(
            "sleap_inference.batch_size",
            _is_positive_int,
            "sleap_inference.batch_size must be a positive integer"),
        ConfigRule(
            "sleap_inference.max_instances",
            _is_positive_int,
            "sleap_inference.max_instances must be a positive integer"),
    ],
    5: [
        ConfigRule(
            "tracking.max_real_animals",
            _is_positive_int,
            "tracking.max_real_animals must be a positive integer"),
        ConfigRule(
            "chunk_matching.max_link_dist",
            _is_positive_number,
            "chunk_matching.max_link_dist must be a positive number"),
        ConfigRule(
            "stitching.max_stitch_gap",
            _is_positive_int,
            "stitching.max_stitch_gap must be a positive integer"),
        ConfigRule(
            "stitching.stitch_dist_thresh",
            _is_positive_number,
            "stitching.stitch_dist_thresh must be a positive number"),
    ],
    7: [
        ConfigRule(
            "metrics.freeze_vel_thresh",
            _is_non_negative_number,
            "metrics.freeze_vel_thresh must be a non-negative number"),
        ConfigRule(
            "metrics.bin_size_min",
            _is_positive_int,
            "metrics.bin_size_min must be a positive integer",
            required=False),
    ],
    8: [
        ConfigRule(
            "visualization.outlier_jump_threshold_px",
            _is_positive_number,
            "visualization.outlier_jump_threshold_px must be a positive number"),
    ],
    9: [
        ConfigRule(
            "labelled_video.trail_length_frames",
            _is_positive_int,
            "labelled_video.trail_length_frames must be a positive integer"),
        ConfigRule(
            "labelled_video.node_radius_px",
            _is_positive_int,
            "labelled_video.node_radius_px must be a positive integer"),
    ],
}

# Config keys each step actually reads (used for provenance logging).
# Only the *top-level section* keys are listed; all sub-keys within
# each section are considered "used" when the section is read.
STEP_CONFIG_SECTIONS: Dict[int, List[str]] = {
    1:  [],
    2:  ["video_merge", "crop_merge", "timestamp_validation", "tracking"],
    3:  ["motion_detection"],
    4:  ["sleap_inference", "diplomat"],
    5:  ["tracking", "chunk_matching", "stitching", "interpolation"],
    6:  [],
    7:  ["metrics", "trajectory_similarity", "plot_style", "colours", "arena"],
    8:  ["visualization", "tracking", "colours"],
    9:  ["labelled_video", "pipeline"],
    10: [],
}


def validate_step_config(step_num: int, cfg: dict) -> List[str]:
    """Validate config for a specific step.

    Returns a list of error messages.  Empty list means the config
    is valid for the given step.
    """
    rules = STEP_VALIDATIONS.get(step_num, [])
    errors: List[str] = []
    for rule in rules:
        value = _cfg_get(cfg, rule.key)
        if value is None:
            if rule.required:
                errors.append(
                    f"{rule.key} is not set. {rule.message}")
            continue
        try:
            if not rule.check(value):
                errors.append(
                    f"{rule.key} = {value!r} — {rule.message}")
        except Exception as exc:
            errors.append(
                f"{rule.key} = {value!r} — validation error: {exc}")

    # Step 4: validate model paths (cross-key check)
    if step_num == 4:
        errors.extend(_validate_step4_models(cfg))

    return errors


_MOVENET_IDS = {"movenet-thunder", "movenet-lightning"}


def _validate_step4_models(cfg: dict) -> List[str]:
    """Check that at least one model source is configured and paths exist."""
    backend = str(cfg.get("tracking_backend", "sleap")).strip().lower()
    if backend not in ("sleap", "diplomat"):
        return [f"tracking_backend must be 'sleap' or 'diplomat', got {backend!r}"]
    if backend == "diplomat":
        return _validate_step4_diplomat(cfg)

    sc = cfg.get("sleap_inference", {})
    models_list = [str(m) for m in (sc.get("models") or [])]

    # Accept legacy centroid_model / instance_model as fallback
    legacy = [sc.get("centroid_model"), sc.get("instance_model")]
    legacy = [str(m) for m in legacy if m]

    combined = models_list + legacy
    if not combined:
        return [
            "sleap_inference.models is not set. Provide model paths:\n"
            "  top_down:            models: [centroid_model, centered_instance_model]\n"
            "  multi_class_topdown: models: [mc_topdown_model]  # or [centroid, mc_topdown]\n"
            "  bottom_up:           models: [bottomup_model]\n"
            "  multi_class_bottomup:models: [mc_bottomup_model]\n"
            "  single_instance:     models: [single_instance_model]\n"
            "  movenet:             models: [movenet-thunder]  # or movenet-lightning"
        ]

    errs = []
    for m in combined:
        # MoveNet uses string identifiers, not disk paths — skip existence check
        if m.lower() in _MOVENET_IDS:
            continue
        if not _is_existing_path(m):
            errs.append(f"sleap_inference model path does not exist: {m}")
    return errs


def _validate_step4_diplomat(cfg: dict) -> List[str]:
    """Validate the DIPLOMAT backend's models and settings.

    DIPLOMAT loads SLEAP-NN checkpoints directly rather than an exported model,
    so each directory must hold the training artefacts.
    """
    dc = cfg.get("diplomat", {}) or {}
    models = [str(m) for m in (dc.get("models")
                               or cfg.get("sleap_inference", {}).get("models")
                               or [])]
    if not models:
        return [
            "No models configured for the DIPLOMAT backend. Set "
            "sleap_inference.models (shared with the SLEAP backend) or "
            "diplomat.models to your trained SLEAP-NN model directories:\n"
            "  top_down: [<centroid_dir>, <centered_instance_dir>]"
        ]

    errs = []
    for m in models:
        path = Path(m)
        if not path.is_dir():
            errs.append(f"diplomat model directory does not exist: {m}")
            continue
        for required in ("training_config.yaml", "best.ckpt"):
            if not (path / required).is_file():
                errs.append(
                    f"diplomat model directory {m} is missing {required}. "
                    "DIPLOMAT loads SLEAP-NN checkpoints natively and needs the "
                    "training output directory, not an exported model.")

    settings = dc.get("predictor_settings") or {}
    storage = str(settings.get("storage_mode", "hybrid")).lower()
    if storage not in ("disk", "hybrid", "memory"):
        errs.append(
            f"diplomat.predictor_settings.storage_mode must be disk, hybrid or "
            f"memory, got {storage!r}")

    return errs


def get_step_config_values(step_num: int, cfg: dict) -> Dict[str, object]:
    """Extract the config values actually used by a step.

    Returns a flat dict of ``dotpath: value`` pairs suitable for
    recording in the provenance ledger.
    """
    sections = STEP_CONFIG_SECTIONS.get(step_num, [])
    values: Dict[str, object] = {}
    for section in sections:
        sub = cfg.get(section, {})
        if isinstance(sub, dict):
            for k, v in sub.items():
                values[f"{section}.{k}"] = v
        else:
            values[section] = sub
    return values
