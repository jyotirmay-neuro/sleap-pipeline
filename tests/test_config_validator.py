"""Tests for validate_step_config across all steps."""
from pathlib import Path

import pytest

from sleap_pipeline.config import DEFAULTS, _deep_merge
from sleap_pipeline.config_validator import validate_step_config


def _cfg(**overrides):
    """Return DEFAULTS deep-merged with *overrides*."""
    return _deep_merge(DEFAULTS, overrides)


# ── Step 2 ────────────────────────────────────────────────────────────────────

def test_step2_valid():
    cfg = _cfg(tracking={"fps_fallback": 25.0})
    assert validate_step_config(2, cfg) == []


def test_step2_invalid_fps_fallback():
    cfg = _cfg(tracking={"fps_fallback": 0})
    errors = validate_step_config(2, cfg)
    assert any("fps_fallback" in e for e in errors)


def test_step2_negative_fps_fallback():
    cfg = _cfg(tracking={"fps_fallback": -1.0})
    errors = validate_step_config(2, cfg)
    assert errors


# ── Step 3 ────────────────────────────────────────────────────────────────────

def test_step3_valid():
    cfg = _cfg(motion_detection={
        "kernel_width": 21,
        "threshold": 10,
        "min_area": 100,
        "max_frames_per_chunk": 50000,
    })
    assert validate_step_config(3, cfg) == []


def test_step3_even_kernel_width_invalid():
    cfg = _cfg(motion_detection={"kernel_width": 20})
    errors = validate_step_config(3, cfg)
    assert any("kernel_width" in e for e in errors)


def test_step3_zero_threshold_invalid():
    cfg = _cfg(motion_detection={"threshold": 0})
    errors = validate_step_config(3, cfg)
    assert any("threshold" in e for e in errors)


def test_step3_zero_min_area_invalid():
    cfg = _cfg(motion_detection={"min_area": 0})
    errors = validate_step_config(3, cfg)
    assert errors


def test_step3_zero_chunk_size_invalid():
    cfg = _cfg(motion_detection={"max_frames_per_chunk": 0})
    errors = validate_step_config(3, cfg)
    assert errors


# ── Step 4 ────────────────────────────────────────────────────────────────────

def test_step4_missing_models_invalid(tmp_path):
    cfg = _cfg(sleap_inference={"centroid_model": None, "instance_model": None})
    errors = validate_step_config(4, cfg)
    assert any("centroid_model" in e for e in errors)
    assert any("instance_model" in e for e in errors)


def test_step4_nonexistent_path_invalid(tmp_path):
    cfg = _cfg(sleap_inference={
        "centroid_model": str(tmp_path / "nope"),
        "instance_model": str(tmp_path / "nope2"),
    })
    errors = validate_step_config(4, cfg)
    assert errors


def test_step4_existing_paths_valid(tmp_path):
    cm = tmp_path / "centroid"
    im = tmp_path / "instance"
    cm.mkdir()
    im.mkdir()
    cfg = _cfg(sleap_inference={
        "centroid_model": str(cm),
        "instance_model": str(im),
        "batch_size": 4,
        "max_instances": 8,
    })
    assert validate_step_config(4, cfg) == []


def test_step4_bad_batch_size_invalid(tmp_path):
    cm = tmp_path / "cm"
    im = tmp_path / "im"
    cm.mkdir()
    im.mkdir()
    cfg = _cfg(sleap_inference={
        "centroid_model": str(cm),
        "instance_model": str(im),
        "batch_size": 0,
        "max_instances": 8,
    })
    errors = validate_step_config(4, cfg)
    assert any("batch_size" in e for e in errors)


# ── Step 5 ────────────────────────────────────────────────────────────────────

def test_step5_valid():
    cfg = _cfg(
        tracking={"max_real_animals": 4},
        chunk_matching={"max_link_dist": 100.0},
        stitching={"max_stitch_gap": 150, "stitch_dist_thresh": 100.0},
    )
    assert validate_step_config(5, cfg) == []


def test_step5_zero_animals_invalid():
    cfg = _cfg(tracking={"max_real_animals": 0})
    errors = validate_step_config(5, cfg)
    assert any("max_real_animals" in e for e in errors)


def test_step5_negative_dist_invalid():
    cfg = _cfg(
        tracking={"max_real_animals": 2},
        chunk_matching={"max_link_dist": -1.0},
        stitching={"max_stitch_gap": 10, "stitch_dist_thresh": 50.0},
    )
    errors = validate_step_config(5, cfg)
    assert errors


# ── Step 7 ────────────────────────────────────────────────────────────────────

def test_step7_valid():
    cfg = _cfg(metrics={"freeze_vel_thresh": 1.0})
    assert validate_step_config(7, cfg) == []


def test_step7_zero_freeze_vel_valid():
    # 0 is non-negative so valid
    cfg = _cfg(metrics={"freeze_vel_thresh": 0.0})
    assert validate_step_config(7, cfg) == []


def test_step7_negative_freeze_vel_invalid():
    cfg = _cfg(metrics={"freeze_vel_thresh": -0.5})
    errors = validate_step_config(7, cfg)
    assert errors


# ── Steps with no rules ───────────────────────────────────────────────────────

def test_step1_no_rules():
    assert validate_step_config(1, DEFAULTS) == []


def test_step6_no_rules():
    assert validate_step_config(6, DEFAULTS) == []


# ── Unknown step ──────────────────────────────────────────────────────────────

def test_unknown_step_no_errors():
    assert validate_step_config(99, DEFAULTS) == []
