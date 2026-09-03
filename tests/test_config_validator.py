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
    cfg = _cfg(tracking_backend="sleap", sleap_inference={"models": [], "centroid_model": None, "instance_model": None})
    errors = validate_step_config(4, cfg)
    assert any("models" in e for e in errors)


def test_step4_nonexistent_path_invalid(tmp_path):
    cfg = _cfg(tracking_backend="sleap", sleap_inference={
        "models": [str(tmp_path / "nope"), str(tmp_path / "nope2")],
    })
    errors = validate_step_config(4, cfg)
    assert errors


def test_step4_existing_paths_valid_new_style(tmp_path):
    cm = tmp_path / "centroid"
    im = tmp_path / "instance"
    cm.mkdir()
    im.mkdir()
    cfg = _cfg(tracking_backend="sleap", sleap_inference={
        "model_type": "top_down",
        "models": [str(cm), str(im)],
        "batch_size": 4,
        "max_instances": 8,
    })
    assert validate_step_config(4, cfg) == []


def test_step4_existing_paths_valid_legacy_style(tmp_path):
    cm = tmp_path / "centroid"
    im = tmp_path / "instance"
    cm.mkdir()
    im.mkdir()
    cfg = _cfg(tracking_backend="sleap", sleap_inference={
        "centroid_model": str(cm),
        "instance_model": str(im),
        "batch_size": 4,
        "max_instances": 8,
    })
    assert validate_step_config(4, cfg) == []


def test_step4_bottomup_single_model_valid(tmp_path):
    m = tmp_path / "bottomup"
    m.mkdir()
    cfg = _cfg(tracking_backend="sleap", sleap_inference={
        "model_type": "bottom_up",
        "models": [str(m)],
        "batch_size": 4,
        "max_instances": 8,
    })
    assert validate_step_config(4, cfg) == []


def test_step4_multi_class_topdown_valid(tmp_path):
    m = tmp_path / "mc_topdown"
    m.mkdir()
    cfg = _cfg(tracking_backend="sleap", sleap_inference={
        "model_type": "multi_class_topdown",
        "models": [str(m)],
        "batch_size": 4,
    })
    assert validate_step_config(4, cfg) == []


def test_step4_multi_class_topdown_two_models_valid(tmp_path):
    cm = tmp_path / "centroid"
    mc = tmp_path / "mc_topdown"
    cm.mkdir()
    mc.mkdir()
    cfg = _cfg(tracking_backend="sleap", sleap_inference={
        "model_type": "multi_class_topdown",
        "models": [str(cm), str(mc)],
        "batch_size": 4,
    })
    assert validate_step_config(4, cfg) == []


def test_step4_multi_class_bottomup_valid(tmp_path):
    m = tmp_path / "mc_bottomup"
    m.mkdir()
    cfg = _cfg(tracking_backend="sleap", sleap_inference={
        "model_type": "multi_class_bottomup",
        "models": [str(m)],
        "batch_size": 4,
    })
    assert validate_step_config(4, cfg) == []


def test_step4_single_instance_valid(tmp_path):
    m = tmp_path / "single"
    m.mkdir()
    cfg = _cfg(tracking_backend="sleap", sleap_inference={
        "model_type": "single_instance",
        "models": [str(m)],
        "batch_size": 4,
    })
    assert validate_step_config(4, cfg) == []


def test_step4_movenet_thunder_valid():
    cfg = _cfg(tracking_backend="sleap", sleap_inference={
        "model_type": "movenet",
        "models": ["movenet-thunder"],
        "batch_size": 4,
    })
    assert validate_step_config(4, cfg) == []


def test_step4_movenet_lightning_valid():
    cfg = _cfg(tracking_backend="sleap", sleap_inference={
        "model_type": "movenet",
        "models": ["movenet-lightning"],
        "batch_size": 4,
    })
    assert validate_step_config(4, cfg) == []


def test_step4_bad_batch_size_invalid(tmp_path):
    m = tmp_path / "model"
    m.mkdir()
    cfg = _cfg(tracking_backend="sleap", sleap_inference={
        "models": [str(m)],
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


# ── Step 4: DIPLOMAT backend ─────────────────────────────────────────────────

def _diplomat_model_dir(base, name):
    """A directory shaped like a sleap-nn training output."""
    d = base / name
    d.mkdir()
    (d / "training_config.yaml").write_text("model_config: {}\n")
    (d / "best.ckpt").write_bytes(b"")
    return d


def test_step4_diplomat_valid_models(tmp_path):
    cm = _diplomat_model_dir(tmp_path, "centroid")
    im = _diplomat_model_dir(tmp_path, "instance")
    cfg = _cfg(tracking_backend="diplomat",
               sleap_inference={"models": [str(cm), str(im)]})
    assert validate_step_config(4, cfg) == []


def test_step4_diplomat_reuses_sleap_models(tmp_path):
    """Model paths should not have to be stated twice."""
    cm = _diplomat_model_dir(tmp_path, "centroid")
    cfg = _cfg(tracking_backend="diplomat",
               sleap_inference={"models": [str(cm)]},
               diplomat={"models": []})
    assert validate_step_config(4, cfg) == []


def test_step4_diplomat_own_models_win(tmp_path):
    cm = _diplomat_model_dir(tmp_path, "centroid")
    cfg = _cfg(tracking_backend="diplomat",
               sleap_inference={"models": ["/does/not/exist"]},
               diplomat={"models": [str(cm)]})
    assert validate_step_config(4, cfg) == []


def test_step4_diplomat_no_models_invalid():
    cfg = _cfg(tracking_backend="diplomat", sleap_inference={"models": []})
    errs = validate_step_config(4, cfg)
    assert len(errs) == 1 and "No models configured" in errs[0]


def test_step4_diplomat_rejects_exported_model_dir(tmp_path):
    """DIPLOMAT loads checkpoints natively, so it needs the training output."""
    d = tmp_path / "exported"
    d.mkdir()
    (d / "model.onnx").write_bytes(b"")
    cfg = _cfg(tracking_backend="diplomat",
               sleap_inference={"models": [str(d)]})
    errs = validate_step_config(4, cfg)
    assert any("training_config.yaml" in e for e in errs)
    assert any("best.ckpt" in e for e in errs)


def test_step4_diplomat_missing_dir_invalid(tmp_path):
    cfg = _cfg(tracking_backend="diplomat",
               sleap_inference={"models": [str(tmp_path / "nope")]})
    errs = validate_step_config(4, cfg)
    assert any("does not exist" in e for e in errs)


def test_step4_diplomat_bad_storage_mode_invalid(tmp_path):
    cm = _diplomat_model_dir(tmp_path, "centroid")
    cfg = _cfg(tracking_backend="diplomat",
               sleap_inference={"models": [str(cm)]},
               diplomat={"predictor_settings": {"storage_mode": "nonsense"}})
    errs = validate_step_config(4, cfg)
    assert any("storage_mode" in e for e in errs)


def test_step4_unknown_backend_invalid():
    cfg = _cfg(tracking_backend="nonsense")
    errs = validate_step_config(4, cfg)
    assert len(errs) == 1 and "must be 'sleap' or 'diplomat'" in errs[0]
