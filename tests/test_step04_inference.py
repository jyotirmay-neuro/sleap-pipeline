"""Tests for step04 sleap inference: model resolution and command building."""
import pytest
from pathlib import Path
from sleap_pipeline.steps.step04_sleap_inference import (
    _resolve_models,
    _build_command,
    _parse_device_flags,
    _MODEL_TYPES,
    _NO_MAX_INSTANCES,
    _NO_TRACKING,
    _PAF_TYPES,
)


# ── _parse_device_flags ───────────────────────────────────────────────────────

def test_device_auto():
    assert _parse_device_flags("auto") == ["--gpu", "auto"]

def test_device_none():
    assert _parse_device_flags(None) == ["--gpu", "auto"]

def test_device_cpu():
    assert _parse_device_flags("cpu") == ["--cpu"]

def test_device_integer_string():
    assert _parse_device_flags("0") == ["--gpu", "0"]
    assert _parse_device_flags("1") == ["--gpu", "1"]

def test_device_cuda_legacy():
    assert _parse_device_flags("cuda:0") == ["--gpu", "0"]
    assert _parse_device_flags("cuda:2") == ["--gpu", "2"]


# ── _resolve_models ───────────────────────────────────────────────────────────

def test_resolve_top_down(tmp_path):
    cm = tmp_path / "centroid"; cm.mkdir()
    im = tmp_path / "instance"; im.mkdir()
    mtype, models = _resolve_models({
        "model_type": "top_down",
        "models": [str(cm), str(im)],
    })
    assert mtype == "top_down"
    assert len(models) == 2


def test_resolve_top_down_auto_infer(tmp_path):
    cm = tmp_path / "centroid"; cm.mkdir()
    im = tmp_path / "instance"; im.mkdir()
    mtype, models = _resolve_models({"models": [str(cm), str(im)]})
    assert mtype == "top_down"


def test_resolve_multi_class_topdown_one_model(tmp_path):
    m = tmp_path / "mc_td"; m.mkdir()
    mtype, models = _resolve_models({
        "model_type": "multi_class_topdown",
        "models": [str(m)],
    })
    assert mtype == "multi_class_topdown"
    assert len(models) == 1


def test_resolve_multi_class_topdown_two_models(tmp_path):
    cm = tmp_path / "centroid"; cm.mkdir()
    mc = tmp_path / "mc_td"; mc.mkdir()
    mtype, _ = _resolve_models({
        "model_type": "multi_class_topdown",
        "models": [str(cm), str(mc)],
    })
    assert mtype == "multi_class_topdown"


def test_resolve_bottom_up(tmp_path):
    m = tmp_path / "bu"; m.mkdir()
    mtype, models = _resolve_models({
        "model_type": "bottom_up",
        "models": [str(m)],
    })
    assert mtype == "bottom_up"


def test_resolve_multi_class_bottomup(tmp_path):
    m = tmp_path / "mc_bu"; m.mkdir()
    mtype, _ = _resolve_models({
        "model_type": "multi_class_bottomup",
        "models": [str(m)],
    })
    assert mtype == "multi_class_bottomup"


def test_resolve_single_instance(tmp_path):
    m = tmp_path / "si"; m.mkdir()
    mtype, _ = _resolve_models({
        "model_type": "single_instance",
        "models": [str(m)],
    })
    assert mtype == "single_instance"


def test_resolve_movenet_thunder():
    mtype, models = _resolve_models({
        "model_type": "movenet",
        "models": ["movenet-thunder"],
    })
    assert mtype == "movenet"
    assert models == ["movenet-thunder"]


def test_resolve_movenet_lightning():
    mtype, models = _resolve_models({
        "model_type": "movenet",
        "models": ["movenet-lightning"],
    })
    assert mtype == "movenet"


def test_resolve_movenet_auto_infer():
    mtype, _ = _resolve_models({"models": ["movenet-thunder"]})
    assert mtype == "movenet"


def test_resolve_movenet_invalid_id():
    with pytest.raises(ValueError, match="movenet-thunder"):
        _resolve_models({"model_type": "movenet", "models": ["movenet-xl"]})


def test_resolve_legacy_keys(tmp_path):
    cm = tmp_path / "centroid"; cm.mkdir()
    im = tmp_path / "instance"; im.mkdir()
    mtype, models = _resolve_models({
        "centroid_model": str(cm),
        "instance_model": str(im),
    })
    assert mtype == "top_down"
    assert len(models) == 2


def test_resolve_missing_models_raises():
    with pytest.raises(ValueError, match="models"):
        _resolve_models({})


def test_resolve_nonexistent_path_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        _resolve_models({"models": [str(tmp_path / "nope")]})


def test_resolve_top_down_wrong_count_raises(tmp_path):
    m = tmp_path / "m"; m.mkdir()
    with pytest.raises(ValueError, match="top_down requires exactly 2"):
        _resolve_models({"model_type": "top_down", "models": [str(m)]})


def test_resolve_invalid_model_type_raises(tmp_path):
    m = tmp_path / "m"; m.mkdir()
    with pytest.raises(ValueError, match="model_type"):
        _resolve_models({"model_type": "fancy_new_type", "models": [str(m)]})


# ── _build_command ────────────────────────────────────────────────────────────

def _base_sc(**kwargs):
    defaults = {
        "batch_size": 4, "peak_threshold": 0.2, "device": "cpu",
        "ensure_grayscale": True, "max_instances": 8, "tracker": "flow",
        "tracking_similarity": "instance", "tracking_match": "greedy",
        "tracking_window": 5, "tracking_robust": 1.0,
        "min_new_track_points": 0, "min_match_points": 0,
        "of_img_scale": 1.0, "of_window_size": 21, "of_max_levels": 3,
        "max_edge_length_ratio": 0.25, "dist_penalty_weight": 1.0,
    }
    defaults.update(kwargs)
    return defaults


def test_cmd_starts_with_sleap_track(tmp_path):
    m = tmp_path / "m"; m.mkdir()
    cmd = _build_command(Path("v.avi"), Path("o.slp"), "bottom_up", [str(m)], _base_sc())
    assert cmd[0] == "sleap-track"


def test_cmd_top_down_has_max_instances(tmp_path):
    cm = tmp_path / "cm"; cm.mkdir()
    im = tmp_path / "im"; im.mkdir()
    cmd = _build_command(Path("v.avi"), Path("o.slp"), "top_down",
                         [str(cm), str(im)], _base_sc())
    assert "-n" in cmd


def test_cmd_multi_class_topdown_no_max_instances(tmp_path):
    m = tmp_path / "m"; m.mkdir()
    cmd = _build_command(Path("v.avi"), Path("o.slp"), "multi_class_topdown",
                         [str(m)], _base_sc())
    assert "-n" not in cmd


def test_cmd_multi_class_bottomup_no_max_instances(tmp_path):
    m = tmp_path / "m"; m.mkdir()
    cmd = _build_command(Path("v.avi"), Path("o.slp"), "multi_class_bottomup",
                         [str(m)], _base_sc())
    assert "-n" not in cmd


def test_cmd_single_instance_no_max_instances_no_tracking(tmp_path):
    m = tmp_path / "m"; m.mkdir()
    cmd = _build_command(Path("v.avi"), Path("o.slp"), "single_instance",
                         [str(m)], _base_sc())
    assert "-n" not in cmd
    # tracking is optional for single_instance but present when tracker is set
    # (single_instance is NOT in _NO_TRACKING)
    assert "--tracking.tracker" in cmd


def test_cmd_single_instance_no_tracking_when_null(tmp_path):
    m = tmp_path / "m"; m.mkdir()
    cmd = _build_command(Path("v.avi"), Path("o.slp"), "single_instance",
                         [str(m)], _base_sc(tracker=None))
    assert "--tracking.tracker" not in cmd


def test_cmd_movenet_no_max_instances_no_tracking():
    cmd = _build_command(Path("v.avi"), Path("o.slp"), "movenet",
                         ["movenet-thunder"], _base_sc())
    assert "-n" not in cmd
    assert "--tracking.tracker" not in cmd


def test_cmd_movenet_model_string_passed():
    cmd = _build_command(Path("v.avi"), Path("o.slp"), "movenet",
                         ["movenet-thunder"], _base_sc())
    assert "-m" in cmd
    idx = cmd.index("-m")
    assert cmd[idx + 1] == "movenet-thunder"


def test_cmd_bottom_up_has_paf_params(tmp_path):
    m = tmp_path / "m"; m.mkdir()
    cmd = _build_command(Path("v.avi"), Path("o.slp"), "bottom_up",
                         [str(m)], _base_sc())
    assert "--max_edge_length_ratio" in cmd
    assert "--dist_penalty_weight" in cmd


def test_cmd_top_down_no_paf_params(tmp_path):
    cm = tmp_path / "cm"; cm.mkdir()
    im = tmp_path / "im"; im.mkdir()
    cmd = _build_command(Path("v.avi"), Path("o.slp"), "top_down",
                         [str(cm), str(im)], _base_sc())
    assert "--max_edge_length_ratio" not in cmd


def test_cmd_multi_class_bottomup_no_paf_params(tmp_path):
    m = tmp_path / "m"; m.mkdir()
    cmd = _build_command(Path("v.avi"), Path("o.slp"), "multi_class_bottomup",
                         [str(m)], _base_sc())
    assert "--max_edge_length_ratio" not in cmd


def test_cmd_flow_tracker_adds_of_params(tmp_path):
    m = tmp_path / "m"; m.mkdir()
    cmd = _build_command(Path("v.avi"), Path("o.slp"), "bottom_up",
                         [str(m)], _base_sc(tracker="flow"))
    assert "--tracking.of_window_size" in cmd
    assert "--tracking.img_scale" in cmd


def test_cmd_simple_tracker_no_of_params(tmp_path):
    m = tmp_path / "m"; m.mkdir()
    cmd = _build_command(Path("v.avi"), Path("o.slp"), "bottom_up",
                         [str(m)], _base_sc(tracker="simple"))
    assert "--tracking.of_window_size" not in cmd


def test_cmd_no_tracker_skips_tracking_flags(tmp_path):
    m = tmp_path / "m"; m.mkdir()
    cmd = _build_command(Path("v.avi"), Path("o.slp"), "bottom_up",
                         [str(m)], _base_sc(tracker=None))
    assert "--tracking.tracker" not in cmd


def test_cmd_cpu_device():
    cmd = _build_command(Path("v.avi"), Path("o.slp"), "movenet",
                         ["movenet-thunder"], _base_sc(device="cpu"))
    assert "--cpu" in cmd
    assert "--gpu" not in cmd


def test_cmd_output_flag_last(tmp_path):
    m = tmp_path / "m"; m.mkdir()
    cmd = _build_command(Path("v.avi"), Path("o.slp"), "bottom_up",
                         [str(m)], _base_sc())
    assert cmd[-2] == "-o"
    assert cmd[-1] == "o.slp"
