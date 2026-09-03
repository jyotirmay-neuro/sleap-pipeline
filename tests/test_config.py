"""Tests for config loading, deep-merge, _cfg_get, and ConfigManager."""
import yaml
from pathlib import Path

import pytest

from sleap_pipeline.config import (
    DEFAULTS,
    CONFIG_FILENAME,
    _deep_merge,
    _cfg_get,
    _strip_defaults,
    load_config,
    ConfigManager,
)


# ── _deep_merge ───────────────────────────────────────────────────────────────

def test_deep_merge_override_scalar():
    base = {"a": {"x": 1, "y": 2}}
    over = {"a": {"x": 99}}
    result = _deep_merge(base, over)
    assert result["a"]["x"] == 99
    assert result["a"]["y"] == 2


def test_deep_merge_does_not_mutate_base():
    base = {"a": {"x": 1}}
    over = {"a": {"x": 2}}
    _deep_merge(base, over)
    assert base["a"]["x"] == 1


def test_deep_merge_adds_new_keys():
    base = {"a": 1}
    over = {"b": 2}
    result = _deep_merge(base, over)
    assert result["a"] == 1
    assert result["b"] == 2


def test_deep_merge_nested_new_section():
    base = {"a": {"x": 1}}
    over = {"b": {"y": 2}}
    result = _deep_merge(base, over)
    assert result["a"]["x"] == 1
    assert result["b"]["y"] == 2


# ── _cfg_get ──────────────────────────────────────────────────────────────────

def test_cfg_get_top_level():
    cfg = {"tracking": {"max_real_animals": 4}}
    assert _cfg_get(cfg, "tracking") == {"max_real_animals": 4}


def test_cfg_get_dotpath():
    cfg = {"tracking": {"max_real_animals": 4}}
    assert _cfg_get(cfg, "tracking.max_real_animals") == 4


def test_cfg_get_missing_returns_default():
    cfg = {}
    assert _cfg_get(cfg, "no.such.key") is None
    assert _cfg_get(cfg, "no.such.key", default=42) == 42


def test_cfg_get_partial_path():
    cfg = {"a": {"b": {"c": 7}}}
    assert _cfg_get(cfg, "a.b.c") == 7
    assert _cfg_get(cfg, "a.b") == {"c": 7}


# ── _strip_defaults ───────────────────────────────────────────────────────────

def test_strip_defaults_unchanged_returns_empty():
    result = _strip_defaults(DEFAULTS, DEFAULTS)
    assert result == {}


def test_strip_defaults_keeps_overrides():
    cfg = _deep_merge(DEFAULTS, {"tracking": {"max_real_animals": 99}})
    stripped = _strip_defaults(cfg, DEFAULTS)
    assert stripped["tracking"]["max_real_animals"] == 99


# ── DEFAULTS coverage ─────────────────────────────────────────────────────────

def test_defaults_has_required_sections():
    for key in ["tracking", "motion_detection", "sleap_inference",
                "stitching", "metrics"]:
        assert key in DEFAULTS, f"Missing defaults section: {key}"


def test_defaults_sleap_inference_required_keys():
    si = DEFAULTS["sleap_inference"]
    assert "batch_size" in si
    assert "device" in si
    assert "models" in si
    assert "tracker" in si


# ── load_config ───────────────────────────────────────────────────────────────

def test_load_config_returns_defaults_when_no_file(tmp_path):
    cfg = load_config(search_dir=tmp_path)
    # Should include default sections
    assert "tracking" in cfg
    assert "motion_detection" in cfg


def test_load_config_merges_user_yaml(tmp_path):
    user_cfg = {"tracking": {"max_real_animals": 8}}
    (tmp_path / CONFIG_FILENAME).write_text(yaml.dump(user_cfg))
    cfg = load_config(search_dir=tmp_path)
    assert cfg["tracking"]["max_real_animals"] == 8
    # Other defaults preserved
    assert "motion_detection" in cfg


def test_load_config_deep_merge_partial_section(tmp_path):
    user_cfg = {"motion_detection": {"threshold": 20}}
    (tmp_path / CONFIG_FILENAME).write_text(yaml.dump(user_cfg))
    cfg = load_config(search_dir=tmp_path)
    assert cfg["motion_detection"]["threshold"] == 20
    # Other motion_detection defaults still present
    assert "kernel_width" in cfg["motion_detection"]


# ── ConfigManager ─────────────────────────────────────────────────────────────

@pytest.fixture
def mgr(tmp_path):
    d = tmp_path / "out"
    d.mkdir()
    return ConfigManager(d)


def test_config_manager_creates_base_config(mgr):
    cfg, created = mgr.ensure_base_config()
    assert created
    assert mgr.base_config_path.exists()


def test_config_manager_second_ensure_not_created(mgr):
    mgr.ensure_base_config()
    _, created = mgr.ensure_base_config()
    assert not created


def test_config_manager_snapshot(mgr):
    mgr.ensure_base_config()
    snap_id = mgr.snapshot()
    assert snap_id is not None
    snaps = mgr.list_snapshots()
    assert any(s["id"] == snap_id for s in snaps)


def test_config_manager_snapshot_if_changed_no_change(mgr):
    mgr.ensure_base_config()
    mgr.snapshot()
    # No change → snapshot_if_changed should return None
    result = mgr.snapshot_if_changed()
    assert result is None


def test_config_manager_snapshot_if_changed_on_edit(mgr, tmp_path):
    mgr.ensure_base_config()
    mgr.snapshot()
    # Modify the base config
    cfg_path = mgr.base_config_path
    data = yaml.safe_load(cfg_path.read_text()) or {}
    data.setdefault("tracking", {})["max_real_animals"] = 12
    cfg_path.write_text(yaml.dump(data))
    result = mgr.snapshot_if_changed()
    assert result is not None


def test_config_manager_load_active_returns_dict(mgr):
    mgr.ensure_base_config()
    cfg = mgr.load_active()
    assert isinstance(cfg, dict)
    assert "tracking" in cfg


def test_config_manager_import_config(mgr, tmp_path):
    src = tmp_path / "my_config.yaml"
    src.write_text(yaml.dump({"tracking": {"max_real_animals": 3}}))
    mgr.import_config(src)
    cfg = mgr.load_active()
    assert cfg["tracking"]["max_real_animals"] == 3
