"""Tests for PipelineState: lifecycle, crash recovery, persistence."""
import json
from pathlib import Path

import pytest

from sleap_pipeline.pipeline_state import (
    PipelineState,
    STEP_NAMES,
    STEP_NUM_TO_NAME,
    VALID_STEP_NUMS,
    STATE_FILENAME,
)


@pytest.fixture
def state(tmp_path):
    d = tmp_path / "vid"
    d.mkdir()
    return PipelineState(d, video_id="vid01")


# ── Init ──────────────────────────────────────────────────────────────────────

def test_creates_state_file(state, tmp_path):
    assert (tmp_path / "vid" / STATE_FILENAME).exists()


def test_all_steps_pending_initially(state):
    for name in STEP_NAMES:
        assert state.get_status(name) == "pending"


def test_video_id_stored(tmp_path):
    d = tmp_path / "v"
    d.mkdir()
    s = PipelineState(d, video_id="vid99")
    data = json.loads((d / STATE_FILENAME).read_text())
    assert data.get("video_id") == "vid99"


def test_step_num_to_name_covers_all():
    assert set(STEP_NUM_TO_NAME.values()) == set(STEP_NAMES)
    assert list(VALID_STEP_NUMS) == list(range(1, len(STEP_NAMES) + 1))


# ── Lifecycle ─────────────────────────────────────────────────────────────────

def test_mark_running(state):
    name = STEP_NAMES[0]
    state.mark_running(name)
    assert state.get_status(name) == "running"


def test_mark_complete(state):
    name = STEP_NAMES[1]
    state.mark_complete(name, outputs=["data/foo.csv"])
    assert state.get_status(name) == "complete"


def test_mark_failed(state):
    name = STEP_NAMES[2]
    state.mark_failed(name, error="something broke")
    assert state.get_status(name) == "failed"


def test_is_complete(state):
    name = STEP_NAMES[0]
    assert not state.is_complete(name)
    state.mark_complete(name)
    assert state.is_complete(name)


def test_is_failed(state):
    name = STEP_NAMES[0]
    assert state.get_status(name) != "failed"
    state.mark_failed(name)
    assert state.get_status(name) == "failed"


def test_mark_skipped(state):
    name = STEP_NAMES[3]
    state.mark_skipped(name)
    assert state.get_status(name) == "skipped"


def test_reset_step(state):
    name = STEP_NAMES[0]
    state.mark_complete(name)
    state.reset_step(name)
    assert state.get_status(name) == "pending"


# ── Provenance ────────────────────────────────────────────────────────────────

def test_complete_stores_provenance(state):
    name = STEP_NAMES[1]
    state.mark_complete(
        name,
        config_hash="abc123",
        config_values={"batch_size": 4},
        outputs=["data/out.slp"],
    )
    data = json.loads((state.state_path).read_text())
    info = data["steps"][name]
    assert info["config_hash"] == "abc123"
    assert info["config_values_used"]["batch_size"] == 4
    assert "data/out.slp" in info["outputs"]


# ── Persistence ───────────────────────────────────────────────────────────────

def test_state_persists_across_reload(tmp_path):
    d = tmp_path / "v"
    d.mkdir()
    s = PipelineState(d, video_id="v1")
    s.mark_complete(STEP_NAMES[0])
    s2 = PipelineState(d, video_id="v1")
    assert s2.is_complete(STEP_NAMES[0])


# ── Crash recovery ────────────────────────────────────────────────────────────

def test_running_state_on_reload_becomes_failed(tmp_path):
    d = tmp_path / "v"
    d.mkdir()
    s = PipelineState(d)
    name = STEP_NAMES[1]
    s.mark_running(name)
    # Simulate crash: reload without calling mark_complete/failed
    s2 = PipelineState(d)
    assert s2.get_status(name) == "failed"


def test_crashed_step_has_needs_cleanup_flag(tmp_path):
    d = tmp_path / "v"
    d.mkdir()
    s = PipelineState(d)
    name = STEP_NAMES[0]
    s.mark_running(name)
    s2 = PipelineState(d)
    data = json.loads((d / STATE_FILENAME).read_text())
    assert data["steps"][name].get("needs_cleanup") is True


# ── Summary / queries ─────────────────────────────────────────────────────────

def test_summary_returns_all_steps(state):
    statuses = state.summary()
    assert set(statuses.keys()) == set(STEP_NAMES)


def test_summary_all_pending_initially(state):
    statuses = state.summary()
    assert all(v == "pending" for v in statuses.values())


def test_summary_reflects_completed(state):
    state.mark_complete(STEP_NAMES[0])
    state.mark_complete(STEP_NAMES[2])
    statuses = state.summary()
    assert statuses[STEP_NAMES[0]] == "complete"
    assert statuses[STEP_NAMES[2]] == "complete"
    # others still pending
    assert statuses[STEP_NAMES[1]] == "pending"


def test_all_steps_info_keys(state):
    info = state.all_steps_info()
    assert set(info.keys()) == set(STEP_NAMES)
