"""Tests for RunManager: archive, prepare_for_rerun, list_runs, manifest."""
import json
from pathlib import Path

import pytest

from sleap_pipeline.run_manager import RunManager, MANIFEST_FILENAME


@pytest.fixture
def output_dir(tmp_path):
    d = tmp_path / "vid01"
    d.mkdir()
    return d


@pytest.fixture
def mgr(output_dir):
    return RunManager(output_dir)


def _make_step1_output(output_dir: Path):
    """Create a fake analysis_config.json (step 1 output)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "analysis_config.json").write_text('{"zones": []}')


def _make_step3_output(output_dir: Path):
    """Create fake step 3 outputs."""
    (output_dir / "data").mkdir(parents=True, exist_ok=True)
    (output_dir / "data" / "frame_remap.json").write_text("{}")
    vids = output_dir / "videos"
    vids.mkdir(exist_ok=True)
    (vids / "motion_shortened_000.avi").write_bytes(b"\x00" * 4)


# ── Init ──────────────────────────────────────────────────────────────────────

def test_manifest_created_after_first_archive(output_dir, mgr):
    # Manifest is written lazily on first archive/save
    _make_step1_output(output_dir)
    mgr.archive_step_output(1)
    assert (output_dir / MANIFEST_FILENAME).exists()


def test_run_count_zero_initially(mgr):
    assert mgr.run_count(1) == 0
    assert mgr.run_count(3) == 0


def test_list_runs_empty_initially(mgr):
    assert mgr.list_runs(1) == []


# ── archive_step_output ───────────────────────────────────────────────────────

def test_archive_returns_none_when_nothing_to_archive(mgr):
    result = mgr.archive_step_output(1)
    assert result is None


def test_archive_step1_creates_run(output_dir, mgr):
    _make_step1_output(output_dir)
    run_id = mgr.archive_step_output(1)
    assert run_id is not None
    assert "run_001" in run_id
    assert mgr.run_count(1) == 1


def test_archive_creates_archive_dir(output_dir, mgr):
    _make_step1_output(output_dir)
    run_id = mgr.archive_step_output(1)
    archive_path = output_dir / "archive" / "step01" / run_id
    assert archive_path.exists()
    assert (archive_path / "analysis_config.json").exists()


def test_archive_does_not_delete_original(output_dir, mgr):
    _make_step1_output(output_dir)
    mgr.archive_step_output(1)
    assert (output_dir / "analysis_config.json").exists()


def test_archive_increments_run_num(output_dir, mgr):
    _make_step1_output(output_dir)
    id1 = mgr.archive_step_output(1)
    id2 = mgr.archive_step_output(1)
    assert id1 != id2
    assert mgr.run_count(1) == 2


def test_archive_crashed_tags_run_id(output_dir, mgr):
    _make_step1_output(output_dir)
    run_id = mgr.archive_step_output(1, crashed=True)
    assert "crashed" in run_id
    runs = mgr.list_runs(1)
    assert runs[0]["crashed"] is True


# ── prepare_for_rerun ─────────────────────────────────────────────────────────

def test_prepare_for_rerun_archives_and_deletes(output_dir, mgr):
    _make_step1_output(output_dir)
    run_id = mgr.prepare_for_rerun(1)
    assert run_id is not None
    # Original file should be gone
    assert not (output_dir / "analysis_config.json").exists()
    # Archive should exist
    assert (output_dir / "archive" / "step01" / run_id / "analysis_config.json").exists()


def test_prepare_for_rerun_no_output_returns_none(output_dir, mgr):
    result = mgr.prepare_for_rerun(1)
    assert result is None


# ── list_runs / manifest ──────────────────────────────────────────────────────

def test_list_runs_after_archive(output_dir, mgr):
    _make_step1_output(output_dir)
    mgr.archive_step_output(1)
    runs = mgr.list_runs(1)
    assert len(runs) == 1
    assert "run_id" in runs[0]
    assert "timestamp" in runs[0]


def test_manifest_persists_across_reload(output_dir):
    mgr1 = RunManager(output_dir)
    _make_step1_output(output_dir)
    mgr1.archive_step_output(1)

    mgr2 = RunManager(output_dir)
    assert mgr2.run_count(1) == 1


def test_run_counts_all_steps(output_dir, mgr):
    _make_step1_output(output_dir)
    mgr.archive_step_output(1)
    counts = mgr.run_counts()
    assert counts.get(1, 0) == 1
    # Steps with no output have 0 or absent
    assert counts.get(3, 0) == 0


# ── restore_run ───────────────────────────────────────────────────────────────

def test_restore_run_brings_back_files(output_dir, mgr):
    _make_step1_output(output_dir)
    run_id = mgr.prepare_for_rerun(1)  # archives + deletes
    assert not (output_dir / "analysis_config.json").exists()

    ok = mgr.restore_run(1, run_id)
    assert ok
    assert (output_dir / "analysis_config.json").exists()


def test_restore_run_unknown_id_returns_false(output_dir, mgr):
    ok = mgr.restore_run(1, "run_999")
    assert not ok


# ── v1 → v2 manifest migration ────────────────────────────────────────────────

def test_v1_manifest_migrated(output_dir):
    """Old v1 manifest (bare list) is silently upgraded to v2."""
    manifest = {
        "version": 1,
        "steps": {
            "step01": [
                {"run_id": "run_001", "timestamp": "2024-01-01", "files": []}
            ]
        },
    }
    (output_dir / MANIFEST_FILENAME).write_text(json.dumps(manifest))
    mgr = RunManager(output_dir)
    # After migration, run_count should reflect the existing run
    assert mgr.run_count(1) == 1
