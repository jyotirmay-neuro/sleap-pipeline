"""Step order, and carrying old state files across the renumbering.

Correction sits between the algorithmic quality work and everything derived
from it. Running expansion and metrics first produced CSVs describing tracks
nobody had corrected yet, and made the reviewer work on a different timeline
from the data.
"""

import json

import pytest

from sleap_pipeline.pipeline_state import (
    STEP_NAMES, STEP_NUM_TO_NAME, VALID_STEP_NUMS, PipelineState,
)


def test_correction_sits_between_quality_work_and_expansion():
    order = {name: i for i, name in enumerate(STEP_NAMES)}
    assert order["step05_stitch_merge"] < order["step06_correction"]
    assert order["step06_correction"] < order["step07_expand_metrics"]


def test_notebook_runs_after_the_metrics_it_reads():
    order = {name: i for i, name in enumerate(STEP_NAMES)}
    assert order["step07_expand_metrics"] < order["step08_notebook"]


def test_step_numbers_are_derived_from_the_name_list():
    """Hardcoding the count let VALID_STEP_NUMS drift out of step with
    STEP_NAMES, which is how a stale step number survived in the CLI."""
    assert VALID_STEP_NUMS == list(range(1, len(STEP_NAMES) + 1))
    assert STEP_NUM_TO_NAME[len(STEP_NAMES)] == STEP_NAMES[-1]


def test_every_step_number_has_a_runner():
    from sleap_pipeline.cli import STEP_FUNCS
    assert sorted(STEP_FUNCS) == VALID_STEP_NUMS


def test_each_step_module_is_importable():
    import importlib
    for name in STEP_NAMES:
        importlib.import_module(f"sleap_pipeline.steps.{name}")


# ── Migration ─────────────────────────────────────────────────────────────


def _write_old_state(tmp_path, steps):
    (tmp_path / "pipeline_state.json").write_text(json.dumps({
        "session_id": "vid01", "started_at": "2026-01-01T00:00:00",
        "steps": steps,
    }))


def test_old_state_file_keeps_completed_work(tmp_path):
    """A rename must not read as "never run" and offer to redo finished work."""
    _write_old_state(tmp_path, {
        "step04_sleap_inference": {"status": "complete"},
        "step06_notebook": {"status": "complete", "outputs": ["nb.ipynb"]},
        "step07_correction": {"status": "complete"},
    })
    state = PipelineState(tmp_path, "vid01")

    assert state.get_status("step08_notebook") == "complete"
    assert state.get_status("step06_correction") == "complete"
    assert state.get_status("step04_sleap_inference") == "complete"


def test_migration_carries_the_recorded_details(tmp_path):
    _write_old_state(tmp_path, {
        "step06_notebook": {"status": "complete", "outputs": ["analysis.ipynb"]},
    })
    state = PipelineState(tmp_path, "vid01")
    saved = json.loads((tmp_path / "pipeline_state.json").read_text())
    assert saved["steps"]["step08_notebook"]["outputs"] == ["analysis.ipynb"]


def test_old_names_are_removed_after_migration(tmp_path):
    _write_old_state(tmp_path, {"step07_correction": {"status": "complete"}})
    PipelineState(tmp_path, "vid01")
    saved = json.loads((tmp_path / "pipeline_state.json").read_text())
    assert "step07_correction" not in saved["steps"]


def test_a_genuinely_new_step_starts_pending(tmp_path):
    _write_old_state(tmp_path, {"step05_stitch_merge": {"status": "complete"}})
    state = PipelineState(tmp_path, "vid01")
    assert state.get_status("step07_expand_metrics") == "pending"


def test_migration_does_not_clobber_an_already_migrated_file(tmp_path):
    """Loading twice must be a no-op, not overwrite the new name with the old."""
    _write_old_state(tmp_path, {
        "step06_notebook": {"status": "complete"},
        "step08_notebook": {"status": "pending"},
    })
    state = PipelineState(tmp_path, "vid01")
    assert state.get_status("step08_notebook") == "pending"
    saved = json.loads((tmp_path / "pipeline_state.json").read_text())
    assert "step06_notebook" not in saved["steps"]


def test_every_step_appears_in_a_fresh_state_file(tmp_path):
    state = PipelineState(tmp_path, "vid01")
    for name in STEP_NAMES:
        assert state.get_status(name) == "pending"
