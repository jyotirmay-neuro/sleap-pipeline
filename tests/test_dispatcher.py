"""Smoke tests for dispatcher work-planning logic (no subprocess execution)."""
import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from sleap_pipeline.experiment import Experiment
from sleap_pipeline.dispatcher import (
    DispatchReport,
    _build_work_items,
    SLEAP_STEP_NAME,
    INTERACTIVE_STEPS,
)
from sleap_pipeline.pipeline_state import PipelineState, STEP_NAMES


@pytest.fixture
def exp_with_roi(tmp_path):
    exp = Experiment.create(
        root=tmp_path / "disp_exp",
        name="disp-test",
        conditions=["ctrl"],
    )
    src = tmp_path / "src"
    src.mkdir()
    vid_id = exp.add_video(source_dir=src, condition="ctrl", replicate=1)

    # Create vid_dir and ROI file (required precondition)
    vid_dir = exp.get_video_dir(vid_id)
    vid_dir.mkdir(parents=True, exist_ok=True)
    (vid_dir / "analysis_config.json").write_text(json.dumps({"zones": []}))

    return exp, vid_id


def test_dispatch_report_all_ok():
    r = DispatchReport(succeeded=["a", "b"])
    assert r.all_ok
    assert "2 OK" in r.summary()


def test_dispatch_report_failed():
    r = DispatchReport(succeeded=["a"], failed=["b"],
                       errors={"b": "timeout"})
    assert not r.all_ok
    assert "1 failed" in r.summary()


def test_build_work_items_no_roi(tmp_path):
    """Videos without analysis_config.json are skipped."""
    exp = Experiment.create(
        root=tmp_path / "no_roi_exp",
        name="no-roi",
        conditions=["ctrl"],
    )
    src = tmp_path / "src"
    src.mkdir()
    vid_id = exp.add_video(source_dir=src, condition="ctrl", replicate=1)
    vid_dir = exp.get_video_dir(vid_id)
    vid_dir.mkdir(parents=True, exist_ok=True)
    # No analysis_config.json written

    videos = exp.list_videos()
    items = _build_work_items(exp, videos, from_step=None, to_step=None, force=False)
    assert items == []


def test_build_work_items_with_roi(exp_with_roi):
    exp, vid_id = exp_with_roi
    videos = exp.list_videos()
    items = _build_work_items(exp, videos, from_step=None, to_step=None, force=False)
    assert len(items) == 1
    vid, vid_dir, steps = items[0]
    assert vid == vid_id
    # Interactive steps excluded
    for s in INTERACTIVE_STEPS:
        assert s not in steps


def test_build_work_items_step_range(exp_with_roi):
    exp, _ = exp_with_roi
    videos = exp.list_videos()
    items = _build_work_items(exp, videos, from_step=2, to_step=3, force=False)
    assert len(items) == 1
    _, _, steps = items[0]
    all_steps = list(STEP_NAMES)
    # Only steps in range [2,3] (0-indexed: indices 1 and 2)
    for s in steps:
        idx = all_steps.index(s)
        assert 1 <= idx < 3


def test_build_work_items_already_complete(exp_with_roi):
    """Steps already marked complete are skipped (unless force=True)."""
    exp, vid_id = exp_with_roi
    vid_dir = exp.get_video_dir(vid_id)
    state = PipelineState(vid_dir, video_id=vid_id)
    # Mark first non-interactive step complete
    first_step = [s for s in STEP_NAMES if s not in INTERACTIVE_STEPS][0]
    state.mark_complete(first_step)

    videos = exp.list_videos()
    items = _build_work_items(exp, videos, from_step=None, to_step=None, force=False)
    if items:
        _, _, steps = items[0]
        assert first_step not in steps


def test_build_work_items_force_reruns(exp_with_roi):
    """force=True re-queues already complete steps."""
    exp, vid_id = exp_with_roi
    vid_dir = exp.get_video_dir(vid_id)
    state = PipelineState(vid_dir, video_id=vid_id)
    first_step = [s for s in STEP_NAMES if s not in INTERACTIVE_STEPS][0]
    state.mark_complete(first_step)

    videos = exp.list_videos()
    items = _build_work_items(exp, videos, from_step=None, to_step=None, force=True)
    assert len(items) == 1
    _, _, steps = items[0]
    assert first_step in steps


def test_sleap_step_name_in_step_names():
    assert SLEAP_STEP_NAME in STEP_NAMES


def test_interactive_steps_excluded_from_work(exp_with_roi):
    exp, _ = exp_with_roi
    videos = exp.list_videos()
    items = _build_work_items(exp, videos, from_step=None, to_step=None, force=True)
    if items:
        _, _, steps = items[0]
        for s in INTERACTIVE_STEPS:
            assert s not in steps
