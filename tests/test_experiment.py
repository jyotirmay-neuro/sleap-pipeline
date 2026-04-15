"""Smoke tests for Experiment CRUD and helpers."""
import json
from pathlib import Path

import pytest

from sleap_pipeline.experiment import Experiment


@pytest.fixture
def tmp_exp(tmp_path):
    return Experiment.create(
        root=tmp_path / "my_exp",
        name="test-exp",
        conditions=["control", "drug"],
        expected_fps=25.0,
    )


def test_create(tmp_exp):
    assert tmp_exp.root.exists()
    assert (tmp_exp.root / "experiment.yaml").exists()
    assert tmp_exp.name == "test-exp"


def test_add_video(tmp_exp, tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    vid_id = tmp_exp.add_video(
        source_dir=src,
        condition="control",
        replicate=1,
        label="vid-A",
    )
    assert vid_id.startswith("vid")
    assert tmp_exp.get_video(vid_id) is not None


def test_list_videos(tmp_exp, tmp_path):
    src = tmp_path / "src2"
    src.mkdir()
    tmp_exp.add_video(source_dir=src, condition="drug", replicate=1)
    videos = tmp_exp.list_videos()
    assert len(videos) == 1
    assert videos[0]["condition"] == "drug"


def test_get_video_dir(tmp_exp, tmp_path):
    src = tmp_path / "src3"
    src.mkdir()
    vid_id = tmp_exp.add_video(source_dir=src, condition="control", replicate=2)
    vid_dir = tmp_exp.get_video_dir(vid_id)
    assert vid_dir is not None
    assert vid_id in str(vid_dir)


def test_canonical_zone(tmp_exp):
    tmp_exp.add_canonical_zone("center")
    tmp_exp.add_canonical_zone("center")  # duplicate — should not double-add
    exp2 = Experiment.load(tmp_exp.root)
    assert exp2.canonical_zones == ["center"]


def test_canonical_object(tmp_exp):
    tmp_exp.add_canonical_object("nest_box")
    exp2 = Experiment.load(tmp_exp.root)
    assert "nest_box" in exp2.canonical_objects


def test_aggregate_stale_initially(tmp_exp, tmp_path):
    src = tmp_path / "src4"
    src.mkdir()
    tmp_exp.add_video(source_dir=src, condition="control", replicate=3)
    assert tmp_exp.aggregate_is_stale()


def test_mark_aggregate_built(tmp_exp, tmp_path):
    src = tmp_path / "src5"
    src.mkdir()
    vid_id = tmp_exp.add_video(source_dir=src, condition="drug", replicate=2)
    tmp_exp.mark_aggregate_built([vid_id])
    assert not tmp_exp.aggregate_is_stale()


def test_resolve_selection_all(tmp_exp, tmp_path):
    for i in range(3):
        s = tmp_path / f"s{i}"
        s.mkdir()
        tmp_exp.add_video(source_dir=s, condition="control", replicate=i + 1)
    selected = tmp_exp.resolve_selection("all")
    assert len(selected) == 3


def test_resolve_selection_condition(tmp_exp, tmp_path):
    for i, cond in enumerate(["control", "control", "drug"]):
        s = tmp_path / f"s_cond_{i}"
        s.mkdir()
        tmp_exp.add_video(source_dir=s, condition=cond, replicate=i + 1)
    selected = tmp_exp.resolve_selection("cond=control")
    assert all(v["condition"] == "control" for v in selected)
    assert len(selected) == 2


def test_unknown_condition_permissive(tmp_exp, tmp_path):
    """Permissive: unknown condition allowed with a warning."""
    src = tmp_path / "src_unk"
    src.mkdir()
    vid_id = tmp_exp.add_video(
        source_dir=src, condition="unknown_cond", replicate=1)
    v = tmp_exp.get_video(vid_id)
    assert v["condition"] == "unknown_cond"


def test_load_roundtrip(tmp_exp, tmp_path):
    src = tmp_path / "src_rt"
    src.mkdir()
    tmp_exp.add_video(source_dir=src, condition="control", replicate=5)
    reloaded = Experiment.load(tmp_exp.root)
    assert reloaded.name == "test-exp"
    assert len(reloaded.list_videos()) == 1
