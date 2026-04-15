"""Smoke tests for Aggregator."""
import csv
from pathlib import Path

import pandas as pd
import pytest

from sleap_pipeline.experiment import Experiment
from sleap_pipeline.aggregator import Aggregator


@pytest.fixture
def exp_with_data(tmp_path):
    exp = Experiment.create(
        root=tmp_path / "agg_exp",
        name="agg-test",
        conditions=["ctrl"],
        expected_fps=25.0,
    )
    src = tmp_path / "src"
    src.mkdir()
    vid_id = exp.add_video(source_dir=src, condition="ctrl", replicate=1)

    # Write synthetic per-video CSVs (data dir created by add_video)
    vid_dir = exp.get_video_dir(vid_id)
    data_dir = vid_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    perframe = pd.DataFrame({
        "frame": range(10),
        "animal_id": [0] * 10,
        "velocity": [1.0] * 10,
    })
    perframe.to_csv(data_dir / "metrics_perframe.csv", index=False)

    summary = pd.DataFrame({"total_distance_px": [100.0]})
    summary.to_csv(data_dir / "session_summary.csv", index=False)

    return exp, vid_id


def test_build_creates_outputs(exp_with_data):
    exp, _ = exp_with_data
    agg = Aggregator(exp)
    agg.build()
    assert (exp.aggregate_dir / "metrics_long.csv").exists()
    assert (exp.aggregate_dir / "session_summary_all.csv").exists()


def test_long_csv_has_meta_columns(exp_with_data):
    exp, _ = exp_with_data
    Aggregator(exp).build()
    df = pd.read_csv(exp.aggregate_dir / "metrics_long.csv")
    for col in ["video_id", "condition", "replicate"]:
        assert col in df.columns


def test_time_sec_added(exp_with_data):
    exp, _ = exp_with_data
    Aggregator(exp).build()
    df = pd.read_csv(exp.aggregate_dir / "metrics_long.csv")
    assert "time_sec" in df.columns


def test_observation_window_trim(tmp_path):
    """Accustomisation trimming should exclude early frames."""
    exp = Experiment.create(
        root=tmp_path / "trim_exp",
        name="trim-test",
        conditions=["x"],
        expected_fps=10.0,
    )
    src = tmp_path / "src"
    src.mkdir()
    vid_id = exp.add_video(source_dir=src, condition="x", replicate=1)
    exp.update_video(vid_id, accustomisation_sec=1.0)  # skip first 10 frames at 10 fps

    vid_dir = exp.get_video_dir(vid_id)
    data_dir = vid_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    frames = list(range(20))
    df = pd.DataFrame({"frame": frames, "velocity": [float(f) for f in frames]})
    df.to_csv(data_dir / "metrics_perframe.csv", index=False)

    Aggregator(exp).build()
    long = pd.read_csv(exp.aggregate_dir / "metrics_long.csv")
    # frames 0-9 should be trimmed (accust_frame = 10)
    assert long["frame"].min() >= 10


def test_stale_cleared_after_build(exp_with_data):
    exp, _ = exp_with_data
    assert exp.aggregate_is_stale()
    Aggregator(exp).build()
    assert not exp.aggregate_is_stale()
