"""ffprobe frame-rate choice: a concat timebase artefact must not win."""
from sleap_pipeline.utils import pick_frame_rate


def test_disagreeing_rates_use_the_average():
    # A stream-copy concat of 20 fps chunks once read r_frame_rate 59.94.
    assert pick_frame_rate({"r_frame_rate": 59.94, "avg_frame_rate": 19.97}) == 19.97


def test_agreeing_rates_use_the_nominal():
    assert pick_frame_rate({"r_frame_rate": 20.0, "avg_frame_rate": 19.98}) == 20.0


def test_single_rate_and_none():
    assert pick_frame_rate({"avg_frame_rate": 25.0}) == 25.0
    assert pick_frame_rate({}) is None
