"""Correction tracks retain their timeline when linked to a longer video."""
import json
import cv2
import numpy as np
import pytest
from sleap_pipeline.io_utils import numpy_to_labels, save_slp, load_slp_to_array


def test_shortened_frame_count_survives_longer_linked_video(tmp_path):
    video = tmp_path / "long.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10, (32, 32))
    assert writer.isOpened()
    for _ in range(20):
        writer.write(np.zeros((32, 32, 3), dtype=np.uint8))
    writer.release()
    tracks = np.ones((10, 1, 1, 2), dtype=np.float32)
    tracks[-2:] = np.nan
    labels = numpy_to_labels(tracks, ["body"], video_path=video)
    path = tmp_path / "tracks.slp"
    save_slp(labels, path)
    loaded, _, _ = load_slp_to_array(path, max_animals=1)
    assert loaded.shape == tracks.shape
    np.testing.assert_allclose(loaded, tracks, equal_nan=True)

    # Older files use the frame remap as the source of timeline length.
    labels.provenance.pop("sleap_pipeline_frame_count")
    (tmp_path / "data").mkdir()
    save_slp(labels, tmp_path / "data/stitched_shortened_tracks.slp")
    (tmp_path / "data/frame_remap.json").write_text(json.dumps({
        "total_original_frames": 20, "is_identity": False,
        "chunk_csv_paths": [], "chunk_offsets": [0], "chunk_lengths": [10],
        "flat_short_to_orig": list(range(0, 20, 2))}))
    from sleap_pipeline.steps.step07_expand_metrics import _load_stitched
    loaded, _, _, _ = _load_stitched(tmp_path, {"tracking": {"max_real_animals": 1}})
    assert loaded.shape == tracks.shape
    np.testing.assert_allclose(loaded, tracks, equal_nan=True)
