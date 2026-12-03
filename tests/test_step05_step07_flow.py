"""Step 5 links on the shortened timeline; Step 7 expands with position_source."""
import json

import numpy as np
import pytest

from sleap_pipeline.expansion import HELD, INTERPOLATED, TRACKED, load_position_source
from sleap_pipeline.io_utils import load_slp_to_array, numpy_to_labels, save_slp

NODES = ["c1", "c2", "c3"]


def _cfg():
    from sleap_pipeline.config import DEFAULTS
    import copy
    cfg = copy.deepcopy(DEFAULTS)
    cfg["tracking"]["max_real_animals"] = 2
    cfg["tracking"]["part_distances"] = [["c1", "c2", 10.0], ["c2", "c3", 10.0]]
    cfg["interpolation"]["max_interp_frames"] = 4
    return cfg


def _body(n, x0, y0, vx):
    t = np.arange(n, dtype=np.float32)
    out = np.zeros((n, 3, 2), np.float32)
    for k in range(3):
        out[:, k, 0] = x0 + vx * t + (1 - k) * 10
        out[:, k, 1] = y0
    return out


@pytest.fixture
def session(tmp_path):
    n_short = 30
    tracks = np.full((n_short, 2, 3, 2), np.nan, np.float32)
    tracks[:, 0] = _body(n_short, 100, 100, 1)
    tracks[:, 1] = _body(n_short, 100, 300, -1)
    tracks[12:14, 0] = np.nan                                 # short gap: interpolated
    pred = tmp_path / "sleap_predictions"
    pred.mkdir()
    save_slp(numpy_to_labels(tracks, NODES), pred / "chunk_000.predictions.slp")
    # Frames 0-14 and 25-39 kept, 15-24 removed by motion detection.
    kept = list(range(15)) + list(range(25, 40))
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "frame_remap.json").write_text(json.dumps({
        "total_original_frames": 40, "is_identity": False,
        "chunk_csv_paths": [], "chunk_offsets": [0], "chunk_lengths": [n_short],
        "flat_short_to_orig": kept}))
    return tmp_path


def test_stitch_then_expand(session):
    from sleap_pipeline.steps import step05_stitch_merge, step07_expand_metrics
    cfg = _cfg()
    step05_stitch_merge.run(session, cfg)

    linked, _, labels = load_slp_to_array(session / "data" / "stitched_shortened_tracks.slp")
    assert [t.name for t in labels.tracks] == ["A1", "A2"]
    assert np.isnan(linked[12:14]).any()                      # gaps left for Step 7
    quality = (session / "data" / "track_quality.csv").read_text()
    assert "A1" in quality

    step07_expand_metrics.run(session, cfg)
    full, _, labels = load_slp_to_array(session / "data" / "full_length_tracks.slp", max_animals=2)
    assert [t.name for t in labels.tracks] == ["A1", "A2"]
    source = load_position_source(session)
    assert full.shape[0] == 40 and source.shape == (40, 2)
    assert not np.isnan(full).any()
    slot = 0 if np.nanmean(full[:5, 0, 1, 1]) < 200 else 1     # the animal with the gap
    assert (source[12:14, slot] == INTERPOLATED).all()
    assert (source[15:25, :] == HELD).all()                   # removed frames
    assert (source[:12, :] == TRACKED).all()
