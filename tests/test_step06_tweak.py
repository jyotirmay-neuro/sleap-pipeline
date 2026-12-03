"""Step 6 tweak mode: edit the linked tracks, apply them, never re-link them."""
import copy
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from sleap_pipeline.io_utils import load_slp_to_array, numpy_to_labels, save_slp

NODES = ["c1", "c2", "c3"]


def _cfg():
    from sleap_pipeline.config import DEFAULTS
    cfg = copy.deepcopy(DEFAULTS)
    cfg["tracking"]["max_real_animals"] = 2
    cfg["tracking"]["part_distances"] = [["c1", "c2", 10.0], ["c2", "c3", 10.0]]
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
    n = 40
    tracks = np.full((n, 2, 3, 2), np.nan, np.float32)
    tracks[:, 0] = _body(n, 100, 100, 1)
    tracks[:, 1] = _body(n, 100, 300, -1)
    pred = tmp_path / "sleap_predictions"
    pred.mkdir()
    save_slp(numpy_to_labels(tracks, NODES), pred / "chunk_000.predictions.slp")
    # Two motion-shortened videos of 25 and 15 frames.
    (tmp_path / "videos").mkdir()
    for i in range(2):
        (tmp_path / "videos" / f"motion_shortened_{i:03d}.avi").write_bytes(b"v")
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "frame_remap.json").write_text(json.dumps({
        "total_original_frames": 50, "is_identity": False, "chunk_csv_paths": [],
        "chunk_offsets": [0, 25], "chunk_lengths": [25, 15],
        "flat_short_to_orig": list(range(25)) + list(range(35, 50))}))
    from sleap_pipeline.steps import step05_stitch_merge
    step05_stitch_merge.run(tmp_path, _cfg())
    return tmp_path


def _fake_diplomat(edit):
    def tweak(videos, csvs):
        assert len(videos) == len(csvs)
        for c in csvs:
            df = pd.read_csv(c, header=[0, 1, 2])
            edit(c, df)
    return SimpleNamespace(tweak=tweak)


def _swap_bodies_in_second_file(path, df):
    if not str(path).endswith("tracks_001.csv"):
        return
    b1 = df.loc[:, "Body1"].copy()
    df.loc[:, "Body1"] = df.loc[:, "Body2"].to_numpy()
    df.loc[:, "Body2"] = b1.to_numpy()
    df.to_csv(path, index=False)


def _run06(session, monkeypatch, edit):
    from sleap_pipeline.steps import step06_correction
    monkeypatch.setattr(step06_correction, "_require_ui", lambda: None)
    import sleap_pipeline.diplomat_backend as backend
    monkeypatch.setattr(backend, "_require_diplomat", lambda: _fake_diplomat(edit))
    return step06_correction.run(session, _cfg())


def _stitched(session, name="stitched_shortened_tracks.slp"):
    arr, _, labels = load_slp_to_array(session / "data" / name, max_animals=2)
    return arr, [t.name for t in labels.tracks]


def test_export_lines_up_with_the_videos(session, monkeypatch):
    changed, _ = _run06(session, monkeypatch, lambda p, df: None)
    assert not changed
    cdir = session / "correction"
    files = sorted(cdir.glob("tracks_*.csv"))
    assert [len(pd.read_csv(f, header=[0, 1, 2])) for f in files] == [25, 15]
    assert "diplomat tweak" in (cdir / "README.txt").read_text()
    assert not (session / "data" / "stitched_shortened_tracks.uncorrected.slp").exists()


def test_a_swap_is_kept_without_relinking(session, monkeypatch):
    before, _ = _stitched(session)
    changed, updated = _run06(session, monkeypatch, _swap_bodies_in_second_file)
    assert changed and updated
    after, names = _stitched(session)
    assert names == ["A1", "A2"]
    np.testing.assert_allclose(after[:25], before[:25], atol=1e-3)
    np.testing.assert_allclose(after[25:, 0], before[25:, 1], atol=1e-3)
    assert (session / "data" / "stitched_shortened_tracks.uncorrected.slp").exists()
    applied = pd.read_csv(session / "correction" / "applied.csv")
    assert applied["moved"].sum() == 2 * 3 * 15

    # Reopening with no further edit changes nothing.
    changed, _ = _run06(session, monkeypatch, lambda p, df: None)
    assert not changed

    # Step 7 expands the corrected tracks as they are.
    from sleap_pipeline.steps import step07_expand_metrics
    step07_expand_metrics.run(session, _cfg())
    full, _, _ = load_slp_to_array(session / "data" / "full_length_tracks.slp", max_animals=2)
    np.testing.assert_allclose(full[35, 0], after[25, 0], atol=1e-3)


def test_relinking_keeps_the_edits_aside(session, monkeypatch):
    _run06(session, monkeypatch, _swap_bodies_in_second_file)
    from sleap_pipeline.steps import step05_stitch_merge
    step05_stitch_merge.run(session, _cfg())
    kept = list(session.glob("correction.*"))
    assert len(kept) == 1
    assert (kept[0] / "applied.csv").exists()
    assert (kept[0] / "stitched_shortened_tracks.uncorrected.slp").exists()
    assert not (session / "correction").exists()


def test_interact_mode_still_selectable(session):
    from sleap_pipeline.steps import step06_correction
    cfg = _cfg()
    cfg["diplomat"]["correction_mode"] = "nonsense"
    with pytest.raises(ValueError):
        step06_correction.run(session, cfg)
