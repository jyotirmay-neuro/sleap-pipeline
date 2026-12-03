"""DIPLOMAT defaults, settings validation, chunking and the .dipui store."""
import copy
import json
import os

import numpy as np
import pandas as pd
import pytest

from sleap_pipeline.config import DEFAULTS


def _diplomat_importable():
    try:
        import diplomat.processing  # noqa: F401
        return True
    except Exception:
        return False


@pytest.mark.skipif(not _diplomat_importable(), reason="DIPLOMAT not importable")
def test_default_predictor_settings_are_valid():
    from sleap_pipeline.config_validator import validate_diplomat_settings
    assert validate_diplomat_settings(DEFAULTS["diplomat"]) == []


@pytest.mark.skipif(not _diplomat_importable(), reason="DIPLOMAT not importable")
def test_unknown_setting_is_reported():
    from sleap_pipeline.config_validator import validate_diplomat_settings
    dc = copy.deepcopy(DEFAULTS["diplomat"])
    dc["predictor_settings"]["no_such_setting"] = 1
    dc["predictor_settings"]["segmented_passes"][0][1]["bogus"] = 2
    errs = validate_diplomat_settings(dc)
    assert any("no_such_setting" in e for e in errs)


def test_shipped_yaml_matches_defaults_for_tracking():
    import yaml
    from pathlib import Path
    shipped = yaml.safe_load((Path(__file__).parents[1] / "configs" /
                              "pipeline_config.yaml").read_text(encoding="utf-8"))
    ps, dps = shipped["diplomat"]["predictor_settings"], DEFAULTS["diplomat"]["predictor_settings"]
    assert ps["partial_fix_frames"] is True and dps["partial_fix_frames"] is True
    assert ps["segmented_passes"][0][1]["obscured_probability"] == \
        dps["segmented_passes"][0][1]["obscured_probability"]
    assert shipped["motion_detection"]["max_frames_per_chunk"] is None


def test_chunk_frames_auto():
    from sleap_pipeline.argos.motion_detect import _chunk_frames
    assert _chunk_frames({"tracking_backend": "diplomat", "motion_detection": {}}) == 0
    assert _chunk_frames({"tracking_backend": "sleap", "motion_detection": {}}) == 50000
    assert _chunk_frames({"motion_detection": {"max_frames_per_chunk": 1000}}) == 1000


def test_nan_likelihood_is_not_a_detection(tmp_path):
    from sleap_pipeline.io_utils import load_diplomat_csv
    cols = pd.MultiIndex.from_tuples(
        [("Body1", "c1", "x"), ("Body1", "c1", "y"), ("Body1", "c1", "likelihood")])
    df = pd.DataFrame([[1.0, 2.0, 0.9], [3.0, 4.0, np.nan], [5.0, 6.0, 0.05]], columns=cols)
    path = tmp_path / "t.csv"
    df.to_csv(path)
    tracks, _, _ = load_diplomat_csv(path)
    assert not np.isnan(tracks[0, 0, 0]).any()
    assert np.isnan(tracks[1:, 0, 0]).all()


# ── dipui store ──

def test_claims_block_a_second_run_and_clear_a_dead_one(tmp_path):
    from sleap_pipeline import dipui_store as ds
    state = tmp_path / "s__chunk.dipui"
    lock = ds.claim_state_file(state, 100)
    assert lock is not None
    assert ds.claim_state_file(state, 100) is None              # we still hold it
    lock.write_text(json.dumps({"pid": 2 ** 22 + 12345, "state": "tracking"}))
    assert ds.claim_state_file(state, 100) is not None          # dead run cleared


def test_reserved_space_counts_live_claims_only(tmp_path):
    from sleap_pipeline import dipui_store as ds
    live = tmp_path / "a.dipui"
    ds.write_claim(ds.lock_path(live), {"pid": os.getpid(), "bytes": 1000,
                                        "state": "tracking"}, exclusive=True)
    dead = tmp_path / "b.dipui"
    ds.write_claim(ds.lock_path(dead), {"pid": 2 ** 22 + 12345, "bytes": 5000,
                                        "state": "tracking"}, exclusive=True)
    assert ds.reserved_bytes(tmp_path) == 1000


def test_sweep_keeps_held_and_awaiting_files(tmp_path):
    from sleap_pipeline import dipui_store as ds
    orphan, awaiting = tmp_path / "x.dipui", tmp_path / "y.dipui"
    orphan.write_bytes(b"0" * 10)
    awaiting.write_bytes(b"0" * 10)
    ds.write_claim(ds.lock_path(awaiting), {"state": ds.AWAITING}, exclusive=True)
    ds.sweep(tmp_path)
    assert not orphan.exists() and awaiting.exists()


def test_collect_moves_and_retry(tmp_path):
    from sleap_pipeline import dipui_store as ds
    video = tmp_path / "vid" / "motion_shortened_000.avi"
    video.parent.mkdir()
    video.write_bytes(b"v")
    fast = tmp_path / "fast"
    fast.mkdir()
    state = ds.state_file_path(video, "sess", fast)
    assert state.name == "sess__motion_shortened_000.dipui"
    state.write_bytes(b"s" * 50)
    target = tmp_path / "diplomat" / "chunk_000.dipui"
    target.parent.mkdir()
    lock = ds.claim_state_file(state, 0)
    state.write_bytes(b"s" * 50)                                  # tracker writes it
    ds.release(lock, state, collected=False, target=target)       # move failed
    assert ds.read_claim(lock)["state"] == ds.AWAITING
    ds.retry_collection(video, target, state)
    assert target.read_bytes() == b"s" * 50 and not lock.exists()


def test_prepare_dir_falls_back_when_unusable(tmp_path):
    from sleap_pipeline import dipui_store as ds
    blocker = tmp_path / "file"
    blocker.write_text("x")
    assert ds.prepare_dir(blocker / "sub", tmp_path) is None
    assert ds.prepare_dir(None, tmp_path) is None
    assert ds.prepare_dir(tmp_path / "ok", tmp_path) == tmp_path / "ok"
