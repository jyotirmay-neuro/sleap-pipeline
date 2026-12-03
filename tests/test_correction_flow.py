"""Hand correction in the workflow scripts: link -> diplomat tweak -> expand.

The hand pass edits the *linked* tracks, the ones every figure uses. 03
`--stage link` exports them for DIPLOMAT's light editor; `--stage expand` takes
the edited file back as the identities, without re-linking (linking is not
idempotent, so re-linking could renumber the animals a person just fixed), and
keeps the uncorrected outputs beside the corrected ones.

These tests drive 03's own main() on a small synthetic session, so the whole
round trip is covered, not just the helpers.
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

WF = Path(__file__).resolve().parent.parent / "workflow_scripts"
NODES = ["c1", "c2", "c3"]
N_SHORT = 40                       # frames on the motion-shortened timeline


@pytest.fixture(scope="module")
def post():
    pytest.importorskip("cv2")
    pytest.importorskip("h5py")
    spec = importlib.util.spec_from_file_location("wf_post_correction",
                                                  WF / "03_post_processing.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _poses(n_frames=N_SHORT):
    """Two animals, three parts 10 px apart, walking in parallel lanes."""
    poses = np.zeros((n_frames, 2, 3, 2), dtype=np.float32)
    for f in range(n_frames):
        for a, y in enumerate((50.0, 150.0)):
            for n in range(3):
                poses[f, a, n] = [100.0 + f + 10.0 * n, y]
    return poses


def _write_tracking_csv(path, poses):
    """Written the way DIPLOMAT writes it: Body<k>, no index column."""
    data = {}
    for b in range(poses.shape[1]):
        for n, node in enumerate(NODES):
            data[(f"Body{b + 1}", node, "x")] = poses[:, b, n, 0]
            data[(f"Body{b + 1}", node, "y")] = poses[:, b, n, 1]
            data[(f"Body{b + 1}", node, "likelihood")] = np.ones(poses.shape[0])
    pd.DataFrame(data).to_csv(path, index=False)


def _write_remap(path, n_short, offset=0):
    """Shortened frame i sits at original frame offset + 2i."""
    pd.DataFrame({"outframe": np.arange(n_short),
                  "inframe": offset + 2 * np.arange(n_short)}).to_csv(path, index=False)


@pytest.fixture
def session(tmp_path):
    sd = tmp_path / "session_analysed"
    (sd / "diplomat_predictions").mkdir(parents=True)
    (sd / "motion_chunks").mkdir()
    _write_tracking_csv(sd / "diplomat_predictions" / "motion_shortened_000.csv", _poses())
    _write_remap(sd / "motion_chunks" / "frame_remap_000.csv", N_SHORT)
    cfg = tmp_path / "workflow_config.yaml"
    cfg.write_text("max_animals: 2\nanchor_node: c2\nfps: 20.0\nskip_labelled_video: true\n")
    return sd, cfg


def _run(post, monkeypatch, sd, cfg, *extra):
    monkeypatch.setattr(sys, "argv", ["03_post_processing.py", str(sd),
                                      "--config", str(cfg), *extra])
    post.main()


def _swap_from(csv_path, frame):
    """What a person does in tweak: swap Body1 and Body2 from `frame` on."""
    df = pd.read_csv(csv_path, header=[0, 1, 2])
    b1 = [c for c in df.columns if c[0] == "Body1"]
    b2 = [c for c in df.columns if c[0] == "Body2"]
    one = df.loc[frame:, b1].to_numpy().copy()
    df.loc[frame:, b1] = df.loc[frame:, b2].to_numpy()
    df.loc[frame:, b2] = one
    df.to_csv(csv_path, index=False)


# ── the export ───────────────────────────────────────────────────────────────

def test_export_reads_back_identical_to_the_linked_tracks(post, tmp_path):
    tracks = _poses()
    tracks[5:9, 1, 0] = np.nan                     # a part the tracker lost
    tracks[:3, 0, 2] = np.nan                      # lost from the very start
    path = tmp_path / "tracks_000.csv"
    post.to_diplomat_frame(tracks, NODES).to_csv(path, index=False)
    back, nodes, names = post.parse_diplomat_csv(path)
    assert nodes == NODES and names == ["Body1", "Body2"]
    assert post._same_tracks(back, tracks).all()


def test_export_never_writes_nan(post):
    """tweak turns a NaN coordinate into a phantom part at (0, 0)."""
    tracks = _poses()
    tracks[5:9, 1, 0] = np.nan
    frame = post.to_diplomat_frame(tracks, NODES)
    assert not frame.isna().any().any()
    # Missing: likelihood 0 at the part's last known position.
    assert frame[("Body2", "c1", "likelihood")].iloc[6] == 0.0
    assert frame[("Body2", "c1", "x")].iloc[6] == tracks[4, 1, 0, 0]


def test_nan_likelihood_is_missing_not_a_position(post, tmp_path):
    poses = _poses(5)
    path = tmp_path / "t.csv"
    _write_tracking_csv(path, poses)
    df = pd.read_csv(path, header=[0, 1, 2])
    df[("Body1", "c1", "x")] = 0.0
    df[("Body1", "c1", "y")] = 0.0
    df[("Body1", "c1", "likelihood")] = np.nan
    df.to_csv(path, index=False)
    arr, _, _ = post.parse_diplomat_csv(path)
    assert np.isnan(arr[:, 0, 0]).all()


# ── the round trip through main() ────────────────────────────────────────────

def test_link_exports_and_an_unedited_round_trip_changes_nothing(post, session, monkeypatch):
    sd, cfg = session
    _run(post, monkeypatch, sd, cfg, "--stage", "all")
    full_before, _, _ = post.load_h5(sd / "full_length_tracks.h5")
    metrics_before = (sd / "metrics_perframe.csv").read_bytes()

    cdir = sd / "correction"
    assert (cdir / "tracks_000.csv").exists()
    assert "diplomat tweak" in (cdir / "README.txt").read_text()

    _run(post, monkeypatch, sd, cfg, "--stage", "expand")
    full_after, _, _ = post.load_h5(sd / "full_length_tracks.h5")
    np.testing.assert_array_equal(full_after, full_before)
    assert (sd / "metrics_perframe.csv").read_bytes() == metrics_before
    assert not (cdir / "applied.csv").exists()
    assert not list(sd.glob("*.uncorrected.*"))


def test_a_swap_is_applied_without_renumbering(post, session, monkeypatch):
    sd, cfg = session
    _run(post, monkeypatch, sd, cfg, "--stage", "link")
    linked, _, names = post.load_h5(sd / "stitched_shortened_tracks.h5")
    assert names == ["A1", "A2"]

    _swap_from(sd / "correction" / "tracks_000.csv", 20)
    _run(post, monkeypatch, sd, cfg, "--stage", "expand")

    short, _, _ = post.load_h5(sd / "stitched_shortened_tracks.h5")
    np.testing.assert_allclose(short[:20], linked[:20])
    np.testing.assert_allclose(short[20:, 0], linked[20:, 1])
    np.testing.assert_allclose(short[20:, 1], linked[20:, 0])

    # The full-length timeline follows: shortened frame 20 is original frame 40.
    full, _, _ = post.load_h5(sd / "full_length_tracks.h5")
    np.testing.assert_allclose(full[40, 0], linked[20, 1])
    np.testing.assert_allclose(full[38, 0], linked[19, 0])

    applied = pd.read_csv(sd / "correction" / "applied.csv")
    assert set(applied["animal"]) == {"A1", "A2"}
    assert (applied["moved"] == N_SHORT - 20).all()
    assert (applied[["added", "removed"]] == 0).all().all()

    # Only what existed before the edit is kept: this session was linked, not
    # yet expanded, so there was no uncorrected full-length file to keep.
    assert not (sd / "full_length_tracks.uncorrected.h5").exists()
    kept_short, _, _ = post.load_h5(sd / "stitched_shortened_tracks.uncorrected.h5")
    np.testing.assert_allclose(kept_short, linked)

    # Expanding again is stable, and keeps the first uncorrected copy.
    _run(post, monkeypatch, sd, cfg, "--stage", "expand")
    again, _, _ = post.load_h5(sd / "stitched_shortened_tracks.h5")
    np.testing.assert_allclose(again, short)
    kept_again, _, _ = post.load_h5(sd / "stitched_shortened_tracks.uncorrected.h5")
    np.testing.assert_allclose(kept_again, linked)


def test_relinking_refuses_to_orphan_edits(post, session, monkeypatch):
    sd, cfg = session
    _run(post, monkeypatch, sd, cfg, "--stage", "link")
    _swap_from(sd / "correction" / "tracks_000.csv", 10)
    edited = (sd / "correction" / "tracks_000.csv").read_bytes()

    with pytest.raises(SystemExit):
        _run(post, monkeypatch, sd, cfg, "--stage", "link")
    assert (sd / "correction" / "tracks_000.csv").read_bytes() == edited

    _run(post, monkeypatch, sd, cfg, "--stage", "link", "--force")
    kept = list(sd.glob("correction.*"))
    assert len(kept) == 1
    assert (kept[0] / "tracks_000.csv").read_bytes() == edited
    assert (sd / "correction" / "tracks_000.csv").read_bytes() != edited


def test_relinking_an_unedited_export_needs_no_force(post, session, monkeypatch):
    sd, cfg = session
    _run(post, monkeypatch, sd, cfg, "--stage", "link")
    _run(post, monkeypatch, sd, cfg, "--stage", "quality")      # the old name
    assert not list(sd.glob("correction.*"))


# ── the tracker's own output ─────────────────────────────────────────────────

def test_raw_copy_is_kept_and_not_parsed_as_a_chunk(post, session, monkeypatch, caplog):
    sd, cfg = session
    pred = sd / "diplomat_predictions"
    _run(post, monkeypatch, sd, cfg, "--stage", "link")
    raw = pred / "motion_shortened_000.raw.csv"
    assert raw.exists()
    assert post.tracking_csvs(pred) == [pred / "motion_shortened_000.csv"]

    # interact writes its corrections over the tracking CSV.
    poses = _poses()
    poses[:, 0, :, 1] += 3.0
    _write_tracking_csv(pred / "motion_shortened_000.csv", poses)
    with caplog.at_level("WARNING"):
        assert post.keep_raw_copy(pred / "motion_shortened_000.csv") is True
    assert "edited after tracking" in caplog.text


# ── more than one motion-shortened video ─────────────────────────────────────

def test_expand_finds_each_chunks_remap(post, tmp_path, monkeypatch):
    """Expansion used to treat a resumed session as one chunk, so every chunk
    after the first was placed at the wrong original frames."""
    sd = tmp_path / "s"
    (sd / "diplomat_predictions").mkdir(parents=True)
    (sd / "motion_chunks").mkdir()
    a, b = _poses(20), _poses(20)
    b[..., 0] += 20.0
    _write_tracking_csv(sd / "diplomat_predictions" / "motion_shortened_000.csv", a)
    _write_tracking_csv(sd / "diplomat_predictions" / "motion_shortened_001.csv", b)
    _write_remap(sd / "motion_chunks" / "frame_remap_000.csv", 20, offset=0)
    _write_remap(sd / "motion_chunks" / "frame_remap_001.csv", 20, offset=100)
    cfg = tmp_path / "c.yaml"
    cfg.write_text("max_animals: 2\nanchor_node: c2\nfps: 20.0\nskip_labelled_video: true\n")

    _run(post, monkeypatch, sd, cfg, "--stage", "link")
    assert post.load_chunk_frames(sd / "stitched_shortened_tracks.h5") == [20, 20]
    assert len(list((sd / "correction").glob("tracks_*.csv"))) == 2

    _run(post, monkeypatch, sd, cfg, "--stage", "expand")
    full, _, _ = post.load_h5(sd / "full_length_tracks.h5")
    short, _, _ = post.load_h5(sd / "stitched_shortened_tracks.h5")
    # Chunk 1's first frame is shortened frame 20, original frame 100.
    np.testing.assert_allclose(full[100], short[20])
