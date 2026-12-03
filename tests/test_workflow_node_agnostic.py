"""The standalone workflow scripts must work for any linear body chain.

They were written against a head/thorax/cercal model and looked the anchor up by
name, silently falling back to node 0. On the 5-node c1..c5 model that meant
linking, trails and velocity all followed c1, the least reliable part.
"""
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

WF = Path(__file__).resolve().parent.parent / "workflow_scripts"
C_NODES = ["c1", "c2", "c3", "c4", "c5"]
OLD_NODES = ["head", "thorax", "cercal"]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def post():
    pytest.importorskip("cv2")
    pytest.importorskip("h5py")
    return _load("wf_post_processing", WF / "03_post_processing.py")


@pytest.fixture(scope="module")
def plaus():
    return _load("pose_plausibility", WF / "diagnostics" / "pose_plausibility.py")


def _model_dir(tmp_path, anchor):
    d = tmp_path / "model"
    d.mkdir()
    (d / "training_config.yaml").write_text(
        "model_config:\n"
        "  head_configs:\n"
        "    centered_instance:\n"
        "      confmaps:\n"
        f"        anchor_part: {anchor}\n")
    return d


# ── anchor resolution ────────────────────────────────────────────────────────

def test_config_anchor_wins(post):
    assert post.resolve_anchor(C_NODES, {"anchor_node": "c2"}) == 1


def test_model_anchor_part_is_used(post, tmp_path):
    cfg = {"instance_model": str(_model_dir(tmp_path, "c3"))}
    assert post.resolve_anchor(C_NODES, cfg) == 2


def test_unknown_config_anchor_falls_through_to_model(post, tmp_path):
    cfg = {"anchor_node": "thorax",
           "instance_model": str(_model_dir(tmp_path, "c3"))}
    assert post.resolve_anchor(C_NODES, cfg) == 2


def test_legacy_thorax_still_resolves(post):
    assert post.resolve_anchor(OLD_NODES, {}) == 1


def test_no_anchor_uses_middle_not_first_node(post):
    assert post.resolve_anchor(C_NODES, {}) == 2


def test_unreadable_model_dir_is_ignored(post, tmp_path):
    assert post.resolve_anchor(C_NODES, {"centroid_model": str(tmp_path / "nope")}) == 2


# ── fps and metrics ──────────────────────────────────────────────────────────

def test_fps_prefers_measured_rate(post, tmp_path):
    (tmp_path / "analysis_config.json").write_text('{"fps": 20.0}')
    assert post._resolve_fps(tmp_path, {"fps": 15.0}) == 20.0


def test_fps_falls_back_to_config(post, tmp_path):
    assert post._resolve_fps(tmp_path, {"fps": 15.0}) == 15.0


def test_velocity_follows_the_anchor(post):
    tracks = np.zeros((3, 1, 5, 2), dtype=np.float32)
    tracks[:, 0, 2, 0] = [0.0, 10.0, 20.0]      # only c3 moves
    df = post.compute_basic_metrics(tracks, C_NODES, fps=20.0, anchor_idx=2)
    assert df["track0_velocity_px_s"].iloc[1] == pytest.approx(200.0)


def test_expand_and_report_runs_with_config(post, tmp_path):
    """It referenced a `cfg` it was never given, so rendering raised NameError."""
    tracks = np.full((10, 2, 5, 2), 50.0, dtype=np.float32)
    args = SimpleNamespace(video_source=tmp_path / "missing.mp4")
    post._expand_and_report(args, {}, tmp_path, tracks, [tracks.shape[0]], C_NODES,
                            ["track_0", "track_1"], 5, 20.0, 1.0, False, 2)
    assert (tmp_path / "metrics_perframe.csv").exists()


# ── pose plausibility on any chain ───────────────────────────────────────────

def _write_csv(path, poses, nodes, likelihood=None):
    """poses: (frames, bodies, nodes, 2), written the way DIPLOMAT writes it."""
    frames, bodies = poses.shape[:2]
    data = {}
    for b in range(bodies):
        for n, node in enumerate(nodes):
            lik = np.ones(frames) if likelihood is None else likelihood[:, b, n]
            data[(f"Body{b + 1}", node, "x")] = poses[:, b, n, 0]
            data[(f"Body{b + 1}", node, "y")] = poses[:, b, n, 1]
            data[(f"Body{b + 1}", node, "likelihood")] = lik
    pd.DataFrame(data).to_csv(path, index=False)
    return path


def _straight(frames=60, nodes=5, bodies=2, seg=15.0, seed=0):
    rng = np.random.default_rng(seed)
    poses = np.zeros((frames, bodies, nodes, 2))
    for b in range(bodies):
        for f in range(frames):
            head = np.array([100.0 + 2 * f, 100.0 + 80 * b])
            for n in range(nodes):
                poses[f, b, n] = head - [n * seg, 0.0]
    return poses + rng.normal(0, 0.3, poses.shape)


def test_straight_five_node_body_is_plausible(plaus, tmp_path):
    r = plaus.pose_plausibility(_write_csv(tmp_path / "a.csv", _straight(), C_NODES))
    assert r["parts"] == "c1-c2-c3-c4-c5"
    assert r["seg_cv_mean"] < 0.05
    assert r["frac_length_outlier"] == 0
    assert r["frac_folded"] == 0
    assert r["median_bend_deg"] > 170
    assert r["median_straightness"] > 0.98
    assert r["frac_axis_flip"] == 0


def test_fold_at_an_interior_joint_is_caught(plaus, tmp_path):
    poses = _straight()
    # c4 and c5 doubled back alongside c2/c1: a hairpin at c3.
    poses[:, :, 3] = poses[:, :, 1] + [0.0, 3.0]
    poses[:, :, 4] = poses[:, :, 0] + [0.0, 3.0]
    r = plaus.pose_plausibility(_write_csv(tmp_path / "b.csv", poses, C_NODES))
    assert r["frac_folded"] == 1.0
    assert r["median_straightness"] < 0.2


def test_head_tail_swaps_count_as_flips(plaus, tmp_path):
    poses = _straight()
    poses[1::2] = poses[1::2, :, ::-1]
    r = plaus.pose_plausibility(_write_csv(tmp_path / "c.csv", poses, C_NODES))
    assert r["frac_axis_flip"] > 0.9


def test_occluded_parts_are_excluded_not_frozen(plaus, tmp_path):
    poses = _straight()
    lik = np.ones(poses.shape[:3])
    lik[:, :, 0] = 0.0                       # c1 never detected
    r = plaus.pose_plausibility(_write_csv(tmp_path / "d.csv", poses, C_NODES, lik))
    assert r["complete_frames"] == 0
    assert r["seg_cv_mean"] < 0.05           # c2..c5 segments still measured
    assert np.isnan(r["frac_axis_flip"])     # needs c1 and c5 together


def test_rare_gross_errors_do_not_swamp_segment_spread(plaus, tmp_path):
    """A part landing on another animal is an outlier, not jitter."""
    poses = _straight()
    poses[::20, 0, 4] += [600.0, 0.0]        # body 1's c5 jumps away in 3 of 60 frames
    r = plaus.pose_plausibility(_write_csv(tmp_path / "g.csv", poses, C_NODES))
    assert r["seg_cv_mean"] < 0.05
    assert r["frac_length_outlier"] > 0


def test_three_node_model_still_scores(plaus, tmp_path):
    poses = _straight(nodes=3, seg=18.0)
    r = plaus.pose_plausibility(_write_csv(tmp_path / "e.csv", poses, OLD_NODES))
    assert r["parts"] == "head-thorax-cercal"
    assert r["frac_folded"] == 0 and r["median_bend_deg"] > 170


def test_explicit_chain_must_exist(plaus, tmp_path):
    path = _write_csv(tmp_path / "f.csv", _straight(), C_NODES)
    with pytest.raises(ValueError):
        plaus.pose_plausibility(path, ["head", "thorax", "cercal"])
