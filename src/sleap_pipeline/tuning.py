"""Search the linking settings for one session (optional: ``pip install optuna``).

Linking (Step 5's :class:`~sleap_pipeline.stitcher.GlobalStitcher`) has four
settings that interact: ``max_stitch_gap``, ``stitch_dist_thresh``,
``heading_weight`` and ``no_link_cost``. Tuning them one at a time misses
that interaction, so this runs a seeded Optuna TPE search over all four
together and scores every trial from the same per-track report Step 5 writes
(:func:`sleap_pipeline.body.track_quality_report`).

The score is the manual work a result would leave, lower is better::

    cost = packed_joins                 # chains joined by guess: one check each
         + w_jump * jumps_over_2_bodies # a jump is usually an identity swap
         + w_dup  * duplicate_seconds   # two tracks on one animal
         + w_lost * lost_seconds        # placed frames the linker dropped

A gap inside a confidently linked track is not counted: Step 7 interpolates
or holds it. ``pieces`` (runs of placed frames) is reported beside the cost
for reference only.

Weights live in ``tuning.weights``. The current settings are always trial 0,
so every other trial is read against them. Nothing is written to the config:
the table (``data/tuning_linking.csv``) and the best settings are reported
for you to adopt or not.

Chunks are read and merged once; body positions are placed once on the
merged array and carried through each trial's linking plan, so a trial costs
one linking pass and one report.
"""

from __future__ import annotations

import copy
import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

PARAMS = ("max_stitch_gap", "stitch_dist_thresh", "heading_weight", "no_link_cost")

DEFAULTS = {
    "trials": 50,
    "seed": 0,
    "max_frames": None,          # score only the first N shortened frames
    "weights": {"jump": 5.0, "duplicate_sec": 1.0, "lost_sec": 0.5},
    # name: [low, high]; ints for frame counts, floats otherwise.
    "space": {
        "max_stitch_gap": [10, 600],
        "stitch_dist_thresh": [20.0, 300.0],
        "heading_weight": [0.0, 1.0],
        "no_link_cost": [20.0, 400.0],
    },
}


def optuna_available() -> bool:
    try:
        import optuna  # noqa: F401
        return True
    except Exception:
        return False


def _apply_plan(values: np.ndarray, plan: np.ndarray, fill) -> np.ndarray:
    """values (F, T, ...) re-ordered into linked slots by a stitch plan (F, S)."""
    out = np.full(plan.shape + values.shape[2:], fill, dtype=values.dtype)
    frames, slots = np.nonzero(plan >= 0)
    out[frames, slots] = values[frames, plan[frames, slots]]
    return out


def score_report(report: pd.DataFrame, packed_joins: int, placed_before: int,
                 fps: float, weights: dict) -> dict:
    """The cost of one linking result, and the counts it is built from."""
    jumps = int(report["jumps_over_2_bodies"].sum())
    dup_sec = float(report["duplicate_frames"].sum()) / fps
    lost_sec = max(0, placed_before - int(report["frames_placed"].sum())) / fps
    cost = (packed_joins + weights["jump"] * jumps
            + weights["duplicate_sec"] * dup_sec + weights["lost_sec"] * lost_sec)
    return {"cost": cost, "packed_joins": int(packed_joins), "jumps": jumps,
            "duplicate_sec": round(dup_sec, 2), "lost_sec": round(lost_sec, 2),
            "pieces": int(report["pieces"].sum())}


class LinkingProblem:
    """One session's merged chunks, ready to be linked under many settings."""

    def __init__(self, merged: np.ndarray, node_names, cfg: dict, fps: float,
                 max_frames: Optional[int] = None):
        from sleap_pipeline.body import body_positions, expected_distances, resolve_anchor
        if max_frames:
            merged = merged[:int(max_frames)]
        self.merged, self.node_names, self.cfg, self.fps = merged, list(node_names), cfg, fps
        self.expected, _ = expected_distances(self.node_names, cfg, merged)
        anchor = resolve_anchor(self.node_names, cfg)
        self.pos, self.support = body_positions(merged, self.node_names, cfg,
                                                anchor, self.expected)
        self.placed_before = int((~np.isnan(self.pos[:, :, 0])).sum())

    def evaluate(self, params: dict) -> dict:
        from sleap_pipeline.body import track_quality_report
        from sleap_pipeline.stitcher import GlobalStitcher
        cfg = copy.deepcopy(self.cfg)
        cfg["stitching"].update(params)
        plan, stats = GlobalStitcher(self.node_names, cfg).stitch_plan(
            self.merged, self.pos, return_stats=True)
        pos = _apply_plan(self.pos, plan, np.nan)
        support = _apply_plan(self.support, plan, 0)
        report = track_quality_report(pos, support, self.expected, self.fps)
        weights = {**DEFAULTS["weights"], **(cfg.get("tuning", {}) or {}).get("weights", {})}
        return score_report(report, stats["n_packed_joins"], self.placed_before,
                            self.fps, weights)


def _suggest(trial, space: dict) -> dict:
    out = {}
    for name in PARAMS:
        low, high = space[name]
        if isinstance(low, int) and isinstance(high, int):
            out[name] = trial.suggest_int(name, low, high)
        else:
            out[name] = trial.suggest_float(name, float(low), float(high))
    return out


def tune_linking(problem: LinkingProblem, opts: Optional[dict] = None) -> pd.DataFrame:
    """Run the search; one row per trial, best (lowest cost) first."""
    try:
        import optuna
    except ImportError as exc:
        raise ImportError("Optuna is not installed: pip install optuna "
                          "(or pip install -e .[tuning])") from exc
    opts = {**DEFAULTS, **(opts or {})}
    space = {**DEFAULTS["space"], **(opts.get("space") or {})}
    current = {k: problem.cfg["stitching"][k] for k in PARAMS}

    def objective(trial):
        result = problem.evaluate(_suggest(trial, space))
        for key, value in result.items():
            if key != "cost":
                trial.set_user_attr(key, value)
        return result["cost"]

    count = opts["trials"]
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise ValueError("trials must be a positive integer")

    # Evaluate the actual configuration independently of the search bounds.
    baseline = {"trial": 0, **current, **problem.evaluate(current),
                "state": "COMPLETE", "is_current_config": True}
    rows = [baseline]
    if count > 1:
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        study = optuna.create_study(
            direction="minimize",
            sampler=optuna.samplers.TPESampler(seed=opts["seed"]))
        study.optimize(objective, n_trials=count - 1)
        for trial in study.trials:
            rows.append({"trial": trial.number + 1, **trial.params,
                         **trial.user_attrs, "cost": trial.value,
                         "state": trial.state.name, "is_current_config": False})
    return pd.DataFrame(rows).sort_values("cost", kind="stable").reset_index(drop=True)



def tune_session(vid_dir: Path, cfg: dict, opts: Optional[dict] = None) -> tuple[pd.DataFrame, Path]:
    """Tune one session's linking; writes ``data/tuning_linking.csv``."""
    from sleap_pipeline.steps.step05_stitch_merge import load_merged, session_fps
    opts = {**DEFAULTS, **(cfg.get("tuning", {}) or {}), **(opts or {})}
    merged, node_names, _, _ = load_merged(Path(vid_dir), cfg)
    problem = LinkingProblem(merged, node_names, cfg, session_fps(Path(vid_dir), cfg),
                             opts.get("max_frames"))
    table = tune_linking(problem, opts)
    path = Path(vid_dir) / "data" / "tuning_linking.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)
    return table, path
