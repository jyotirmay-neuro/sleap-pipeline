#!/usr/bin/env python
"""
Compare target-zone use and dish interaction across sessions.

    python 04_cross_session.py --sessions pre_blocked=DIR post_open=DIR ... --out OUT_DIR

Each DIR is a session's analysed folder (or a copy holding full_length_tracks.h5
and analysis_config.json). Every measure is computed the same way for every
session, so sessions can be compared:

    time in the target zone      mid-body inside the zone polygon
    time in the neutral zone     the arena outside every target zone (the marked
                                 Neutral zone is reported separately)
    target ratio                 target / (target + neutral)
    interaction with the dish    mid-body within a circle centred on the object,
                                 INTERACTION_DIAMETERS times the object's own
                                 diameter across (2x is the reported one)

Positions come from 03_post_processing.py's body_positions, the same mid-body
point the per-session notebooks use, so these numbers line up with the figures
already produced for each session.

Frames: every frame with a position counts, because the frames motion detection
removed are frames where nothing moved, and the animal was still there. Each
measure also gets a tracked-only value (position_source == TRACKED), so a reader
can see whether filling carried a result.

Outputs (in --out): per_animal_measures.csv, rolling_10min.csv, group_stats.csv,
cutoff_sensitivity.csv, methods.md, and the figures named in the plan.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import h5py
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.path import Path as MplPath  # noqa: E402

log = logging.getLogger("cross_session")

WINDOW_MIN = 10.0            # rolling window width, minutes
STEP_MIN = 1.0               # rolling window step, minutes
MIN_BOUT_SEC = 0.5           # shortest run that counts as a bout, as in the notebook
INTERACTION_DIAMETERS = (1.0, 2.0, 3.0)   # circle width, in object diameters
REPORTED_DIAMETER = 2.0      # the one quoted in the tables and figures
NEUTRAL_NAMES = {"neutral"}
TRACKED = 1                  # position_source code written by 03_post_processing

SESSION_COLOURS = {
    "pre_blocked": "#d62728", "post_blocked": "#ff9896",
    "pre_open": "#1f77b4", "post_open": "#9ecae1",
    "full_block": "#8c564b", "full_block_r2": "#c49c94",
    "full_open": "#2ca02c", "full_open_r2": "#98df8a",
}


# ══════════════════════════════════════════════════════════════════════════════
# Session loading
# ══════════════════════════════════════════════════════════════════════════════

def _post_processing_module():
    """03_post_processing.py, for the position code the rest of the pipeline uses."""
    path = Path(__file__).resolve().parent / "03_post_processing.py"
    spec = importlib.util.spec_from_file_location("wf_post_processing", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _polygon_xy(entry: dict) -> np.ndarray:
    """Zone and object outlines are stored [y, x], as 01_prep_data writes them."""
    coords = entry.get("coordinates") or entry.get("points") or []
    return np.array([(p[1], p[0]) for p in coords], dtype=float)


def load_session(name: str, path: Path, post, cfg: dict) -> Optional[dict]:
    """Positions, zones and objects for one session, or None if it is not ready."""
    tracks_path = path / "full_length_tracks.h5"
    config_path = path / "analysis_config.json"
    if not tracks_path.exists() or not config_path.exists():
        log.warning(f"{name}: no {tracks_path.name} yet — skipped")
        return None

    with h5py.File(tracks_path, "r") as fh:
        tracks = fh["tracks"][:]
        node_names = [n.decode() if isinstance(n, bytes) else n for n in fh["node_names"][:]]
        track_names = ([t.decode() if isinstance(t, bytes) else t for t in fh["track_names"][:]]
                       if "track_names" in fh else None)
        source = fh["position_source"][:] if "position_source" in fh else None

    acfg = json.loads(config_path.read_text())
    fps = float(acfg.get("fps") or cfg.get("fps", 20.0))
    anchor_idx = post.resolve_anchor(node_names, cfg)
    expected, _ = post.expected_link_distances(node_names, cfg, tracks)
    positions, support = post.body_positions(tracks, node_names, cfg, anchor_idx,
                                             expected=expected)
    n_frames, n_animals = positions.shape[0], positions.shape[1]

    zones = [{"name": z["name"], "xy": _polygon_xy(z)} for z in acfg.get("zones", [])]
    objects = [{"name": o["name"], "xy": _polygon_xy(o)} for o in acfg.get("objects", [])]
    zones = [z for z in zones if len(z["xy"]) >= 3]
    objects = [o for o in objects if len(o["xy"]) >= 3]

    body_px = float(expected[0, len(node_names) - 1])
    tracked = (source == TRACKED) if source is not None else np.ones((n_frames, n_animals), bool)
    placed = ~np.isnan(positions[:, :, 0])

    log.info(f"{name}: {n_frames} frames ({n_frames / fps / 60:.0f} min), {n_animals} animals, "
             f"{placed.mean():.0%} placed, {tracked.mean():.0%} tracked, "
             f"zones {[z['name'] for z in zones]}, objects {[o['name'] for o in objects]}")

    return dict(name=name, path=path, positions=positions, support=support, placed=placed,
                tracked=tracked, fps=fps, zones=zones, objects=objects,
                track_names=track_names or [f"track{t}" for t in range(n_animals)],
                body_px=body_px, n_frames=n_frames, n_animals=n_animals)


# ══════════════════════════════════════════════════════════════════════════════
# Masks
# ══════════════════════════════════════════════════════════════════════════════

def inside_polygon(positions: np.ndarray, polygon: np.ndarray) -> np.ndarray:
    """(frames, animals) mask of positions inside the outline."""
    flat = positions.reshape(-1, 2)
    hit = np.zeros(len(flat), dtype=bool)
    known = ~np.isnan(flat[:, 0])
    hit[known] = MplPath(polygon).contains_points(flat[known])
    return hit.reshape(positions.shape[:2])


def object_diameter(polygon: np.ndarray) -> float:
    """The dish's own width: the mean of its outline's width and height."""
    width = float(polygon[:, 0].max() - polygon[:, 0].min())
    height = float(polygon[:, 1].max() - polygon[:, 1].min())
    return (width + height) / 2


def within_circle(positions: np.ndarray, centre: np.ndarray, radius: float) -> np.ndarray:
    return np.linalg.norm(positions - centre, axis=-1) <= radius


def zone_masks(session: dict) -> Tuple[Dict[str, np.ndarray], np.ndarray, Optional[np.ndarray]]:
    """Target zones by name, the neutral mask, and the marked Neutral zone if there is one.

    Neutral has to mean the same thing in every session or the sessions cannot be
    compared: it is the arena outside every target zone. Sessions that also mark a
    Neutral zone (the r2 recordings divide the arena into Target, Control and
    Neutral) get that zone reported separately, as neutral_zone_share.
    """
    targets, neutral_polygon = {}, None
    for zone in session["zones"]:
        if zone["name"].strip().lower() in NEUTRAL_NAMES:
            neutral_polygon = zone["xy"]
        else:
            targets[zone["name"]] = inside_polygon(session["positions"], zone["xy"])

    if targets:
        neutral = session["placed"] & ~np.any(np.stack(list(targets.values())), axis=0)
    else:
        neutral = np.zeros_like(session["placed"])
    marked = inside_polygon(session["positions"], neutral_polygon) if neutral_polygon is not None else None
    return targets, neutral, marked


def interaction_masks(session: dict, diameters: Sequence[float] = INTERACTION_DIAMETERS
                      ) -> Dict[Tuple[str, float], np.ndarray]:
    """Masks for being at each dish, for every circle width being reported."""
    masks = {}
    for obj in session["objects"]:
        centre = obj["xy"].mean(axis=0)
        diameter = object_diameter(obj["xy"])
        for factor in diameters:
            masks[(obj["name"], factor)] = within_circle(
                session["positions"], centre, factor * diameter / 2)
    return masks


def bouts(mask: np.ndarray, fps: float, min_sec: float = MIN_BOUT_SEC) -> Tuple[int, float]:
    """Runs of True lasting at least min_sec: how many, and their mean length in seconds."""
    edges = np.diff(np.concatenate([[0], mask.astype(int), [0]]))
    lengths = np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1)
    lengths = lengths[lengths >= max(int(min_sec * fps), 1)]
    return int(len(lengths)), float(lengths.mean() / fps) if len(lengths) else 0.0


# ══════════════════════════════════════════════════════════════════════════════
# Per-animal measures
# ══════════════════════════════════════════════════════════════════════════════

def _share(mask: np.ndarray, counted: np.ndarray) -> float:
    """Share of the counted frames where mask holds."""
    total = int(counted.sum())
    return float(np.sum(mask & counted) / total) if total else float("nan")


def session_measures(session: dict) -> pd.DataFrame:
    """One row per animal and target, with every measure on both frame sets."""
    targets, neutral, marked_neutral = zone_masks(session)
    interactions = interaction_masks(session)
    fps = session["fps"]
    rows = []

    for t, track in enumerate(session["track_names"]):
        placed = session["placed"][:, t]
        tracked = session["tracked"][:, t] & placed
        neutral_t = neutral[:, t]

        for zone_name, mask in (targets or {"(none)": np.zeros_like(session["placed"])}).items():
            target_t = mask[:, t]
            both = target_t | neutral_t
            interaction = interactions.get((zone_name, REPORTED_DIAMETER))
            interaction_t = (interaction[:, t] if interaction is not None
                             else np.zeros_like(target_t))
            entries, _ = bouts(target_t, fps)
            contact_bouts, contact_len = bouts(interaction_t, fps)

            row = {
                "session": session["name"],
                "track": track,
                "target": zone_name,
                "minutes_recorded": session["n_frames"] / fps / 60,
                "target_min": float(target_t.sum() / fps / 60),
                "neutral_min": float(neutral_t.sum() / fps / 60),
                "interaction_min": float(interaction_t.sum() / fps / 60),
                "target_share": _share(target_t, placed),
                "neutral_share": _share(neutral_t, placed),
                "target_ratio": (float(np.sum(target_t & placed) / np.sum(both & placed))
                                 if np.sum(both & placed) else float("nan")),
                "interaction_share": _share(interaction_t, placed),
                "target_entries": entries,
                "interaction_bouts": contact_bouts,
                "mean_interaction_bout_sec": contact_len,
                # Same measures on tracked frames alone, to show whether the
                # filled-in frames carried the result.
                "target_share_tracked": _share(target_t, tracked),
                "neutral_share_tracked": _share(neutral_t, tracked),
                "target_ratio_tracked": (float(np.sum(target_t & tracked) / np.sum(both & tracked))
                                         if np.sum(both & tracked) else float("nan")),
                "interaction_share_tracked": _share(interaction_t, tracked),
                "tracked_share_of_frames": float(tracked.mean()),
                # Only the r2 recordings mark a Neutral zone; elsewhere neutral is
                # the arena outside the targets, which is what the columns above use.
                "neutral_zone_share": (_share(marked_neutral[:, t], placed)
                                       if marked_neutral is not None else float("nan")),
            }
            rows.append(row)
    return pd.DataFrame(rows)


def cutoff_sensitivity(session: dict) -> pd.DataFrame:
    """Interaction share at every circle width, so the cutoff's weight is visible."""
    interactions = interaction_masks(session)
    rows = []
    for (obj_name, factor), mask in interactions.items():
        diameter = object_diameter(
            next(o["xy"] for o in session["objects"] if o["name"] == obj_name))
        for t, track in enumerate(session["track_names"]):
            placed = session["placed"][:, t]
            rows.append({
                "session": session["name"], "track": track, "object": obj_name,
                "circle_diameters_of_object": factor,
                "radius_px": factor * diameter / 2,
                "radius_body_lengths": factor * diameter / 2 / session["body_px"],
                "interaction_share": _share(mask[:, t], placed),
                "interaction_min": float(mask[:, t].sum() / session["fps"] / 60),
            })
    return pd.DataFrame(rows)


# ══════════════════════════════════════════════════════════════════════════════
# Rolling windows
# ══════════════════════════════════════════════════════════════════════════════

def rolling_windows(session: dict, window_min: float = WINDOW_MIN,
                    step_min: float = STEP_MIN) -> pd.DataFrame:
    """Each measure over a sliding window, per animal."""
    targets, neutral, _ = zone_masks(session)
    interactions = interaction_masks(session)
    fps = session["fps"]
    width = int(round(window_min * 60 * fps))
    step = int(round(step_min * 60 * fps))
    if width <= 0 or session["n_frames"] < width:
        width = session["n_frames"]

    rows = []
    for start in range(0, max(session["n_frames"] - width + 1, 1), max(step, 1)):
        stop = min(start + width, session["n_frames"])
        span = slice(start, stop)
        for t, track in enumerate(session["track_names"]):
            placed = session["placed"][span, t]
            neutral_t = neutral[span, t]
            for zone_name, mask in (targets or {"(none)": np.zeros_like(session["placed"])}).items():
                target_t = mask[span, t]
                both = target_t | neutral_t
                interaction = interactions.get((zone_name, REPORTED_DIAMETER))
                interaction_t = (interaction[span, t] if interaction is not None
                                 else np.zeros_like(target_t))
                rows.append({
                    "session": session["name"], "track": track, "target": zone_name,
                    "window_start_min": start / fps / 60,
                    "window_mid_min": (start + (stop - start) / 2) / fps / 60,
                    "target_share": _share(target_t, placed),
                    "neutral_share": _share(neutral_t, placed),
                    "target_ratio": (float(np.sum(target_t & placed) / np.sum(both & placed))
                                     if np.sum(both & placed) else float("nan")),
                    "interaction_share": _share(interaction_t, placed),
                })
    return pd.DataFrame(rows)


# ══════════════════════════════════════════════════════════════════════════════
# Statistics
# ══════════════════════════════════════════════════════════════════════════════

def mann_whitney(a: Sequence[float], b: Sequence[float]) -> Tuple[float, float, float]:
    """U, two-sided p, and rank-biserial effect size; NaNs dropped."""
    from scipy import stats

    a = np.asarray([v for v in a if np.isfinite(v)], dtype=float)
    b = np.asarray([v for v in b if np.isfinite(v)], dtype=float)
    if len(a) < 2 or len(b) < 2:
        return float("nan"), float("nan"), float("nan")
    result = stats.mannwhitneyu(a, b, alternative="two-sided")
    effect = 2 * result.statistic / (len(a) * len(b)) - 1     # rank-biserial
    return float(result.statistic), float(result.pvalue), float(effect)


def block_bootstrap_ci(a: Sequence[float], b: Sequence[float], block: int = 10,
                       n_boot: int = 2000, seed: int = 0) -> Tuple[float, float, float]:
    """Difference in means of two rolling series, with a moving-block bootstrap CI.

    Rolling windows overlap, so their values are far from independent; resampling
    blocks of consecutive windows keeps that dependence in the interval.
    """
    rng = np.random.default_rng(seed)
    a = np.asarray([v for v in a if np.isfinite(v)], dtype=float)
    b = np.asarray([v for v in b if np.isfinite(v)], dtype=float)
    if len(a) == 0 or len(b) == 0:
        return float("nan"), float("nan"), float("nan")

    def resample(series):
        block_len = min(block, len(series))
        starts = rng.integers(0, len(series) - block_len + 1,
                              size=int(np.ceil(len(series) / block_len)))
        return np.concatenate([series[s:s + block_len] for s in starts])[:len(series)]

    diffs = np.array([resample(a).mean() - resample(b).mean() for _ in range(n_boot)])
    return float(a.mean() - b.mean()), float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def theil_sen_slope(times: Sequence[float], values: Sequence[float]) -> float:
    """Robust change per hour of a rolling series: does the animal drift over the session?"""
    from scipy import stats

    times = np.asarray(times, dtype=float)
    values = np.asarray(values, dtype=float)
    keep = np.isfinite(times) & np.isfinite(values)
    if keep.sum() < 3:
        return float("nan")
    slope = stats.theilslopes(values[keep], times[keep])[0]
    return float(slope * 60)          # per hour


def compare_groups(measures: pd.DataFrame, rolling: pd.DataFrame,
                   groups: Dict[str, List[str]], metrics: Sequence[str],
                   target: str = "Target") -> pd.DataFrame:
    """Every pair of groups, on every metric, with the per-animal test and the series CI.

    One target at a time: a session with a Target and a Control dish holds a row
    for each, and comparing the Control dish of one session against the Target of
    another would be comparing different things.
    """
    measures = measures[measures["target"] == target]
    rolling = rolling[rolling["target"] == target]
    rows = []
    names = list(groups)
    for i, first in enumerate(names):
        for second in names[i + 1:]:
            for metric in metrics:
                a = measures[measures["session"].isin(groups[first])][metric]
                b = measures[measures["session"].isin(groups[second])][metric]
                u, p, effect = mann_whitney(a, b)
                ra = rolling[rolling["session"].isin(groups[first])][metric]
                rb = rolling[rolling["session"].isin(groups[second])][metric]
                diff, low, high = block_bootstrap_ci(ra, rb)
                rows.append({
                    "group_a": first, "group_b": second, "target": target, "metric": metric,
                    "n_animals_a": int(np.isfinite(a).sum()), "n_animals_b": int(np.isfinite(b).sum()),
                    "median_a": float(np.nanmedian(a)) if len(a) else float("nan"),
                    "median_b": float(np.nanmedian(b)) if len(b) else float("nan"),
                    "mann_whitney_u": u, "p_two_sided": p, "rank_biserial": effect,
                    "window_mean_difference": diff,
                    "ci95_low": low, "ci95_high": high,
                })
    return pd.DataFrame(rows)


def learning_slopes(rolling: pd.DataFrame, metrics: Sequence[str]) -> pd.DataFrame:
    """Per animal, how each measure changes over the session (per hour)."""
    rows = []
    for (session, track, target), part in rolling.groupby(["session", "track", "target"]):
        row = {"session": session, "track": track, "target": target}
        for metric in metrics:
            row[f"{metric}_per_hour"] = theil_sen_slope(part["window_mid_min"], part[metric])
        rows.append(row)
    return pd.DataFrame(rows)


# ══════════════════════════════════════════════════════════════════════════════
# Figures
# ══════════════════════════════════════════════════════════════════════════════

def _dot_plot(ax, measures: pd.DataFrame, metric: str, order: Sequence[str], title: str):
    measures = measures[measures["target"] == "Target"]
    for x, session in enumerate(order):
        values = measures[measures["session"] == session][metric].astype(float)
        values = values[np.isfinite(values)]
        if not len(values):
            continue
        colour = SESSION_COLOURS.get(session, "#7f7f7f")
        ax.scatter(np.full(len(values), x) + np.linspace(-0.12, 0.12, len(values)),
                   values * 100, s=28, color=colour, zorder=3, label=None)
        ax.hlines(float(np.median(values)) * 100, x - 0.25, x + 0.25, color=colour, linewidth=2)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(order, rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("% of time")
    ax.set_title(title, fontsize=10)
    ax.grid(alpha=0.3, axis="y")


def figure_by_session(measures: pd.DataFrame, metric: str, title: str, out: Path,
                      order: Sequence[str]):
    fig, ax = plt.subplots(figsize=(1.6 * len(order) + 2, 4))
    _dot_plot(ax, measures, metric, order, title)
    plt.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def figure_rolling(rolling: pd.DataFrame, metric: str, title: str, out: Path,
                   order: Sequence[str]):
    """Each session's animals averaged over time, with the spread between them.

    Drawing every animal made six sessions unreadable, and the median jumps
    between 0 and 100 because within one window an animal is usually either in
    the zone or not. The line is the mean across the session's animals; the band
    is the middle half of them.
    """
    rolling = rolling[rolling["target"] == "Target"]
    fig, ax = plt.subplots(figsize=(12, 4.6))
    for session in order:
        part = rolling[rolling["session"] == session]
        if part.empty:
            continue
        colour = SESSION_COLOURS.get(session, "#7f7f7f")
        grouped = part.groupby("window_mid_min")[metric]
        middle, low, high = grouped.mean(), grouped.quantile(0.25), grouped.quantile(0.75)
        ax.fill_between(middle.index, low.values * 100, high.values * 100,
                        color=colour, alpha=0.15, linewidth=0)
        ax.plot(middle.index, middle.values * 100, color=colour, linewidth=2, label=session)
    ax.set_xlabel(f"Time (min, centre of a {WINDOW_MIN:.0f} min window)")
    ax.set_ylabel("% of time")
    ax.set_ylim(0, 100)
    ax.set_title(title + "  (line: mean of the animals, band: middle half)", fontsize=10)
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def figure_pre_post(measures: pd.DataFrame, pairs: Sequence[Tuple[str, str, str]],
                    metric: str, title: str, out: Path):
    """Each recording's first phase against its second, animal by animal."""
    measures = measures[measures["target"] == "Target"]
    usable = [(label, first, second) for label, first, second in pairs
              if not measures[measures["session"] == first].empty
              and not measures[measures["session"] == second].empty]
    if not usable:
        return
    fig, axes = plt.subplots(1, len(usable), figsize=(3.6 * len(usable), 4), squeeze=False,
                             sharey=True)   # the panels are meant to be compared
    for ax, (label, first, second) in zip(axes[0], usable):
        for phase, session in enumerate((first, second)):
            values = measures[measures["session"] == session][metric].astype(float) * 100
            ax.scatter(np.full(len(values), phase), values, s=30,
                       color=SESSION_COLOURS.get(session, "#7f7f7f"), zorder=3)
            ax.hlines(float(np.nanmedian(values)), phase - 0.2, phase + 0.2,
                      color=SESSION_COLOURS.get(session, "#7f7f7f"), linewidth=2)
        ax.set_xticks([0, 1])
        ax.set_xticklabels([first, second], fontsize=8)
        ax.set_xlim(-0.5, 1.5)
        ax.set_ylabel("% of time")
        ax.set_title(label, fontsize=9)
        ax.grid(alpha=0.3, axis="y")
    plt.suptitle(title, fontsize=10)
    plt.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


# ══════════════════════════════════════════════════════════════════════════════
# Report
# ══════════════════════════════════════════════════════════════════════════════

def write_methods(sessions: List[dict], out: Path, groups: Dict[str, List[str]]):
    lines = [
        "# How these numbers were made",
        "",
        "Every session was measured the same way, from `full_length_tracks.h5` and the zones",
        "and objects marked in `analysis_config.json`.",
        "",
        "## Definitions",
        "",
        "| Measure | Rule |",
        "|---|---|",
        "| time in target zone | the animal's mid-body point inside the zone outline |",
        "| time in neutral zone | the arena outside every target zone, in every session, so sessions can be compared |",
        "| neutral_zone_share | the marked `Neutral` zone, in the sessions that have one (the r2 recordings) |",
        "| target ratio | target / (target + neutral) |",
        f"| interaction with the dish | mid-body within a circle centred on the dish, {REPORTED_DIAMETER:g}x the dish's own diameter across |",
        f"| bout | a run of at least {MIN_BOUT_SEC:g} s |",
        "",
        "The mid-body point is the one the tracking pipeline reports: the position built from",
        "whichever body parts agree with the labelled skeleton (`body_positions` in",
        "03_post_processing.py), so these numbers match each session's own figures.",
        "",
        "## Cutoffs per session",
        "",
        "| Session | minutes | animals | body length (px) | dish diameter (px) | interaction radius (px) | radius in body lengths | frames placed | frames tracked |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for session in sessions:
        for obj in session["objects"] or [{"name": "-", "xy": np.zeros((4, 2))}]:
            diameter = object_diameter(obj["xy"]) if len(obj["xy"]) >= 3 else float("nan")
            radius = REPORTED_DIAMETER * diameter / 2
            lines.append(
                f"| {session['name']} ({obj['name']}) | {session['n_frames'] / session['fps'] / 60:.0f} "
                f"| {session['n_animals']} | {session['body_px']:.0f} | {diameter:.0f} | {radius:.0f} "
                f"| {radius / session['body_px']:.1f} | {session['placed'].mean():.0%} "
                f"| {session['tracked'].mean():.0%} |")

    lines += [
        "",
        "## Reading the numbers",
        "",
        "A session with two dishes (Target and Control) has a row per dish, and comparisons",
        "are made dish by dish. Where a session marks no Neutral zone, neutral is the rest of",
        "the arena, so `target_share` and `target_ratio` are the same number there.",
        "",
        "## Which frames count",
        "",
        "Every frame with a position counts. Motion detection removed the frames where nothing",
        "in the arena moved, and the animal was still where it had been, so those frames are",
        "real time in a zone. Each measure also has a `_tracked` column computed only on frames",
        "tracking actually placed the animal; where the two disagree, the filled-in frames are",
        "carrying the result and the number should be quoted carefully.",
        "",
        "## Groups compared",
        "",
    ]
    for label, members in groups.items():
        lines.append(f"- **{label}**: {', '.join(members)}")

    lines += [
        "",
        "## What the statistics can and cannot say",
        "",
        "The unit is the animal (five per session), and track identities are not shared between",
        "sessions, so every comparison across sessions is unpaired: Mann-Whitney U, two-sided,",
        "with a rank-biserial effect size. Differences between sessions also carry a 95%",
        "interval from a moving-block bootstrap over the rolling windows, which keeps the",
        "dependence between overlapping windows.",
        "",
        "There is **one session per condition**, so the condition and that particular recording",
        "cannot be told apart, and five animals sharing one arena are not independent of each",
        "other. These tests describe these animals on these days; they do not establish a",
        "population effect. A second recording of each condition (full_open_r2 against",
        "full_block_r2) is what would allow that claim.",
    ]
    (out / "methods.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════

RECORDING_PAIRS = [
    ("blocked -> open", "pre_blocked", "post_open"),
    ("open -> blocked", "pre_open", "post_blocked"),
]


def build_groups(available: Sequence[str]) -> Dict[str, List[str]]:
    """The groups asked for, keeping only sessions that are actually present."""
    # The r2 recordings divide the arena into Target, Control and Neutral, so
    # "the arena outside the target" is a different place there than in a
    # session with one dish. Each replicate is therefore its own pair, as asked:
    # full_block against full_open, full_block_r2 against full_open_r2.
    wanted = {
        "blocked->open (recording)": ["pre_blocked", "post_open"],
        "open->blocked (recording)": ["pre_open", "post_blocked"],
        "blocked phases": ["pre_blocked", "post_blocked"],
        "open phases": ["pre_open", "post_open"],
        "full blocked": ["full_block"],
        "full open": ["full_open"],
        "full blocked r2": ["full_block_r2"],
        "full open r2": ["full_open_r2"],
    }
    groups = {}
    for label, members in wanted.items():
        present = [m for m in members if m in available]
        if present:
            groups[f"{label} [{', '.join(present)}]"] = present
    return groups


COMPARISONS = [
    ("blocked->open (recording)", "open->blocked (recording)"),
    ("blocked phases", "open phases"),
    ("full blocked", "full open"),
    ("full blocked r2", "full open r2"),
]


def _match(groups: Dict[str, List[str]], prefix: str) -> Optional[str]:
    """Group labels carry their members, so comparisons look them up by prefix."""
    return next((label for label in groups if label.startswith(prefix)), None)

METRICS = ["target_share", "neutral_share", "target_ratio", "interaction_share"]


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sessions", nargs="+", required=True, metavar="NAME=DIR",
                    help="session name and the folder holding its full_length_tracks.h5")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--config", type=Path, default=None, help="workflow_config.yaml")
    ap.add_argument("--window-min", type=float, default=WINDOW_MIN)
    ap.add_argument("--step-min", type=float, default=STEP_MIN)
    args = ap.parse_args()

    post = _post_processing_module()
    cfg = post._load_config(args.config)
    args.out.mkdir(parents=True, exist_ok=True)

    sessions = []
    for item in args.sessions:
        if "=" not in item:
            log.error(f"--sessions takes NAME=DIR, got {item!r}")
            sys.exit(2)
        name, path = item.split("=", 1)
        session = load_session(name, Path(path), post, cfg)
        if session is not None:
            sessions.append(session)
    if not sessions:
        log.error("No sessions could be read")
        sys.exit(1)

    measures = pd.concat([session_measures(s) for s in sessions], ignore_index=True)
    rolling = pd.concat([rolling_windows(s, args.window_min, args.step_min) for s in sessions],
                        ignore_index=True)
    sensitivity = pd.concat([cutoff_sensitivity(s) for s in sessions], ignore_index=True)
    order = [s["name"] for s in sessions]
    groups = build_groups(order)

    stats_rows = []
    targets = sorted(measures["target"].unique())
    for first, second in COMPARISONS:
        a, b = _match(groups, first), _match(groups, second)
        if a and b:
            for target in targets:
                stats_rows.append(compare_groups(measures, rolling,
                                                 {a: groups[a], b: groups[b]},
                                                 METRICS, target=target))
    group_stats = pd.concat(stats_rows, ignore_index=True) if stats_rows else pd.DataFrame()
    if not group_stats.empty:
        # A dish only one of the groups has cannot be compared; drop those rows.
        group_stats = group_stats[(group_stats["n_animals_a"] > 0)
                                  & (group_stats["n_animals_b"] > 0)].reset_index(drop=True)
    slopes = learning_slopes(rolling, METRICS)

    measures.to_csv(args.out / "per_animal_measures.csv", index=False)
    rolling.to_csv(args.out / "rolling_10min.csv", index=False)
    sensitivity.to_csv(args.out / "cutoff_sensitivity.csv", index=False)
    slopes.to_csv(args.out / "learning_slopes.csv", index=False)
    if not group_stats.empty:
        group_stats.to_csv(args.out / "group_stats.csv", index=False)

    figure_by_session(measures, "target_share", "Time in the target zone",
                      args.out / "zone_time_by_group.png", order)
    figure_by_session(measures, "target_ratio", "Target / (target + neutral)",
                      args.out / "target_ratio_by_group.png", order)
    figure_by_session(measures, "interaction_share",
                      f"At the dish (within {REPORTED_DIAMETER:g}x its diameter)",
                      args.out / "interaction_time_by_group.png", order)
    figure_rolling(rolling, "target_ratio", "Target / (target + neutral), rolling window",
                   args.out / "rolling_target_ratio.png", order)
    figure_rolling(rolling, "interaction_share", "Time at the dish, rolling window",
                   args.out / "rolling_interaction.png", order)
    figure_rolling(rolling, "target_share", "Time in the target zone, rolling window",
                   args.out / "rolling_target_zone.png", order)
    figure_pre_post(measures, RECORDING_PAIRS, "target_ratio",
                    "Target ratio, first phase against second",
                    args.out / "pre_post_change.png")
    figure_pre_post(measures, RECORDING_PAIRS, "interaction_share",
                    "Time at the dish, first phase against second",
                    args.out / "pre_post_interaction.png")

    write_methods(sessions, args.out, groups)
    log.info(f"\nWrote tables and figures to {args.out}")
    if not group_stats.empty:
        log.info("\n" + group_stats.to_string(index=False, float_format=lambda v: f"{v:.3g}"))


if __name__ == "__main__":
    main()
