"""Zone and object use per animal, compared across conditions.

Ported from ``workflow_scripts/04_cross_session.py``, with its experiment-
specific parts (session names, groups, colours) replaced by the experiment
registry's conditions. Every video is measured the same way, so videos can be
compared:

=====================  =========================================================
time in a zone         body position inside the zone polygon
time in neutral        the arena outside every target zone (a zone *named* as
                       neutral is reported separately as ``neutral_zone_share``)
target ratio           target / (target + neutral)
interaction            body position within a circle on the object's centre,
                       ``k`` times the object's own diameter across; reported
                       at ``reported_diameter``, every ``k`` in the sensitivity
                       table so the cutoff's weight is visible
bout                   a run of at least ``min_bout_sec``
=====================  =========================================================

Positions come from :mod:`sleap_pipeline.body`, the same point the metrics and
figures use. Every frame with a position counts (frames motion detection
removed are frames where the animal stayed put), and every share also has a
``_tracked`` value counted only on TRACKED frames, so a reader can see whether
filled-in frames carried a result.

Statistics: the unit is the animal; identities are not shared between videos,
so comparisons are unpaired (Mann-Whitney U, two-sided, rank-biserial effect).
Rolling-window series get a moving-block bootstrap CI on the difference of
means, which keeps the dependence between overlapping windows, and a Theil-Sen
slope per hour for drift within a session.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

DEFAULTS = {
    "window_min": 10.0,
    "step_min": 1.0,
    "min_bout_sec": 0.5,
    "interaction_diameters": [1.0, 2.0, 3.0],
    "reported_diameter": 2.0,
    "neutral_zone_names": ["neutral"],
}
SHARE_METRICS = ["target_share", "neutral_share", "target_ratio", "interaction_share"]


# ── Geometry ─────────────────────────────────────────────────────────────────

def polygon_xy(entry: dict) -> np.ndarray:
    """An analysis_config zone/object outline as (x, y); it stores [row, col]."""
    return np.asarray(entry.get("coordinates") or [], dtype=float).reshape(-1, 2)[:, ::-1]


def inside_polygon(positions: np.ndarray, polygon: np.ndarray) -> np.ndarray:
    """(frames, animals) mask of positions inside the outline."""
    from matplotlib.path import Path as MplPath
    flat = positions.reshape(-1, 2)
    hit = np.zeros(len(flat), dtype=bool)
    known = ~np.isnan(flat[:, 0])
    if len(polygon) >= 3 and known.any():
        hit[known] = MplPath(polygon).contains_points(flat[known])
    return hit.reshape(positions.shape[:2])


def object_diameter(polygon: np.ndarray) -> float:
    """The object's own width: the mean of its outline's width and height."""
    if len(polygon) == 0:
        return float("nan")
    return float((np.ptp(polygon[:, 0]) + np.ptp(polygon[:, 1])) / 2)


def bouts(mask: np.ndarray, fps: float, min_sec: float) -> Tuple[int, float]:
    """Runs of True lasting at least ``min_sec``: how many, and mean length (s)."""
    edges = np.diff(np.concatenate([[0], mask.astype(int), [0]]))
    lengths = np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1)
    lengths = lengths[lengths >= max(int(min_sec * fps), 1)]
    return int(len(lengths)), float(lengths.mean() / fps) if len(lengths) else 0.0


def _share(mask: np.ndarray, counted: np.ndarray) -> float:
    total = int(counted.sum())
    return float(np.sum(mask & counted) / total) if total else float("nan")


def _ratio(target: np.ndarray, neutral: np.ndarray, counted: np.ndarray) -> float:
    both = int(np.sum((target | neutral) & counted))
    return float(np.sum(target & counted) / both) if both else float("nan")


# ── A session ────────────────────────────────────────────────────────────────

def make_session(name: str, positions: np.ndarray, fps: float, zones: List[dict],
                 objects: List[dict], track_names: Sequence[str],
                 tracked: Optional[np.ndarray] = None, body_px: float = float("nan"),
                 condition: str = "") -> dict:
    """Everything the measures need about one video.

    ``zones`` / ``objects`` are analysis_config entries; ``tracked`` the
    (frames, animals) TRACKED mask, all placed frames when not known.
    """
    placed = ~np.isnan(positions[..., 0])
    return {
        "name": name, "condition": condition, "positions": positions, "fps": float(fps),
        "placed": placed, "tracked": (tracked & placed) if tracked is not None else placed,
        "zones": [{"name": z["name"], "xy": polygon_xy(z)} for z in zones if z.get("coordinates")],
        "objects": [{"name": o["name"], "xy": polygon_xy(o)} for o in objects if o.get("coordinates")],
        "track_names": list(track_names), "n_frames": positions.shape[0],
        "n_animals": positions.shape[1], "body_px": float(body_px),
    }


def zone_masks(session: dict, opts: dict):
    """Target zones by name, the neutral mask, and a zone marked as neutral (or None)."""
    neutral_names = {n.strip().lower() for n in opts["neutral_zone_names"]}
    targets, marked_polygon = {}, None
    for zone in session["zones"]:
        if zone["name"].strip().lower() in neutral_names:
            marked_polygon = zone["xy"]
        else:
            targets[zone["name"]] = inside_polygon(session["positions"], zone["xy"])
    neutral = (session["placed"] & ~np.any(np.stack(list(targets.values())), axis=0)
               if targets else np.zeros_like(session["placed"]))
    marked = (inside_polygon(session["positions"], marked_polygon)
              if marked_polygon is not None else None)
    return targets, neutral, marked


def interaction_masks(session: dict, diameters: Sequence[float]) -> Dict[Tuple[str, float], np.ndarray]:
    masks = {}
    for obj in session["objects"]:
        centre, diameter = obj["xy"].mean(axis=0), object_diameter(obj["xy"])
        for k in diameters:
            masks[(obj["name"], float(k))] = (
                np.linalg.norm(session["positions"] - centre, axis=-1) <= k * diameter / 2)
    return masks


def _pairing(targets: dict, interactions: dict, reported: float, session: dict):
    """Each target zone with the interaction mask of the object of the same name.

    With exactly one object and one target zone they pair whatever their names.
    """
    empty = np.zeros_like(session["placed"])
    if not targets:
        targets = {"(none)": empty}
    objects = sorted({name for name, _ in interactions})
    for zone_name, mask in targets.items():
        inter = interactions.get((zone_name, reported))
        if inter is None and len(objects) == 1 and len(targets) == 1:
            inter = interactions.get((objects[0], reported))
        yield zone_name, mask, (inter if inter is not None else empty)


def session_measures(session: dict, opts: Optional[dict] = None) -> pd.DataFrame:
    """One row per animal and target zone, on all placed and on tracked frames."""
    opts = {**DEFAULTS, **(opts or {})}
    targets, neutral, marked = zone_masks(session, opts)
    interactions = interaction_masks(session, opts["interaction_diameters"])
    fps = session["fps"]
    rows = []
    for t, track in enumerate(session["track_names"]):
        placed = session["placed"][:, t]
        tracked = session["tracked"][:, t]
        neutral_t = neutral[:, t]
        for zone_name, mask, inter in _pairing(targets, interactions,
                                               float(opts["reported_diameter"]), session):
            target_t, inter_t = mask[:, t], inter[:, t]
            entries, _ = bouts(target_t, fps, opts["min_bout_sec"])
            n_bouts, bout_len = bouts(inter_t, fps, opts["min_bout_sec"])
            rows.append({
                "video": session["name"], "condition": session["condition"],
                "track": track, "target": zone_name,
                "minutes_recorded": session["n_frames"] / fps / 60,
                "target_min": float(target_t.sum() / fps / 60),
                "neutral_min": float(neutral_t.sum() / fps / 60),
                "interaction_min": float(inter_t.sum() / fps / 60),
                "target_share": _share(target_t, placed),
                "neutral_share": _share(neutral_t, placed),
                "target_ratio": _ratio(target_t, neutral_t, placed),
                "interaction_share": _share(inter_t, placed),
                "target_entries": entries,
                "interaction_bouts": n_bouts,
                "mean_interaction_bout_sec": bout_len,
                "target_share_tracked": _share(target_t, tracked),
                "neutral_share_tracked": _share(neutral_t, tracked),
                "target_ratio_tracked": _ratio(target_t, neutral_t, tracked),
                "interaction_share_tracked": _share(inter_t, tracked),
                "tracked_share_of_frames": float(tracked.mean()) if len(tracked) else float("nan"),
                "neutral_zone_share": (_share(marked[:, t], placed)
                                       if marked is not None else float("nan")),
            })
    return pd.DataFrame(rows)


def cutoff_sensitivity(session: dict, opts: Optional[dict] = None) -> pd.DataFrame:
    """Interaction share at every circle width."""
    opts = {**DEFAULTS, **(opts or {})}
    rows = []
    for (obj_name, k), mask in interaction_masks(session, opts["interaction_diameters"]).items():
        diameter = object_diameter(next(o["xy"] for o in session["objects"] if o["name"] == obj_name))
        for t, track in enumerate(session["track_names"]):
            rows.append({
                "video": session["name"], "condition": session["condition"],
                "track": track, "object": obj_name, "circle_diameters_of_object": k,
                "radius_px": k * diameter / 2,
                "radius_body_lengths": k * diameter / 2 / session["body_px"],
                "interaction_share": _share(mask[:, t], session["placed"][:, t]),
                "interaction_min": float(mask[:, t].sum() / session["fps"] / 60),
            })
    return pd.DataFrame(rows)


def rolling_windows(session: dict, opts: Optional[dict] = None) -> pd.DataFrame:
    """Each share over a sliding window, per animal."""
    opts = {**DEFAULTS, **(opts or {})}
    targets, neutral, _ = zone_masks(session, opts)
    interactions = interaction_masks(session, opts["interaction_diameters"])
    fps, n = session["fps"], session["n_frames"]
    width = int(round(opts["window_min"] * 60 * fps))
    step = max(int(round(opts["step_min"] * 60 * fps)), 1)
    if width <= 0 or n < width:
        width = n
    rows = []
    for start in range(0, max(n - width + 1, 1), step):
        span = slice(start, min(start + width, n))
        stop = span.stop
        for t, track in enumerate(session["track_names"]):
            placed, neutral_t = session["placed"][span, t], neutral[span, t]
            for zone_name, mask, inter in _pairing(targets, interactions,
                                                   float(opts["reported_diameter"]), session):
                target_t, inter_t = mask[span, t], inter[span, t]
                rows.append({
                    "video": session["name"], "condition": session["condition"],
                    "track": track, "target": zone_name,
                    "window_start_min": start / fps / 60,
                    "window_mid_min": (start + (stop - start) / 2) / fps / 60,
                    "target_share": _share(target_t, placed),
                    "neutral_share": _share(neutral_t, placed),
                    "target_ratio": _ratio(target_t, neutral_t, placed),
                    "interaction_share": _share(inter_t, placed),
                })
    return pd.DataFrame(rows)


# ── Statistics ───────────────────────────────────────────────────────────────

def _finite(values) -> np.ndarray:
    arr = np.asarray(list(values), dtype=float)
    return arr[np.isfinite(arr)]


def mann_whitney(a, b) -> Tuple[float, float, float]:
    """U, two-sided p and rank-biserial effect size; NaNs dropped."""
    from scipy import stats
    a, b = _finite(a), _finite(b)
    if len(a) < 2 or len(b) < 2:
        return float("nan"), float("nan"), float("nan")
    res = stats.mannwhitneyu(a, b, alternative="two-sided")
    return float(res.statistic), float(res.pvalue), float(2 * res.statistic / (len(a) * len(b)) - 1)


def block_bootstrap_ci(a, b, block: int = 10, n_boot: int = 2000,
                       seed: int = 0) -> Tuple[float, float, float]:
    """Difference in means of two rolling series, with a moving-block bootstrap 95% CI."""
    rng = np.random.default_rng(seed)
    a, b = _finite(a), _finite(b)
    if len(a) == 0 or len(b) == 0:
        return float("nan"), float("nan"), float("nan")

    def resample(series):
        size = min(block, len(series))
        starts = rng.integers(0, len(series) - size + 1, size=int(np.ceil(len(series) / size)))
        return np.concatenate([series[s:s + size] for s in starts])[:len(series)]

    diffs = np.array([resample(a).mean() - resample(b).mean() for _ in range(n_boot)])
    return (float(a.mean() - b.mean()), float(np.percentile(diffs, 2.5)),
            float(np.percentile(diffs, 97.5)))


def theil_sen_slope(times, values) -> float:
    """Robust change per hour of a rolling series (times in minutes)."""
    from scipy import stats
    t, v = np.asarray(times, dtype=float), np.asarray(values, dtype=float)
    keep = np.isfinite(t) & np.isfinite(v)
    if keep.sum() < 3:
        return float("nan")
    return float(stats.theilslopes(v[keep], t[keep])[0] * 60)


def compare_groups(measures: pd.DataFrame, rolling: pd.DataFrame,
                   pairs: Sequence[Tuple[str, str]],
                   metrics: Sequence[str] = SHARE_METRICS) -> pd.DataFrame:
    """Every condition pair on every metric, one target zone at a time.

    A video with two target zones holds a row for each; comparing one video's
    second zone with another's first would compare different things.
    """
    rows = []
    for target in sorted(measures["target"].unique()) if len(measures) else []:
        m, r = measures[measures["target"] == target], rolling[rolling["target"] == target]
        for first, second in pairs:
            for metric in metrics:
                a = m.loc[m["condition"] == first, metric]
                b = m.loc[m["condition"] == second, metric]
                u, p, effect = mann_whitney(a, b)
                diff, low, high = block_bootstrap_ci(r.loc[r["condition"] == first, metric],
                                                     r.loc[r["condition"] == second, metric])
                rows.append({
                    "condition_a": first, "condition_b": second, "target": target,
                    "metric": metric,
                    "n_animals_a": int(np.isfinite(a).sum()),
                    "n_animals_b": int(np.isfinite(b).sum()),
                    "median_a": float(np.nanmedian(a)) if np.isfinite(a).any() else float("nan"),
                    "median_b": float(np.nanmedian(b)) if np.isfinite(b).any() else float("nan"),
                    "mann_whitney_u": u, "p_two_sided": p, "rank_biserial": effect,
                    "window_mean_difference": diff, "ci95_low": low, "ci95_high": high,
                })
    return pd.DataFrame(rows)


def learning_slopes(rolling: pd.DataFrame, metrics: Sequence[str] = SHARE_METRICS) -> pd.DataFrame:
    """Per animal, how each share changes over the session (per hour)."""
    rows = []
    for (video, condition, track, target), part in rolling.groupby(
            ["video", "condition", "track", "target"]):
        row = {"video": video, "condition": condition, "track": track, "target": target}
        for metric in metrics:
            row[f"{metric}_per_hour"] = theil_sen_slope(part["window_mid_min"], part[metric])
        rows.append(row)
    return pd.DataFrame(rows)


# ── Methods note ─────────────────────────────────────────────────────────────

def write_methods(sessions: List[dict], out: Path, opts: dict,
                  pairs: Sequence[Tuple[str, str]]) -> Path:
    """methods.md: the rules, the cutoffs per video, and what the tests can say."""
    opts = {**DEFAULTS, **(opts or {})}
    k = opts["reported_diameter"]
    lines = [
        "# How these numbers were made", "",
        "Every video was measured the same way, from `full_length_tracks.slp`, "
        "`position_source.npy` and the zones and objects in `analysis_config.json`.", "",
        "## Definitions", "", "| Measure | Rule |", "|---|---|",
        "| time in a target zone | body position inside the zone outline |",
        "| time in neutral | the arena outside every target zone |",
        f"| neutral_zone_share | a zone named {', '.join(opts['neutral_zone_names'])}, where marked |",
        "| target ratio | target / (target + neutral) |",
        f"| interaction | body position within a circle on the object, {k:g}x its diameter across |",
        f"| bout | a run of at least {opts['min_bout_sec']:g} s |", "",
        "Body position is the point the pipeline reports: placed from the parts that agree "
        "with the body's geometry (`sleap_pipeline.body`), so these numbers match the figures.", "",
        "## Cutoffs per video", "",
        "| Video | condition | minutes | animals | body (px) | object diameter (px) "
        "| radius (px) | radius / body | frames placed | frames tracked |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for s in sessions:
        for obj in s["objects"] or [{"name": "-", "xy": np.zeros((0, 2))}]:
            d = object_diameter(obj["xy"])
            radius = k * d / 2
            lines.append(
                f"| {s['name']} ({obj['name']}) | {s['condition']} "
                f"| {s['n_frames'] / s['fps'] / 60:.0f} | {s['n_animals']} | {s['body_px']:.0f} "
                f"| {d:.0f} | {radius:.0f} | {radius / s['body_px']:.1f} "
                f"| {s['placed'].mean():.0%} | {s['tracked'].mean():.0%} |")
    lines += [
        "", "## Which frames count", "",
        "Every frame with a position counts: motion detection removed the frames where nothing "
        "moved, and the animal was still there. Each share also has a `_tracked` column on frames "
        "tracking actually placed; where the two disagree, filled-in frames carry the result.", "",
        "## Comparisons", "",
    ]
    lines += [f"- {a} vs {b}" for a, b in pairs] or ["- none (fewer than two conditions)"]
    lines += [
        "", "## What the statistics can and cannot say", "",
        "The unit is the animal. Identities are not shared between videos, so every comparison "
        "is unpaired: Mann-Whitney U, two-sided, rank-biserial effect size. Differences also carry "
        "a 95% interval from a moving-block bootstrap over rolling windows. Animals sharing one "
        "arena are not independent, and with one video per condition the condition cannot be told "
        "apart from that recording: these tests describe these animals, not a population.",
    ]
    path = Path(out) / "methods.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
