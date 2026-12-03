# TITLE: Forced Swim Test (Porsolt Test)
# SCOPE: per_video
# ORDER: 140
# DESCRIPTION: Immobility bouts, latency, mobile time fraction as depression proxy.
# CITATIONS:
#   Porsolt et al (1977) Nature 266:730-732 — original FST
#   Slattery & Cryan (2012) Nature Protocols 7:1009-1014 — current best practices

"""Forced Swim Test — callable analysis API + notebook block.

Callable API::

    from sleap_pipeline.reference.forced_swim_test import compute_fst, plot_fst

    result = compute_fst(perframe_df=perframe, fps=fps)
    fig = plot_fst(result, track_names=track_names)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def _detect_bouts(binary: np.ndarray, min_frames: int = 1) -> list:
    """Return list of (start, end) frame pairs for True runs >= min_frames."""
    bouts = []
    in_bout = False
    start = 0
    for i, v in enumerate(binary):
        if v and not in_bout:
            start = i
            in_bout = True
        elif not v and in_bout:
            if i - start >= min_frames:
                bouts.append((start, i - 1))
            in_bout = False
    if in_bout and len(binary) - start >= min_frames:
        bouts.append((start, len(binary) - 1))
    return bouts


def compute_fst(
    perframe_df: pd.DataFrame,
    fps: float = 25.0,
    immobility_vel_thresh_px_s: float = 2.0,
    min_bout_sec: float = 1.0,
    accustomisation_sec: float = 0.0,
    movement_ds=None,
) -> dict:
    """Forced Swim Test: immobility bouts, latency, mobile time fraction.

    Immobility threshold: velocity < immobility_vel_thresh_px_s.
    Published norms (Slattery & Cryan 2012):
      Naive mice: 40-70% immobility in last 4 min of 6-min test.

    Returns dict keyed by track_id + "summary" key.
    """
    accu = int(accustomisation_sec * fps)
    min_frames = max(1, int(min_bout_sec * fps))
    df = perframe_df[perframe_df["frame"] >= accu].copy()
    results = {}
    for tid in df["track_id"].unique():
        sub = df[df["track_id"] == tid].sort_values("frame")
        n = len(sub)
        if n == 0:
            continue
        vel = sub["velocity_px_s"].values if "velocity_px_s" in sub.columns else np.zeros(n)
        immobile = vel < immobility_vel_thresh_px_s
        bouts = _detect_bouts(immobile, min_frames)
        immob_time_pct = 100.0 * immobile.sum() / max(n, 1)
        latency_immob = float(sub.iloc[bouts[0][0]]["time_sec"]) if bouts and "time_sec" in sub.columns else float("nan")
        results[int(tid)] = {
            "immobility_time_pct": float(immob_time_pct),
            "mobile_time_pct": 100.0 - float(immob_time_pct),
            "immobility_bout_count": len(bouts),
            "mean_bout_duration_s": float(
                np.mean([(e - s + 1) / fps for s, e in bouts])
            ) if bouts else 0.0,
            "latency_to_immobility_s": latency_immob,
        }
    if results:
        keys = list(next(iter(results.values())).keys())
        results["summary"] = {
            k: float(np.nanmean([v[k] for v in results.values()
                                  if isinstance(v, dict) and k in v]))
            for k in keys
        }
    else:
        results["summary"] = {}
    return results


def plot_fst(
    result: dict,
    track_names: list | None = None,
    figsize: tuple = (12, 4),
) -> plt.Figure:
    """Bar charts for FST metrics per track."""
    track_ids = [k for k in result if k != "summary"]
    if not track_ids:
        fig, ax = plt.subplots()
        ax.text(0.5, 0.5, "No data", ha="center")
        return fig

    names = track_names[:len(track_ids)] if track_names else [f"T{t}" for t in track_ids]
    fig, axes = plt.subplots(1, 3, figsize=figsize)
    for ax, m, label in [
        (axes[0], "immobility_time_pct", "Immobility (%)"),
        (axes[1], "immobility_bout_count", "Bout count"),
        (axes[2], "latency_to_immobility_s", "Latency to immobility (s)"),
    ]:
        ax.bar(names, [result[t].get(m, 0) for t in track_ids])
        ax.set_title(label, fontsize=9)
        ax.tick_params(axis="x", labelsize=7)
    fig.tight_layout()
    return fig


# ── NOTEBOOK BLOCK ────────────────────────────────────────────────────────────
# Standard usage:
#
#   result = compute_fst(perframe_df=perframe, fps=FPS,
#                        immobility_vel_thresh_px_s=2.0, min_bout_sec=1.0)
#   fig = plot_fst(result, track_names=track_names)
#   fig.savefig(output_dir / "forced_swim.png", dpi=150)
#   print(result["summary"])
