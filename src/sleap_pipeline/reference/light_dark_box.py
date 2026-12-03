# TITLE: Light-Dark Box Test
# SCOPE: per_video
# ORDER: 130
# DESCRIPTION: Anxiety via light avoidance: dark time fraction, transition rate, latency.
# CITATIONS:
#   Crawley & Goodwin (1980) Pharmacol Biochem Behav 13:167-170 — LDB original protocol

"""Light-Dark Box Test — callable analysis API + notebook block.

Callable API::

    from sleap_pipeline.reference.light_dark_box import compute_ldb, plot_ldb

    result = compute_ldb(perframe_df=perframe, fps=fps)
    fig = plot_ldb(result, track_names=track_names)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def compute_ldb(
    perframe_df: pd.DataFrame,
    fps: float = 25.0,
    light_zone: str = "light",
    dark_zone: str = "dark",
    accustomisation_sec: float = 0.0,
    movement_ds=None,
) -> dict:
    """Light-dark box metrics.

    Dark time fraction > 0.7 indicates elevated anxiety (typical naive mice).
    Latency to light < 60s indicates low anxiety / exploratory drive.

    Returns dict keyed by track_id + "summary" key.
    """
    accu = int(accustomisation_sec * fps)
    df = perframe_df[perframe_df["frame"] >= accu].copy()
    results = {}
    for tid in df["track_id"].unique():
        sub = df[df["track_id"] == tid].sort_values("frame")
        n = len(sub)
        if n == 0:
            continue

        if "zone" in sub.columns:
            zone = sub["zone"]
            in_dark = (zone == dark_zone).values
            in_light = (zone == light_zone).values
        else:
            in_dark = np.zeros(n, dtype=bool)
            in_light = np.zeros(n, dtype=bool)

        dark_frac = float(in_dark.sum()) / max(n, 1)
        transitions = int((np.diff(in_dark.astype(int)) != 0).sum()) if n > 1 else 0
        duration_min = n / fps / 60.0

        latency_light = float(
            sub.loc[in_light, "time_sec"].iloc[0]
        ) if in_light.any() and "time_sec" in sub.columns else float("nan")

        results[int(tid)] = {
            "dark_time_fraction": dark_frac,
            "light_time_fraction": 1.0 - dark_frac,
            "transitions_per_min": float(transitions / duration_min) if duration_min > 0 else 0.0,
            "latency_to_light_s": latency_light,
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


def plot_ldb(
    result: dict,
    track_names: list | None = None,
    figsize: tuple = (10, 4),
) -> plt.Figure:
    """Bar charts for LDB metrics per track."""
    track_ids = [k for k in result if k != "summary"]
    if not track_ids:
        fig, ax = plt.subplots()
        ax.text(0.5, 0.5, "No data", ha="center")
        return fig

    names = track_names[:len(track_ids)] if track_names else [f"T{t}" for t in track_ids]
    fig, axes = plt.subplots(1, 3, figsize=figsize)

    for ax, metric, label in [
        (axes[0], "dark_time_fraction", "Dark time fraction"),
        (axes[1], "transitions_per_min", "Transitions per min"),
        (axes[2], "latency_to_light_s", "Latency to light (s)"),
    ]:
        vals = [result[t].get(metric, float("nan")) for t in track_ids]
        ax.bar(names, vals, color=[f"C{i}" for i in range(len(track_ids))])
        ax.set_title(label, fontsize=9)
        ax.tick_params(axis="x", labelsize=7)

    axes[0].set_ylim(0, 1)
    fig.tight_layout()
    return fig


# ── NOTEBOOK BLOCK ────────────────────────────────────────────────────────────
# Standard usage:
#
#   result = compute_ldb(perframe_df=perframe, fps=FPS, light_zone="light", dark_zone="dark")
#   fig = plot_ldb(result, track_names=track_names)
#   fig.savefig(output_dir / "light_dark_box.png", dpi=150)
#   print(result["summary"])
