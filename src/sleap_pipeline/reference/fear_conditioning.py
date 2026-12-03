# TITLE: Fear Conditioning (Freezing per Epoch)
# SCOPE: per_video
# ORDER: 150
# DESCRIPTION: Freezing fraction per epoch (baseline, CS, US). Requires epoch boundary annotations.
# CITATIONS:
#   Fanselow & Poulos (2005) Annu Rev Psychol 56:207-234 — fear conditioning review
#   Curzon et al (2009) in Methods of Behavior Analysis in Neuroscience — fear conditioning methods

"""Fear Conditioning — callable analysis API + notebook block.

Callable API::

    from sleap_pipeline.reference.fear_conditioning import (
        compute_fear_conditioning, plot_fear_conditioning
    )

    result = compute_fear_conditioning(
        perframe_df=perframe,
        fps=fps,
        epoch_boundaries_sec=[("baseline", 0, 120), ("cs", 120, 300)],
    )
    fig = plot_fear_conditioning(result, track_names=track_names)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def compute_fear_conditioning(
    perframe_df: pd.DataFrame,
    fps: float = 25.0,
    epoch_boundaries_sec: list | None = None,
    freeze_vel_thresh_px_s: float = 2.0,
    min_freeze_sec: float = 1.0,
    accustomisation_sec: float = 0.0,
    movement_ds=None,
) -> dict:
    """Fear conditioning: freezing fraction per epoch.

    Parameters
    ----------
    epoch_boundaries_sec : list of (name, start_sec, end_sec) tuples.
        Default: [("baseline", 0, 120), ("cs", 120, 300)].
    freeze_vel_thresh_px_s : velocity below this = freezing.
    min_freeze_sec : minimum continuous freeze duration to count.

    Returns dict with per track_id keys + "summary" key.
    Each track dict has keys: baseline_freeze_pct, cs_freeze_pct, and
    freeze_fraction_per_epoch (dict of epoch_name -> fraction).
    """
    if epoch_boundaries_sec is None:
        epoch_boundaries_sec = [("baseline", 0, 120), ("cs", 120, 300)]

    accu = int(accustomisation_sec * fps)
    df = perframe_df[perframe_df["frame"] >= accu].copy()
    min_freeze_frames = max(1, int(min_freeze_sec * fps))

    results = {}
    for tid in df["track_id"].unique():
        sub = df[df["track_id"] == tid].sort_values("frame")
        n = len(sub)
        if n == 0:
            continue

        vel = sub["velocity_px_s"].values if "velocity_px_s" in sub.columns else np.zeros(n)
        time_sec = sub["time_sec"].values if "time_sec" in sub.columns else np.arange(n) / fps

        freeze_per_epoch = {}
        for epoch_name, t_start, t_end in epoch_boundaries_sec:
            mask = (time_sec >= t_start) & (time_sec < t_end)
            epoch_vel = vel[mask]
            if len(epoch_vel) == 0:
                freeze_per_epoch[epoch_name] = float("nan")
                continue
            immobile = epoch_vel < freeze_vel_thresh_px_s
            freeze_per_epoch[epoch_name] = float(immobile.sum()) / len(epoch_vel)

        baseline_freeze_pct = freeze_per_epoch.get("baseline", float("nan"))
        if not isinstance(baseline_freeze_pct, float):
            baseline_freeze_pct = float("nan")
        else:
            baseline_freeze_pct = baseline_freeze_pct * 100.0

        cs_freeze_pct = freeze_per_epoch.get("cs", float("nan"))
        if not isinstance(cs_freeze_pct, float):
            cs_freeze_pct = float("nan")
        else:
            cs_freeze_pct = cs_freeze_pct * 100.0

        results[int(tid)] = {
            "baseline_freeze_pct": baseline_freeze_pct,
            "cs_freeze_pct": cs_freeze_pct,
            "freeze_fraction_per_epoch": freeze_per_epoch,
            "overall_freeze_pct": 100.0 * float((vel < freeze_vel_thresh_px_s).sum()) / max(n, 1),
        }

    if results:
        summary_keys = ["baseline_freeze_pct", "cs_freeze_pct", "overall_freeze_pct"]
        results["summary"] = {
            k: float(np.nanmean([v[k] for v in results.values()
                                  if isinstance(v, dict) and k in v]))
            for k in summary_keys
        }
    else:
        results["summary"] = {}

    return results


def plot_fear_conditioning(
    result: dict,
    track_names: list | None = None,
    figsize: tuple = (10, 4),
) -> plt.Figure:
    """Bar charts for fear conditioning freezing per epoch."""
    track_ids = [k for k in result if k != "summary"]
    if not track_ids:
        fig, ax = plt.subplots()
        ax.text(0.5, 0.5, "No data", ha="center")
        return fig

    # Collect all epoch names
    epoch_names = []
    for tid in track_ids:
        fpe = result[tid].get("freeze_fraction_per_epoch", {})
        for e in fpe:
            if e not in epoch_names:
                epoch_names.append(e)

    names = track_names[:len(track_ids)] if track_names else [f"T{t}" for t in track_ids]
    fig, ax = plt.subplots(figsize=figsize)
    x = np.arange(len(names))
    width = 0.8 / max(len(epoch_names), 1)

    for i, epoch in enumerate(epoch_names):
        vals = [result[tid].get("freeze_fraction_per_epoch", {}).get(epoch, float("nan")) * 100
                for tid in track_ids]
        ax.bar(x + i * width - (len(epoch_names) - 1) * width / 2, vals,
               width, label=epoch, alpha=0.8)

    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=8)
    ax.set_ylabel("Freezing (%)")
    ax.set_title("Fear Conditioning — Freezing per Epoch", fontsize=9)
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


# ── NOTEBOOK BLOCK ────────────────────────────────────────────────────────────
# Standard usage:
#
#   result = compute_fear_conditioning(
#       perframe_df=perframe, fps=FPS,
#       epoch_boundaries_sec=[("baseline", 0, 120), ("cs_1", 120, 180), ("cs_2", 240, 300)],
#   )
#   fig = plot_fear_conditioning(result, track_names=track_names)
#   fig.savefig(output_dir / "fear_conditioning.png", dpi=150)
#   print(result["summary"])
