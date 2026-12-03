# TITLE: Resident-Intruder Test
# SCOPE: multi_animal
# ORDER: 160
# DESCRIPTION: Attack latency, pursuit events, proximity time between resident and intruder.
# CITATIONS:
#   Miczek (1979) Science 205:575-578 — resident-intruder paradigm
#   Brain (1981) Prog Neurobiol 17:237-259 — aggression assay methods

"""Resident-Intruder Test — callable analysis API + notebook block.

Callable API::

    from sleap_pipeline.reference.resident_intruder import (
        compute_resident_intruder, plot_resident_intruder
    )

    result = compute_resident_intruder(perframe_df=perframe, fps=fps,
                                        resident_track_id=0, intruder_track_id=1)
    fig = plot_resident_intruder(result)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def compute_resident_intruder(
    perframe_df: pd.DataFrame,
    fps: float = 25.0,
    resident_track_id: int = 0,
    intruder_track_id: int = 1,
    approach_dist_px: float = 80.0,
    attack_dist_px: float = 30.0,
    approach_speed_px_s: float = 10.0,
    accustomisation_sec: float = 0.0,
    movement_ds=None,
) -> dict:
    """Resident-intruder metrics: proximity time, pursuit events, attack latency.

    Requires perframe_df with at least 2 track IDs.
    Proximity detected via inter_animal_dist_px column (if available) or x/y distance.

    Returns dict with top-level keys for the interaction pair + "summary" key.
    """
    accu = int(accustomisation_sec * fps)
    df = perframe_df[perframe_df["frame"] >= accu].copy()

    sub_r = df[df["track_id"] == resident_track_id].sort_values("frame").set_index("frame")
    sub_i = df[df["track_id"] == intruder_track_id].sort_values("frame").set_index("frame")
    common = sub_r.index.intersection(sub_i.index)

    if len(common) < 2:
        return {"summary": {
            "proximity_time_pct": float("nan"),
            "attack_latency_s": float("nan"),
            "pursuit_events": 0,
        }}

    # Compute inter-animal distance
    if "inter_animal_dist_px" in sub_r.columns:
        dist = sub_r.loc[common, "inter_animal_dist_px"].values
    else:
        xr = sub_r.loc[common, "x"].values if "x" in sub_r.columns else np.zeros(len(common))
        yr = sub_r.loc[common, "y"].values if "y" in sub_r.columns else np.zeros(len(common))
        xi = sub_i.loc[common, "x"].values if "x" in sub_i.columns else np.zeros(len(common))
        yi = sub_i.loc[common, "y"].values if "y" in sub_i.columns else np.zeros(len(common))
        dist = np.sqrt((xr - xi) ** 2 + (yr - yi) ** 2)

    n = len(dist)
    in_approach = dist < approach_dist_px
    in_attack = dist < attack_dist_px
    proximity_time_pct = 100.0 * float(in_approach.sum()) / max(n, 1)

    # Attack latency: first time in attack zone
    time_sec = sub_r.loc[common, "time_sec"].values if "time_sec" in sub_r.columns else np.arange(n) / fps
    attack_frames = np.where(in_attack)[0]
    attack_latency_s = float(time_sec[attack_frames[0]]) if len(attack_frames) else float("nan")

    # Pursuit events: resident closes rapidly toward intruder
    d_diff = np.diff(dist)
    vel_r = sub_r.loc[common, "velocity_px_s"].values if "velocity_px_s" in sub_r.columns else np.zeros(n)
    closing = d_diff < -(approach_speed_px_s / fps)
    not_close = dist[:-1] >= approach_dist_px
    pursuit_events = int((closing & not_close).sum())

    pair_key = f"{int(resident_track_id)}-{int(intruder_track_id)}"
    results = {
        pair_key: {
            "resident_track_id": int(resident_track_id),
            "intruder_track_id": int(intruder_track_id),
            "proximity_time_pct": proximity_time_pct,
            "attack_latency_s": attack_latency_s,
            "pursuit_events": pursuit_events,
            "attack_bout_count": int((np.diff(in_attack.astype(int)) == 1).sum()),
        }
    }
    summary_keys = ["proximity_time_pct", "attack_latency_s", "pursuit_events", "attack_bout_count"]
    results["summary"] = {
        k: float(np.nanmean([v[k] for v in results.values()
                              if isinstance(v, dict) and k in v]))
        for k in summary_keys
    }
    return results


def plot_resident_intruder(
    result: dict,
    figsize: tuple = (10, 4),
) -> plt.Figure:
    """Bar charts for resident-intruder metrics."""
    pair_keys = [k for k in result if k != "summary" and isinstance(result[k], dict)]
    if not pair_keys:
        fig, ax = plt.subplots()
        ax.text(0.5, 0.5, "No data", ha="center")
        return fig

    fig, axes = plt.subplots(1, 3, figsize=figsize)
    for ax, metric, label in [
        (axes[0], "proximity_time_pct", "Proximity time (%)"),
        (axes[1], "pursuit_events", "Pursuit events"),
        (axes[2], "attack_latency_s", "Attack latency (s)"),
    ]:
        vals = [result[k].get(metric, float("nan")) for k in pair_keys]
        ax.bar(pair_keys, vals, color=[f"C{i}" for i in range(len(pair_keys))])
        ax.set_title(label, fontsize=9)
        ax.tick_params(axis="x", labelsize=7)

    fig.tight_layout()
    return fig


# ── NOTEBOOK BLOCK ────────────────────────────────────────────────────────────
# Standard usage:
#
#   result = compute_resident_intruder(
#       perframe_df=perframe, fps=FPS,
#       resident_track_id=0, intruder_track_id=1,
#       approach_dist_px=80.0,
#   )
#   fig = plot_resident_intruder(result)
#   fig.savefig(output_dir / "resident_intruder.png", dpi=150)
#   print(result["summary"])
