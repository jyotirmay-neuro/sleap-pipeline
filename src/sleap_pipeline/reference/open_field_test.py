# TITLE: Open Field Test (OFT) Standard Metrics
# SCOPE: per_video
# ORDER: 50
# DESCRIPTION: Center time %, thigmotaxis index, latency to first center entry, locomotion summary. Requires center zone defined in Step 1.
# CITATIONS:
#   Hall (1934) Journal of Comparative Psychology 18:385-403 — original OFT
#   Walsh & Cummins (1976) Psychological Bulletin 83:482-504 — locomotion norms
#   Prut & Belzung (2003) European Journal of Pharmacology 463:3-33 — comprehensive review
#   Seibenhener & Bhave (2015) Journal of Visualized Experiments 96:e52434

"""Open Field Test — callable analysis API + notebook block.

Callable API (import and call from notebooks or scripts)::

    from sleap_pipeline.reference.open_field_test import compute_oft, plot_oft

    result = compute_oft(
        perframe_df=perframe,
        zones=analysis_config["zones"],
        fps=25.0,
        center_zone="center",          # zone name matching Step 1 ROI
        periphery_zone="periphery",    # or None if not defined
        accustomisation_sec=60.0,
        movement_ds=None,              # optional: xr.Dataset from movement_bridge
    )
    fig = plot_oft(result, track_names=track_names)

Returns dict keyed by track_id, plus a "summary" key with cross-track aggregates.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def compute_oft(
    perframe_df: pd.DataFrame,
    zones: list | None = None,
    fps: float = 25.0,
    center_zone: str = "center",
    periphery_zone: str | None = "periphery",
    accustomisation_sec: float = 0.0,
    freeze_vel_thresh_px_s: float = 2.0,
    movement_ds=None,
) -> dict:
    """Compute Open Field Test metrics from perframe DataFrame.

    Parameters
    ----------
    perframe_df : DataFrame with columns: frame, time_sec, track_id, x, y,
        velocity_px_s, zone (optional), is_immobile (optional).
    zones : list of zone dicts from analysis_config.json. Used only for
        zone polygon containment if 'zone' column absent.
    fps : frames per second.
    center_zone : name of center zone in perframe_df['zone'] column.
    periphery_zone : name of periphery zone, or None.
    accustomisation_sec : seconds to exclude from start.
    freeze_vel_thresh_px_s : velocity threshold for freeze detection.
    movement_ds : optional xr.Dataset from movement_bridge for filtered kinematics.
        When provided, velocity values are sourced from movement_ds instead of
        perframe_df['velocity_px_s'].

    Returns
    -------
    dict with keys: per track_id -> metrics dict, "summary" -> cross-track dict.
    """
    accu_frames = int(accustomisation_sec * fps)
    df = perframe_df[perframe_df["frame"] >= accu_frames].copy()

    # Use movement_ds kinematics if available
    if movement_ds is not None:
        try:
            speed = movement_ds["speed"] if "speed" in movement_ds else None
            if speed is not None:
                for tid in df["track_id"].unique():
                    mask = df["track_id"] == tid
                    frames = df.loc[mask, "frame"].values
                    if int(tid) < speed.sizes.get("individuals", 0):
                        spd_vals = speed.isel(individuals=int(tid)).values
                        df.loc[mask, "velocity_px_s"] = spd_vals[
                            np.clip(frames, 0, len(spd_vals) - 1)]
        except Exception:
            pass  # movement unavailable or incompatible, fall back to raw

    results = {}
    for tid in df["track_id"].unique():
        sub = df[df["track_id"] == tid].sort_values("frame")
        n = len(sub)
        if n == 0:
            continue

        vel = sub["velocity_px_s"].values if "velocity_px_s" in sub.columns else np.zeros(n)

        # Zone metrics
        if "zone" in sub.columns:
            in_center = sub["zone"] == center_zone
            center_frames = int(in_center.sum())
            center_time_pct = 100.0 * center_frames / max(n, 1)
            first_center = sub.loc[in_center, "time_sec"]
            latency_center_s = float(first_center.iloc[0]) if len(first_center) else float("nan")
            center_entries = int((np.diff(in_center.values.astype(int)) == 1).sum())
            if periphery_zone:
                in_periph = sub["zone"] == periphery_zone
                thigmotaxis_index = float(in_periph.sum()) / max(n, 1)
            else:
                thigmotaxis_index = float("nan")
        else:
            center_time_pct = latency_center_s = center_entries = float("nan")
            thigmotaxis_index = float("nan")

        # Locomotion
        total_distance_px = float(np.nansum(vel / fps))
        mean_velocity = float(np.nanmean(vel))

        # Freeze
        freeze_mask = vel < freeze_vel_thresh_px_s
        freeze_time_pct = 100.0 * float(freeze_mask.sum()) / max(n, 1)
        freeze_bouts = int((np.diff(freeze_mask.astype(int)) == 1).sum())

        results[int(tid)] = {
            "center_time_pct": center_time_pct,
            "latency_center_s": latency_center_s,
            "center_entries": center_entries,
            "thigmotaxis_index": thigmotaxis_index,
            "total_distance_px": total_distance_px,
            "mean_velocity_px_s": mean_velocity,
            "freeze_time_pct": freeze_time_pct,
            "freeze_bouts": freeze_bouts,
        }

    # Summary: mean across tracks
    if results:
        summary_keys = list(next(iter(results.values())).keys())
        results["summary"] = {
            k: float(np.nanmean([v[k] for v in results.values()
                                  if isinstance(v, dict) and k in v]))
            for k in summary_keys
        }
    else:
        results["summary"] = {}

    return results


def plot_oft(
    result: dict,
    track_names: list | None = None,
    figsize: tuple = (10, 4),
) -> plt.Figure:
    """Bar chart of key OFT metrics per track."""
    track_ids = [k for k in result if k != "summary"]
    if not track_ids:
        fig, ax = plt.subplots()
        ax.text(0.5, 0.5, "No data", ha="center")
        return fig

    metrics = ["center_time_pct", "thigmotaxis_index", "freeze_time_pct",
               "total_distance_px"]
    labels = ["Center time (%)", "Thigmotaxis index", "Freeze time (%)",
              "Total distance (px)"]

    fig, axes = plt.subplots(1, len(metrics), figsize=figsize)
    for ax, metric, label in zip(axes, metrics, labels):
        vals = [result[t].get(metric, float("nan")) for t in track_ids]
        names = (track_names[:len(track_ids)] if track_names
                 else [f"Track {t}" for t in track_ids])
        ax.bar(names, vals, color=[f"C{i}" for i in range(len(track_ids))])
        ax.set_title(label, fontsize=9)
        ax.set_ylabel(label, fontsize=8)
        ax.tick_params(axis="x", labelsize=7)

    fig.tight_layout()
    return fig


# ── NOTEBOOK BLOCK ────────────────────────────────────────────────────────────
# The code below uses injected notebook variables: perframe, FPS, track_names
# It is preserved unchanged for use as a notebook cell block.

import matplotlib.patches as mpatches  # noqa: E402

# ── Adjust these to match your zone names from Step 1 ────────────────────────
CENTER_ZONE = "center"       # name of center zone in analysis_config
PERIPHERY_ZONE = "periphery" # name of periphery zone (or None)

# ── NOTEBOOK BLOCK ───────────────────────────────────────────────────────────
# The body below runs only when this file is injected into a generated
# notebook, where the managed setup cell has already defined `perframe` (and friends).
# The globals() guard keeps the module importable as a plain API
# (`from sleap_pipeline.reference.open_field_test import ...`) — without it, import
# raises NameError and every callable in this file becomes unreachable.
_IN_NOTEBOOK = "perframe" in globals()
if _IN_NOTEBOOK and not perframe.empty:
    results = []
    for tid in perframe["track_id"].unique():
        sub = perframe[perframe["track_id"] == tid].sort_values("frame")
        n = len(sub)
        label = track_names[tid] if tid < len(track_names) else f"track_{int(tid)}"

        # Center zone metrics
        if "zone" in sub.columns:
            in_center = sub["zone"] == CENTER_ZONE
            center_frames = in_center.sum()
            center_time_pct = 100.0 * center_frames / max(n, 1)
            # Latency to first center entry
            first_center = sub.loc[in_center, "time_sec"]
            latency_center_s = float(first_center.iloc[0]) if len(first_center) else np.nan
            # Center entries (zone transitions)
            center_entries = int((np.diff(in_center.values.astype(int)) == 1).sum())
        else:
            center_time_pct = latency_center_s = center_entries = np.nan

        # Thigmotaxis (periphery zone if defined)
        if "zone" in sub.columns and PERIPHERY_ZONE:
            in_periph = sub["zone"] == PERIPHERY_ZONE
            thigmotaxis_index = float(in_periph.sum()) / max(n, 1)
        else:
            thigmotaxis_index = np.nan

        # Locomotion
        total_dist = float(sub["velocity_px_s"].sum() / FPS) if "velocity_px_s" in sub.columns else np.nan
        mean_vel = float(sub["velocity_px_s"].mean()) if "velocity_px_s" in sub.columns else np.nan
        immob_pct = 100.0 * sub["freezing"].mean() if "freezing" in sub.columns else np.nan
        session_dur = float(sub["time_sec"].max() - sub["time_sec"].min()) if n > 1 else np.nan

        results.append({
            "track": label,
            "session_duration_s": round(session_dur, 1),
            "total_distance_px": round(total_dist, 1),
            "mean_velocity_px_s": round(mean_vel, 2),
            "immobility_pct": round(immob_pct, 1),
            "center_time_pct": round(center_time_pct, 1),
            "center_entries": center_entries,
            "latency_first_center_s": round(latency_center_s, 1) if not np.isnan(latency_center_s) else np.nan,
            "thigmotaxis_index": round(thigmotaxis_index, 3),
        })

    df_oft = pd.DataFrame(results).set_index("track")
    display(df_oft)

    # Visualization
    metrics_to_plot = ["center_time_pct", "thigmotaxis_index", "mean_velocity_px_s", "immobility_pct"]
    fig, axes = plt.subplots(1, len(metrics_to_plot), figsize=(14, 4))
    labels_plot = ["Center time (%)", "Thigmotaxis index", "Mean velocity (px/s)", "Immobility (%)"]
    for ax, col, lbl in zip(axes, metrics_to_plot, labels_plot):
        vals = df_oft[col].dropna()
        if len(vals):
            ax.bar(vals.index, vals.values, alpha=0.8)
        ax.set_title(lbl)
        ax.set_xlabel("Track")
        ax.tick_params(axis="x", rotation=30)
    plt.suptitle("Open Field Test Summary", fontweight="bold")
    plt.tight_layout(); plt.show()

    print("\nNote: center_time_pct, thigmotaxis_index require zones 'center'/'periphery' from Step 1 ROI.")
elif _IN_NOTEBOOK:
    print("perframe is empty.")
