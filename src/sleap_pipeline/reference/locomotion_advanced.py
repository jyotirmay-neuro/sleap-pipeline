# TITLE: Advanced Locomotion Metrics
# SCOPE: per_video
# ORDER: 10
# DESCRIPTION: Path straightness, tortuosity/sinuosity (Benhamou 2004), radius of gyration, net displacement
# CITATIONS:
#   Benhamou S (2004) Animal Behaviour 68:1389-1395 (corrected sinuosity)
#   Bovet & Benhamou (1988) J Theoretical Biology 131:419-433
#   Batschelet (1981) Circular Statistics in Biology, Academic Press
#   Kareiva & Shigesada (1983) Oecologia 56:234-238 (correlated random walk)

"""Advanced Locomotion Metrics — callable analysis API + notebook block.

Callable API::

    from sleap_pipeline.reference.locomotion_advanced import compute_locomotion, plot_locomotion

    result = compute_locomotion(perframe_df=perframe, fps=fps)
    fig = plot_locomotion(result, track_names=track_names)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def compute_locomotion(
    perframe_df: pd.DataFrame,
    fps: float = 25.0,
    moving_vel_thresh_px_s: float = 2.0,
    accustomisation_sec: float = 0.0,
    movement_ds=None,
) -> dict:
    """Compute advanced locomotion metrics from perframe DataFrame.

    Key metrics: total_distance_px, mean_velocity_px_s, max_velocity_px_s,
    time_moving_pct, path_straightness, radius_of_gyration_px.

    Parameters
    ----------
    perframe_df : DataFrame with columns: frame, time_sec, track_id, x, y,
        velocity_px_s.
    fps : frames per second.
    moving_vel_thresh_px_s : velocity threshold to count as moving.
    accustomisation_sec : seconds to exclude from start.
    movement_ds : optional xr.Dataset (unused, for API compatibility).

    Returns
    -------
    dict with per track_id keys + "summary" key.
    """
    accu_frames = int(accustomisation_sec * fps)
    df = perframe_df[perframe_df["frame"] >= accu_frames].copy()

    results = {}
    for tid in df["track_id"].unique():
        sub = df[df["track_id"] == tid].sort_values("frame")
        n = len(sub)
        if n < 2:
            continue

        vel = sub["velocity_px_s"].values if "velocity_px_s" in sub.columns else np.zeros(n)
        x = sub["x"].values if "x" in sub.columns else np.zeros(n)
        y = sub["y"].values if "y" in sub.columns else np.zeros(n)

        total_distance_px = float(np.nansum(vel / fps))
        mean_velocity = float(np.nanmean(vel))
        max_velocity = float(np.nanmax(vel))
        time_moving_pct = 100.0 * float((vel >= moving_vel_thresh_px_s).sum()) / max(n, 1)

        # Path straightness: net displacement / path length
        steps = np.sqrt(np.diff(x) ** 2 + np.diff(y) ** 2)
        path_len = float(np.nansum(steps))
        net_disp = float(np.sqrt((x[-1] - x[0]) ** 2 + (y[-1] - y[0]) ** 2))
        path_straightness = net_disp / path_len if path_len > 0 else float("nan")

        # Radius of gyration
        cx, cy = float(np.nanmean(x)), float(np.nanmean(y))
        rog = float(np.sqrt(np.nanmean((x - cx) ** 2 + (y - cy) ** 2)))

        results[int(tid)] = {
            "total_distance_px": total_distance_px,
            "mean_velocity_px_s": mean_velocity,
            "max_velocity_px_s": max_velocity,
            "time_moving_pct": time_moving_pct,
            "path_straightness": path_straightness,
            "radius_of_gyration_px": rog,
            "net_displacement_px": net_disp,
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


def plot_locomotion(
    result: dict,
    track_names: list | None = None,
    figsize: tuple = (12, 4),
) -> plt.Figure:
    """Bar charts for key locomotion metrics per track."""
    track_ids = [k for k in result if k != "summary"]
    if not track_ids:
        fig, ax = plt.subplots()
        ax.text(0.5, 0.5, "No data", ha="center")
        return fig

    names = track_names[:len(track_ids)] if track_names else [f"Track {t}" for t in track_ids]
    metrics = ["total_distance_px", "mean_velocity_px_s", "path_straightness", "radius_of_gyration_px"]
    labels = ["Total distance (px)", "Mean velocity (px/s)", "Path straightness", "Radius of gyration (px)"]

    fig, axes = plt.subplots(1, len(metrics), figsize=figsize)
    for ax, metric, label in zip(axes, metrics, labels):
        vals = [result[t].get(metric, float("nan")) for t in track_ids]
        ax.bar(names, vals, color=[f"C{i}" for i in range(len(track_ids))])
        ax.set_title(label, fontsize=9)
        ax.tick_params(axis="x", labelsize=7)

    fig.tight_layout()
    return fig


# ── NOTEBOOK BLOCK ────────────────────────────────────────────────────────────
# The code below uses injected notebook variables: tracks, node_names, FPS, track_names

import numpy as np  # noqa: F811
import pandas as pd  # noqa: F811
import matplotlib.pyplot as plt  # noqa: F811
from scipy.stats import circmean, circstd

# ── Config ────────────────────────────────────────────────────────────────────
KEYPOINT = "thorax"  # change to any node name; falls back to index 0
MIN_VALID_FRAMES = 30  # skip tracks with fewer valid frames

# ── Helpers ───────────────────────────────────────────────────────────────────
def _get_xy(tracks, node_names, keypoint=KEYPOINT):
    """Extract (x, y) arrays per track. Returns dict {track_idx: (x, y)}."""
    ki = node_names.index(keypoint) if keypoint in node_names else 0
    out = {}
    for t in range(tracks.shape[1]):
        xy = tracks[:, t, ki, :]
        valid = ~np.isnan(xy[:, 0])
        if valid.sum() >= MIN_VALID_FRAMES:
            out[t] = (xy[valid, 0], xy[valid, 1])
    return out

def path_length(x, y):
    return float(np.sum(np.sqrt(np.diff(x)**2 + np.diff(y)**2)))

def net_displacement(x, y):
    return float(np.sqrt((x[-1] - x[0])**2 + (y[-1] - y[0])**2))

def straightness_index(x, y):
    """Net displacement / path length. Range [0, 1]; 1 = perfectly straight."""
    L = path_length(x, y)
    return net_displacement(x, y) / L if L > 0 else np.nan

def radius_of_gyration(x, y):
    """Spatial spread of trajectory around its centroid (px)."""
    cx, cy = np.nanmean(x), np.nanmean(y)
    return float(np.sqrt(np.mean((x - cx)**2 + (y - cy)**2)))

def turning_angles(x, y):
    """Signed turning angles (radians) at each interior point."""
    hdg = np.arctan2(np.diff(y), np.diff(x))
    ta = np.diff(hdg)
    return ((ta + np.pi) % (2 * np.pi)) - np.pi  # wrap to [-π, π]

def benhamou_sinuosity(x, y):
    """
    Corrected sinuosity index (Benhamou 2004).
    SI = sqrt(2 / (step_mean * E[cos(theta)]))
    Lower SI = straighter path; higher = more tortuous.
    Returns NaN if mean cosine turning angle is non-positive.
    """
    step_lengths = np.sqrt(np.diff(x)**2 + np.diff(y)**2)
    ta = turning_angles(x, y)
    mean_step = np.mean(step_lengths)
    mean_cos = np.mean(np.cos(ta))
    if mean_step <= 0 or mean_cos <= 0:
        return np.nan
    return float(np.sqrt(2.0 / (mean_step * mean_cos)))

# ── Compute ───────────────────────────────────────────────────────────────────
# ── NOTEBOOK BLOCK ───────────────────────────────────────────────────────────
# The body below runs only when this file is injected into a generated
# notebook, where the managed setup cell has already defined `tracks` (and friends).
# The globals() guard keeps the module importable as a plain API
# (`from sleap_pipeline.reference.locomotion_advanced import ...`) — without it, import
# raises NameError and every callable in this file becomes unreachable.
_IN_NOTEBOOK = "tracks" in globals()
if _IN_NOTEBOOK and tracks is not None:
    track_xy = _get_xy(tracks, node_names)
    rows = []
    for t, (x, y) in track_xy.items():
        ta = turning_angles(x, y)
        rows.append({
            "track": track_names[t] if t < len(track_names) else f"track_{t}",
            "path_length_px":       path_length(x, y),
            "net_displacement_px":  net_displacement(x, y),
            "straightness_index":   straightness_index(x, y),
            "tortuosity":           path_length(x, y) / max(net_displacement(x, y), 1e-9),
            "benhamou_sinuosity":   benhamou_sinuosity(x, y),
            "radius_of_gyration_px": radius_of_gyration(x, y),
            "mean_abs_turn_deg":    float(np.degrees(np.mean(np.abs(ta)))),
            "turn_circstd_deg":     float(np.degrees(circstd(ta))),
        })
    df_loco = pd.DataFrame(rows).set_index("track")
    display(df_loco.round(3))

    # Bar chart
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, col, label in zip(
        axes,
        ["straightness_index", "benhamou_sinuosity", "radius_of_gyration_px"],
        ["Straightness Index\n(1=straight, 0=random)", "Benhamou Sinuosity\n(lower=straighter)", "Radius of Gyration (px)"],
    ):
        ax.bar(df_loco.index, df_loco[col], alpha=0.8)
        ax.set_title(label); ax.set_xlabel("Track"); ax.tick_params(axis="x", rotation=30)
    plt.tight_layout(); plt.show()
elif _IN_NOTEBOOK:
    print("tracks is None — run Step 4+ first.")
