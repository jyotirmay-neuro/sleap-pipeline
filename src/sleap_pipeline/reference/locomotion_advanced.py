# TITLE: Advanced Locomotion Metrics
# SCOPE: per_video
# ORDER: 10
# DESCRIPTION: Path straightness, tortuosity/sinuosity (Benhamou 2004), radius of gyration, net displacement
# CITATIONS:
#   Benhamou S (2004) Animal Behaviour 68:1389-1395 (corrected sinuosity)
#   Bovet & Benhamou (1988) J Theoretical Biology 131:419-433
#   Batschelet (1981) Circular Statistics in Biology, Academic Press
#   Kareiva & Shigesada (1983) Oecologia 56:234-238 (correlated random walk)

"""
Advanced locomotion metrics: straightness index, Benhamou sinuosity, radius of
gyration, net displacement. Works on any keypoint (default: thorax / index 0).
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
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
if tracks is not None:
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
else:
    print("tracks is None — run Step 4+ first.")
