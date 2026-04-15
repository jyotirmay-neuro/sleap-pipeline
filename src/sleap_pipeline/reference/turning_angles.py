# TITLE: Turning Angle Distribution & Circular Statistics
# SCOPE: per_video
# ORDER: 30
# DESCRIPTION: Per-frame turning angles, circular mean/std, rose plot. Peaked at 0 = forward bias. Uniform = random walk.
# CITATIONS:
#   Batschelet (1981) Circular Statistics in Biology, Academic Press
#   Kareiva & Shigesada (1983) Oecologia 56:234-238
#   Mardia & Jupp (2000) Directional Statistics, Wiley

"""
Turning angle θ[t] = heading[t] - heading[t-1], wrapped to [-π, π].
Circular mean near 0 rad = net forward bias (correlated random walk).
High circular variance = near-random turns.
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import circmean, circstd

KEYPOINT = "thorax"
SMOOTH_FRAMES = 3   # smooth position before computing angles (reduces noise)

def _get_headings(tracks, node_names, t, keypoint=KEYPOINT, smooth=SMOOTH_FRAMES):
    ki = node_names.index(keypoint) if keypoint in node_names else 0
    xy = tracks[:, t, ki, :]
    # Forward-fill NaNs for continuity, then restore
    x, y = xy[:, 0].copy(), xy[:, 1].copy()
    valid = ~np.isnan(x)
    if valid.sum() < 10:
        return np.array([]), np.array([])
    # Interpolate NaNs
    xi = np.interp(np.arange(len(x)), np.where(valid)[0], x[valid])
    yi = np.interp(np.arange(len(x)), np.where(valid)[0], y[valid])
    if smooth > 1:
        from scipy.ndimage import uniform_filter1d
        xi = uniform_filter1d(xi, smooth)
        yi = uniform_filter1d(yi, smooth)
    return xi, yi

def turning_angles_from_xy(x, y):
    hdg = np.arctan2(np.diff(y), np.diff(x))
    ta = np.diff(hdg)
    return ((ta + np.pi) % (2 * np.pi)) - np.pi

if tracks is not None:
    n_tracks = tracks.shape[1]
    fig, axes = plt.subplots(2, n_tracks, figsize=(5 * n_tracks, 8))
    if n_tracks == 1:
        axes = axes.reshape(2, 1)
    rows = []
    for t in range(n_tracks):
        x, y = _get_headings(tracks, node_names, t)
        if len(x) < 10:
            continue
        ta = turning_angles_from_xy(x, y)
        label = track_names[t] if t < len(track_names) else f"track_{t}"
        cm = float(circmean(ta, high=np.pi, low=-np.pi))
        cs = float(circstd(ta, high=np.pi, low=-np.pi))
        mean_abs = float(np.degrees(np.mean(np.abs(ta))))
        rows.append({"track": label,
                     "circular_mean_deg": np.degrees(cm),
                     "circular_std_deg": np.degrees(cs),
                     "mean_abs_turn_deg": mean_abs,
                     "n_turns": len(ta)})
        # Histogram (linear)
        ax_lin = axes[0, t]
        ax_lin.hist(np.degrees(ta), bins=72, range=(-180, 180),
                    density=True, color="steelblue", alpha=0.8, edgecolor="none")
        ax_lin.axvline(0, color="k", lw=0.8, ls="--")
        ax_lin.set_xlabel("Turning angle (°)")
        ax_lin.set_ylabel("Density")
        ax_lin.set_title(f"{label}\ncirc.mean={np.degrees(cm):.1f}° std={np.degrees(cs):.1f}°")
        # Rose plot (polar histogram)
        ax_pol = plt.subplot(2, n_tracks, n_tracks + t + 1, projection="polar")
        counts, bins = np.histogram(ta, bins=36, range=(-np.pi, np.pi))
        widths = np.diff(bins)
        ax_pol.bar(bins[:-1], counts, width=widths, align="edge", alpha=0.7,
                   color="steelblue", edgecolor="white", lw=0.5)
        ax_pol.set_theta_zero_location("N")
        ax_pol.set_theta_direction(-1)
        ax_pol.set_title(f"{label} rose", pad=15)
    plt.tight_layout(); plt.show()
    import pandas as pd
    df_ta = pd.DataFrame(rows).set_index("track")
    print("\nTurning angle statistics:")
    print(df_ta.round(3))
    print("\nNotes: circular_mean≈0 = forward bias; high circular_std = random walk")
else:
    print("tracks is None.")
