# TITLE: Turning Angle Distribution & Circular Statistics
# SCOPE: per_video
# ORDER: 30
# DESCRIPTION: Per-frame turning angles, circular mean/std, rose plot. Peaked at 0 = forward bias. Uniform = random walk.
# CITATIONS:
#   Batschelet (1981) Circular Statistics in Biology, Academic Press
#   Kareiva & Shigesada (1983) Oecologia 56:234-238
#   Mardia & Jupp (2000) Directional Statistics, Wiley

"""Turning Angles — callable analysis API + notebook block.

Callable API::

    from sleap_pipeline.reference.turning_angles import compute_turning_angles, plot_turning_angles

    result = compute_turning_angles(perframe_df=perframe, fps=fps)
    fig = plot_turning_angles(result, track_names=track_names)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def compute_turning_angles(
    perframe_df: pd.DataFrame,
    fps: float = 25.0,
    step_frames: int = 5,
    smooth_frames: int = 3,
    accustomisation_sec: float = 0.0,
    movement_ds=None,
) -> dict:
    """Compute turning angle distribution and circular statistics.

    Turning angle theta[t] = heading[t] - heading[t-1], wrapped to [-pi, pi].
    Circular mean near 0 = net forward bias (correlated random walk).
    High circular variance = near-random turns.

    Parameters
    ----------
    step_frames : frame step for heading computation (larger = less noisy).
    smooth_frames : smoothing window applied to x/y before heading.
    """
    from scipy.stats import circmean, circstd
    from scipy.ndimage import uniform_filter1d

    accu_frames = int(accustomisation_sec * fps)
    df = perframe_df[perframe_df["frame"] >= accu_frames].copy()

    results = {}
    for tid in df["track_id"].unique():
        sub = df[df["track_id"] == tid].sort_values("frame")
        if "x" not in sub.columns:
            continue
        x = sub["x"].values.astype(float)
        y = sub["y"].values.astype(float)
        valid = ~np.isnan(x)
        if valid.sum() < 10:
            continue

        xi = np.interp(np.arange(len(x)), np.where(valid)[0], x[valid])
        yi = np.interp(np.arange(len(y)), np.where(valid)[0], y[valid])

        if smooth_frames > 1:
            xi = uniform_filter1d(xi, smooth_frames)
            yi = uniform_filter1d(yi, smooth_frames)

        # Subsample by step_frames
        xs = xi[::step_frames]
        ys = yi[::step_frames]
        if len(xs) < 3:
            continue

        hdg = np.arctan2(np.diff(ys), np.diff(xs))
        ta = np.diff(hdg)
        ta = ((ta + np.pi) % (2 * np.pi)) - np.pi

        cm = float(circmean(ta, high=np.pi, low=-np.pi))
        cs = float(circstd(ta, high=np.pi, low=-np.pi))
        mean_abs = float(np.degrees(np.mean(np.abs(ta))))

        # Sinuosity: path length / net displacement
        steps = np.sqrt(np.diff(xs) ** 2 + np.diff(ys) ** 2)
        path_len = float(np.sum(steps))
        net_d = float(np.sqrt((xs[-1] - xs[0]) ** 2 + (ys[-1] - ys[0]) ** 2))
        sinuosity = path_len / max(net_d, 1.0)

        results[int(tid)] = {
            "mean_turn_angle_deg": float(np.degrees(cm)),
            "angular_velocity_deg_s": mean_abs * fps / step_frames,
            "circular_std_deg": float(np.degrees(cs)),
            "sinuosity": sinuosity,
            "n_turns": len(ta),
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


def plot_turning_angles(
    result: dict,
    track_names: list | None = None,
    figsize: tuple = (10, 4),
) -> plt.Figure:
    """Bar charts for turning angle metrics per track."""
    track_ids = [k for k in result if k != "summary"]
    if not track_ids:
        fig, ax = plt.subplots()
        ax.text(0.5, 0.5, "No data", ha="center")
        return fig

    names = track_names[:len(track_ids)] if track_names else [f"Track {t}" for t in track_ids]
    fig, axes = plt.subplots(1, 3, figsize=figsize)

    for ax, metric, label in [
        (axes[0], "mean_turn_angle_deg", "Mean turn angle (deg)"),
        (axes[1], "circular_std_deg", "Circular std (deg)"),
        (axes[2], "sinuosity", "Sinuosity"),
    ]:
        vals = [result[t].get(metric, float("nan")) for t in track_ids]
        ax.bar(names, vals, color=[f"C{i}" for i in range(len(track_ids))])
        ax.set_title(label, fontsize=9)
        ax.tick_params(axis="x", labelsize=7)

    fig.tight_layout()
    return fig


# ── NOTEBOOK BLOCK ────────────────────────────────────────────────────────────
# The code below uses injected notebook variables: tracks, node_names, FPS, track_names

import numpy as np  # noqa: F811
import matplotlib.pyplot as plt  # noqa: F811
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

# ── NOTEBOOK BLOCK ───────────────────────────────────────────────────────────
# The body below runs only when this file is injected into a generated
# notebook, where the managed setup cell has already defined `tracks` (and friends).
# The globals() guard keeps the module importable as a plain API
# (`from sleap_pipeline.reference.turning_angles import ...`) — without it, import
# raises NameError and every callable in this file becomes unreachable.
_IN_NOTEBOOK = "tracks" in globals()
if _IN_NOTEBOOK and tracks is not None:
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
elif _IN_NOTEBOOK:
    print("tracks is None.")
