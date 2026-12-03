# TITLE: Velocity Autocorrelation & Persistence Length
# SCOPE: per_video
# ORDER: 40
# DESCRIPTION: C(τ) = <v(t)·v(t+τ)> / <|v|²>. Persistence length from decorrelation time τ_c (where C=1/e).
# CITATIONS:
#   Kareiva & Shigesada (1983) Oecologia 56:234-238 — CRW framework
#   Berg (1983) Random Walks in Biology, Princeton UP — persistence length
#   Codling et al (2008) Journal of the Royal Society Interface 5:813-834 — review

"""Velocity Autocorrelation — callable analysis API + notebook block.

Callable API::

    from sleap_pipeline.reference.velocity_autocorrelation import (
        compute_velocity_autocorrelation, plot_velocity_autocorrelation
    )

    result = compute_velocity_autocorrelation(perframe_df=perframe, fps=fps)
    fig = plot_velocity_autocorrelation(result, track_names=track_names)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def _vacf(vx, vy, max_lag):
    """Compute velocity autocorrelation function."""
    norm = float(np.mean(vx ** 2 + vy ** 2))
    if norm == 0:
        return np.zeros(max_lag)
    C = np.zeros(max_lag)
    for lag in range(max_lag):
        n = len(vx) - lag
        if n <= 0:
            break
        C[lag] = float(np.mean(vx[:n] * vx[lag:lag + n] + vy[:n] * vy[lag:lag + n])) / norm
    return C


def compute_velocity_autocorrelation(
    perframe_df: pd.DataFrame,
    fps: float = 25.0,
    max_lag_sec: float = 30.0,
    smooth_frames: int = 3,
    accustomisation_sec: float = 0.0,
    movement_ds=None,
) -> dict:
    """Velocity autocorrelation function (VACF) metrics.

    C(tau) = <v(t).v(t+tau)> / <|v|^2>
    Persistence time tau_c: first lag where C < 1/e.
    Persistence length: mean_speed * tau_c

    Returns dict with per track_id keys + "summary" key.
    """
    from scipy.ndimage import uniform_filter1d

    accu_frames = int(accustomisation_sec * fps)
    df = perframe_df[perframe_df["frame"] >= accu_frames].copy()
    max_lag = min(int(max_lag_sec * fps), 1000)

    results = {}
    for tid in df["track_id"].unique():
        sub = df[df["track_id"] == tid].sort_values("frame")
        if "x" not in sub.columns:
            continue
        x = sub["x"].values.astype(float)
        y = sub["y"].values.astype(float)
        valid = ~np.isnan(x)
        if valid.sum() < 20:
            continue
        xi = np.interp(np.arange(len(x)), np.where(valid)[0], x[valid])
        yi = np.interp(np.arange(len(y)), np.where(valid)[0], y[valid])
        if smooth_frames > 1:
            xi = uniform_filter1d(xi, smooth_frames)
            yi = uniform_filter1d(yi, smooth_frames)
        vx = np.diff(xi) * fps
        vy = np.diff(yi) * fps
        if len(vx) < 5:
            continue

        actual_max_lag = min(max_lag, len(vx) // 2)
        C = _vacf(vx, vy, actual_max_lag)
        tau_arr = np.arange(len(C)) / fps

        tau_c_idx = int(np.argmax(C < (1.0 / np.e))) if np.any(C < (1.0 / np.e)) else len(C)
        tau_c_sec = float(tau_c_idx) / fps
        mean_speed = float(np.mean(np.sqrt(vx ** 2 + vy ** 2)))
        persistence_px = mean_speed * tau_c_sec

        lag_1s = min(int(fps), len(C) - 1)
        lag_5s = min(int(5 * fps), len(C) - 1)

        results[int(tid)] = {
            "autocorr_at_1s": float(C[lag_1s]),
            "autocorr_at_5s": float(C[lag_5s]) if lag_5s < len(C) else float("nan"),
            "persistence_time_s": tau_c_sec,
            "persistence_length_px": persistence_px,
            "mean_speed_px_s": mean_speed,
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


def plot_velocity_autocorrelation(
    result: dict,
    track_names: list | None = None,
    figsize: tuple = (10, 4),
) -> plt.Figure:
    """Bar charts for VACF metrics per track."""
    track_ids = [k for k in result if k != "summary"]
    if not track_ids:
        fig, ax = plt.subplots()
        ax.text(0.5, 0.5, "No data", ha="center")
        return fig

    names = track_names[:len(track_ids)] if track_names else [f"Track {t}" for t in track_ids]
    fig, axes = plt.subplots(1, 3, figsize=figsize)

    for ax, metric, label in [
        (axes[0], "autocorr_at_1s", "Autocorr at 1s"),
        (axes[1], "persistence_time_s", "Persistence time (s)"),
        (axes[2], "persistence_length_px", "Persistence length (px)"),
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
from scipy.optimize import curve_fit

KEYPOINT = "thorax"
MAX_LAG_SEC = 10.0   # maximum lag to compute (seconds)
SMOOTH = 3           # smoothing frames before differentiation

def _velocity_vectors(tracks, node_names, t, keypoint, fps, smooth=SMOOTH):
    ki = node_names.index(keypoint) if keypoint in node_names else 0
    xy = tracks[:, t, ki, :]
    x, y = xy[:, 0].copy(), xy[:, 1].copy()
    valid = ~np.isnan(x)
    if valid.sum() < 20:
        return None, None
    x = np.interp(np.arange(len(x)), np.where(valid)[0], x[valid])
    y = np.interp(np.arange(len(y)), np.where(valid)[0], y[valid])
    if smooth > 1:
        from scipy.ndimage import uniform_filter1d
        x = uniform_filter1d(x, smooth)
        y = uniform_filter1d(y, smooth)
    vx = np.diff(x) * fps
    vy = np.diff(y) * fps
    return vx, vy

def vacf(vx, vy, max_lag):
    norm = np.mean(vx**2 + vy**2)
    if norm == 0:
        return np.zeros(max_lag)
    C = np.zeros(max_lag)
    for lag in range(max_lag):
        n = len(vx) - lag
        if n <= 0:
            break
        C[lag] = np.mean(vx[:n] * vx[lag:lag+n] + vy[:n] * vy[lag:lag+n]) / norm
    return C

def _exp_decay(t, tau):
    return np.exp(-t / tau)

# ── NOTEBOOK BLOCK ───────────────────────────────────────────────────────────
# The body below runs only when this file is injected into a generated
# notebook, where the managed setup cell has already defined `tracks` (and friends).
# The globals() guard keeps the module importable as a plain API
# (`from sleap_pipeline.reference.velocity_autocorrelation import ...`) — without it, import
# raises NameError and every callable in this file becomes unreachable.
_IN_NOTEBOOK = "tracks" in globals()
if _IN_NOTEBOOK and tracks is not None:
    max_lag = int(MAX_LAG_SEC * FPS)
    n_tracks = tracks.shape[1]
    fig, axes = plt.subplots(1, n_tracks, figsize=(6 * n_tracks, 5))
    if n_tracks == 1:
        axes = [axes]
    rows = []
    for t in range(n_tracks):
        vx, vy = _velocity_vectors(tracks, node_names, t, KEYPOINT, FPS)
        if vx is None:
            continue
        C = vacf(vx, vy, min(max_lag, len(vx) // 2))
        tau_arr = np.arange(len(C)) / FPS
        # Find decorrelation time: first lag where C < 1/e
        tau_c_idx = np.argmax(C < (1 / np.e)) if np.any(C < (1 / np.e)) else len(C)
        tau_c_sec = tau_c_idx / FPS
        mean_speed = float(np.mean(np.sqrt(vx**2 + vy**2)))
        persistence_px = mean_speed * tau_c_sec
        label = track_names[t] if t < len(track_names) else f"track_{t}"
        rows.append({"track": label, "tau_c_sec": round(tau_c_sec, 3),
                     "persistence_length_px": round(persistence_px, 1),
                     "mean_speed_px_s": round(mean_speed, 2)})
        ax = axes[t]
        ax.plot(tau_arr, C, lw=1.5, label="VACF")
        ax.axhline(0, color="k", lw=0.5)
        ax.axhline(1 / np.e, color="r", ls="--", lw=1, label="1/e threshold")
        if tau_c_idx < len(C):
            ax.axvline(tau_c_sec, color="r", ls=":", lw=1,
                       label=f"τ_c={tau_c_sec:.2f}s")
        ax.set_xlabel("Lag τ (s)")
        ax.set_ylabel("C(τ)")
        ax.set_title(f"{label}\nτ_c={tau_c_sec:.2f}s  l_p={persistence_px:.0f}px")
        ax.set_ylim(-0.5, 1.1)
        ax.legend(fontsize=8)
    plt.tight_layout(); plt.show()
    import pandas as pd
    df_vacf = pd.DataFrame(rows).set_index("track")
    print("\nVelocity autocorrelation results:")
    print(df_vacf.to_string())
elif _IN_NOTEBOOK:
    print("tracks is None.")
