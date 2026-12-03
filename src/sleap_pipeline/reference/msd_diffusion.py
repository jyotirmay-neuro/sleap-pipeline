# TITLE: Mean Squared Displacement & Anomalous Diffusion Exponent
# SCOPE: per_video
# ORDER: 20
# DESCRIPTION: MSD(τ) curve with power-law fit. α<1 subdiffusion (confined), α=1 Brownian, α>1 superdiffusion (directed)
# CITATIONS:
#   Michalet X (2010) Physical Review E 82:041914 — optimal MSD fitting
#   Kepten et al (2015) PLOS ONE 10:e0117722 — fitting guidelines, avoid long lags
#   Traja: Shenk et al (2021) JOSS 6:3202

"""Mean Squared Displacement — callable analysis API + notebook block.

Callable API::

    from sleap_pipeline.reference.msd_diffusion import compute_msd, plot_msd

    result = compute_msd(perframe_df=perframe, fps=fps)
    fig = plot_msd(result, track_names=track_names)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def _compute_msd_array(x, y, max_lag=None):
    """Compute MSD(tau) array for position arrays x, y."""
    n = len(x)
    if max_lag is None:
        max_lag = n // 4
    msd = np.zeros(max_lag)
    for lag in range(1, max_lag + 1):
        dx = x[lag:] - x[:-lag]
        dy = y[lag:] - y[:-lag]
        msd[lag - 1] = float(np.nanmean(dx ** 2 + dy ** 2))
    return msd


def _fit_msd_power_law(msd, dt, fit_frac=0.25):
    """Fit MSD = K * tau^alpha using log-linear regression on first fit_frac lags."""
    n_fit = max(4, int(len(msd) * fit_frac))
    tau = np.arange(1, n_fit + 1) * dt
    log_tau = np.log(tau)
    log_msd = np.log(np.maximum(msd[:n_fit], 1e-12))
    coeffs = np.polyfit(log_tau, log_msd, 1)
    alpha = float(coeffs[0])
    K = float(np.exp(coeffs[1]))
    return alpha, K


def compute_msd(
    perframe_df: pd.DataFrame,
    fps: float = 25.0,
    max_lag_sec: float = 10.0,
    fit_frac: float = 0.25,
    accustomisation_sec: float = 0.0,
    movement_ds=None,
) -> dict:
    """Mean squared displacement with power-law fit.

    alpha interpretation:
      alpha ~ 1 -> Brownian / normal diffusion
      alpha < 1 -> subdiffusion (confined, obstructed)
      alpha > 1 -> superdiffusion (persistent / directed)
      alpha ~ 2 -> ballistic (constant velocity)

    Returns dict with per track_id keys + "summary" key.
    """
    accu_frames = int(accustomisation_sec * fps)
    df = perframe_df[perframe_df["frame"] >= accu_frames].copy()
    dt = 1.0 / fps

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
        xv = x[valid]
        yv = y[valid]
        max_lag = min(int(max_lag_sec * fps), len(xv) // 4)
        if max_lag < 4:
            continue

        msd = _compute_msd_array(xv, yv, max_lag)
        alpha, K = _fit_msd_power_law(msd, dt, fit_frac)
        msd_at_1s = float(msd[min(int(fps) - 1, len(msd) - 1)])

        results[int(tid)] = {
            "diffusion_exponent": alpha,
            "diffusion_coefficient": K,
            "msd_at_1s": msd_at_1s,
            "n_valid_frames": int(valid.sum()),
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


def plot_msd(
    result: dict,
    track_names: list | None = None,
    figsize: tuple = (10, 4),
) -> plt.Figure:
    """Bar charts for MSD metrics per track."""
    track_ids = [k for k in result if k != "summary"]
    if not track_ids:
        fig, ax = plt.subplots()
        ax.text(0.5, 0.5, "No data", ha="center")
        return fig

    names = track_names[:len(track_ids)] if track_names else [f"Track {t}" for t in track_ids]
    fig, axes = plt.subplots(1, 2, figsize=figsize)

    for ax, metric, label in [
        (axes[0], "diffusion_exponent", "Diffusion exponent (alpha)"),
        (axes[1], "msd_at_1s", "MSD at 1s (px^2)"),
    ]:
        vals = [result[t].get(metric, float("nan")) for t in track_ids]
        ax.bar(names, vals, color=[f"C{i}" for i in range(len(track_ids))])
        ax.set_title(label, fontsize=9)
        ax.tick_params(axis="x", labelsize=7)

    axes[0].axhline(1.0, color="k", ls="--", lw=0.8, label="Brownian (alpha=1)")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    return fig


# ── NOTEBOOK BLOCK ────────────────────────────────────────────────────────────
# The code below uses injected notebook variables: tracks, node_names, FPS, track_names

import numpy as np  # noqa: F811
import matplotlib.pyplot as plt  # noqa: F811
from scipy.optimize import curve_fit

KEYPOINT = "thorax"
MAX_LAG_FRAC = 0.25   # use first 25% of lags for power-law fit

def _xy(tracks, node_names, keypoint, t):
    ki = node_names.index(keypoint) if keypoint in node_names else 0
    xy = tracks[:, t, ki, :]
    valid = ~np.isnan(xy[:, 0])
    return xy[valid, 0], xy[valid, 1]

# These wrap the private helpers above rather than redefining them. The
# notebook-block versions used to be named ``compute_msd`` and ``fit_msd``,
# which shadowed the public ``compute_msd(perframe_df=..., fps=...)`` API
# defined earlier in this file and made it unreachable on import.
def msd_curve(x, y, max_lag=None):
    """Mean squared displacement of one trajectory, per lag."""
    return _compute_msd_array(np.asarray(x), np.asarray(y), max_lag)


def msd_power_law(msd, dt, fit_frac=MAX_LAG_FRAC):
    """Fit MSD = K * tau^alpha; returns (alpha, K, tau_fit, n_fit)."""
    alpha, K = _fit_msd_power_law(msd, dt, fit_frac)
    n_fit = max(4, int(len(msd) * fit_frac))
    return alpha, K, np.arange(1, n_fit + 1) * dt, n_fit

# ── NOTEBOOK BLOCK ───────────────────────────────────────────────────────────
# The body below runs only when this file is injected into a generated
# notebook, where the managed setup cell has already defined `tracks` (and friends).
# The globals() guard keeps the module importable as a plain API
# (`from sleap_pipeline.reference.msd_diffusion import ...`) — without it, import
# raises NameError and every callable in this file becomes unreachable.
_IN_NOTEBOOK = "tracks" in globals()
if _IN_NOTEBOOK and tracks is not None:
    dt = 1.0 / FPS
    n_tracks = tracks.shape[1]
    fig, axes = plt.subplots(1, n_tracks, figsize=(6 * n_tracks, 5))
    if n_tracks == 1:
        axes = [axes]
    results = []
    for t in range(n_tracks):
        x, y = _xy(tracks, node_names, KEYPOINT, t)
        if len(x) < 20:
            print(f"Track {t}: insufficient valid frames.")
            continue
        msd = msd_curve(x, y)
        alpha, K, tau_fit, n_fit = msd_power_law(msd, dt)
        tau_all = np.arange(1, len(msd) + 1) * dt
        label = track_names[t] if t < len(track_names) else f"track_{t}"
        results.append({"track": label, "alpha": alpha, "K_px2": K,
                        "n_valid_frames": len(x)})
        ax = axes[t]
        ax.loglog(tau_all, msd, "o", ms=3, alpha=0.5, label="MSD")
        tau_pred = tau_fit
        ax.loglog(tau_pred, K * tau_pred**alpha, "r-", lw=2,
                  label=f"fit: K·τ^α  α={alpha:.2f}")
        # Reference slopes
        for ref_alpha, ls, lbl in [(1.0, "--", "α=1 Brownian"), (2.0, ":", "α=2 ballistic")]:
            ax.loglog(tau_pred, msd[0] * tau_pred**ref_alpha / tau_pred[0]**ref_alpha,
                      ls, color="gray", lw=1, label=lbl)
        ax.set_xlabel("Time lag τ (s)")
        ax.set_ylabel("MSD (px²)")
        ax.set_title(f"{label}  α={alpha:.3f}")
        ax.legend(fontsize=8)
    plt.tight_layout(); plt.show()
    import pandas as pd
    df_msd = pd.DataFrame(results)
    print("\nMSD fit results:")
    print(df_msd.to_string(index=False))
    print("\nα interpretation: <1=confined  ≈1=Brownian  >1=directed  ≈2=ballistic")
elif _IN_NOTEBOOK:
    print("tracks is None — run pipeline steps first.")
