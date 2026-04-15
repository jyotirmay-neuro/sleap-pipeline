# TITLE: Mean Squared Displacement & Anomalous Diffusion Exponent
# SCOPE: per_video
# ORDER: 20
# DESCRIPTION: MSD(τ) curve with power-law fit. α<1 subdiffusion (confined), α=1 Brownian, α>1 superdiffusion (directed)
# CITATIONS:
#   Michalet X (2010) Physical Review E 82:041914 — optimal MSD fitting
#   Kepten et al (2015) PLOS ONE 10:e0117722 — fitting guidelines, avoid long lags
#   Traja: Shenk et al (2021) JOSS 6:3202

"""
MSD(τ) = <|r(t+τ) - r(t)|^2>  averaged over all t.
Fit: MSD(τ) = K * τ^α
α interpretation:
  α ≈ 1   → Brownian / normal diffusion
  α < 1   → subdiffusion (confined, obstructed)
  α > 1   → superdiffusion (persistent / directed)
  α ≈ 2   → ballistic (constant velocity)
Only fit first 25% of lags to avoid statistical bias from sparse long-lag sampling.
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

KEYPOINT = "thorax"
MAX_LAG_FRAC = 0.25   # use first 25% of lags for power-law fit

def _xy(tracks, node_names, keypoint, t):
    ki = node_names.index(keypoint) if keypoint in node_names else 0
    xy = tracks[:, t, ki, :]
    valid = ~np.isnan(xy[:, 0])
    return xy[valid, 0], xy[valid, 1]

def compute_msd(x, y, max_lag=None):
    n = len(x)
    if max_lag is None:
        max_lag = n // 4
    msd = np.zeros(max_lag)
    for lag in range(1, max_lag + 1):
        dx = x[lag:] - x[:-lag]
        dy = y[lag:] - y[:-lag]
        msd[lag - 1] = np.nanmean(dx**2 + dy**2)
    return msd

def fit_msd(msd, dt, fit_frac=MAX_LAG_FRAC):
    """Fit MSD = K * tau^alpha using log-linear regression on first fit_frac of lags."""
    n_fit = max(4, int(len(msd) * fit_frac))
    tau = np.arange(1, n_fit + 1) * dt
    log_tau = np.log(tau)
    log_msd = np.log(np.maximum(msd[:n_fit], 1e-12))
    coeffs = np.polyfit(log_tau, log_msd, 1)
    alpha = coeffs[0]
    K = np.exp(coeffs[1])
    return alpha, K, tau, n_fit

if tracks is not None:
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
        msd = compute_msd(x, y)
        alpha, K, tau_fit, n_fit = fit_msd(msd, dt)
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
else:
    print("tracks is None — run pipeline steps first.")
