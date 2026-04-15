# TITLE: Velocity Autocorrelation & Persistence Length
# SCOPE: per_video
# ORDER: 40
# DESCRIPTION: C(τ) = <v(t)·v(t+τ)> / <|v|²>. Persistence length from decorrelation time τ_c (where C=1/e).
# CITATIONS:
#   Kareiva & Shigesada (1983) Oecologia 56:234-238 — CRW framework
#   Berg (1983) Random Walks in Biology, Princeton UP — persistence length
#   Codling et al (2008) Journal of the Royal Society Interface 5:813-834 — review

"""
Velocity autocorrelation function (VACF):
    C(τ) = <vx(t)·vx(t+τ) + vy(t)·vy(t+τ)> / <vx²+vy²>

For a correlated random walk, C(τ) ≈ exp(-τ/τ_c).
Persistence length: l_p = <speed> × τ_c
    → distance over which the animal "remembers" its direction.

Flat C(τ) ≈ 0 for τ > 0  → uncorrelated random walk (Brownian)
C(τ) decays slowly        → persistent movement (directed exploration)
C(τ) oscillates           → back-and-forth (thigmotaxis / wall bouncing)
"""

import numpy as np
import matplotlib.pyplot as plt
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

if tracks is not None:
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
else:
    print("tracks is None.")
