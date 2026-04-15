# TITLE: Dyadic Behavioral Synchrony
# SCOPE: multi_animal
# ORDER: 130
# DESCRIPTION: Pearson correlation of speed series + frequency-domain coherence. Identifies temporal scales of synchronized movement.
# CITATIONS:
#   Pérez-Manrique & Gomila (2018) Neuroscience & Biobehavioral Reviews 94:275-285 — synchrony review
#   Golani et al (2021) Current Biology — coordinated movement in pairs
#   Welch (1967) IEEE Transactions on Audio — Welch power spectral density (scipy.signal.coherence)

"""
Behavioral synchrony between two animals.

Method 1 — Pearson r of smoothed speed:
  r > 0.5  → strong synchrony (move/rest together)
  r ≈ 0    → independent
  r < 0    → anti-synchrony (one rests when other moves)

Method 2 — Wavelet / spectral coherence (scipy.signal.coherence):
  Identifies which temporal frequency bands are most synchronized.
  High coherence at low frequencies → synchronized exploration bouts.
  High coherence at high frequencies → synchronized fine movements.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import pearsonr
from scipy.signal import coherence
from scipy.ndimage import uniform_filter1d

KEYPOINT    = "thorax"
SMOOTH_SEC  = 2.0    # smoothing for Pearson r (seconds)
WINDOW_SEC  = 60.0   # rolling window for time-varying synchrony (seconds)
NPERSEG_SEC = 30.0   # coherence segment length (seconds)

def _smooth_speed(tracks, node_names, t, fps, keypoint=KEYPOINT, smooth_sec=SMOOTH_SEC):
    ki = node_names.index(keypoint) if keypoint in node_names else 0
    xy = tracks[:, t, ki, :]
    x, y = xy[:, 0].copy(), xy[:, 1].copy()
    valid = ~np.isnan(x)
    if valid.sum() < 20:
        return None
    x = np.interp(np.arange(len(x)), np.where(valid)[0], x[valid])
    y = np.interp(np.arange(len(y)), np.where(valid)[0], y[valid])
    speed = np.sqrt(np.diff(x)**2 + np.diff(y)**2) * fps
    w = max(1, int(smooth_sec * fps))
    return uniform_filter1d(speed, size=w)

if tracks is not None:
    n_tracks = tracks.shape[1]
    if n_tracks < 2:
        print("Requires ≥2 animals.")
    else:
        speeds = {}
        for t in range(n_tracks):
            s = _smooth_speed(tracks, node_names, t, FPS)
            if s is not None:
                speeds[t] = s
        min_len = min(len(s) for s in speeds.values())
        for k in speeds:
            speeds[k] = speeds[k][:min_len]

        pairs = [(a, b) for i, a in enumerate(sorted(speeds)) for b in sorted(speeds)[i+1:]]
        win_f    = int(WINDOW_SEC * FPS)
        nperseg  = int(NPERSEG_SEC * FPS)
        time_arr = np.arange(min_len) / FPS

        results = []
        for a, b in pairs:
            sa, sb = speeds[a], speeds[b]
            la = track_names[a] if a < len(track_names) else f"track_{a}"
            lb = track_names[b] if b < len(track_names) else f"track_{b}"
            label = f"{la}↔{lb}"

            # Global Pearson
            r, pval = pearsonr(sa, sb)

            # Rolling Pearson
            r_roll = []
            t_roll = []
            for i in range(win_f, min_len):
                r_i, _ = pearsonr(sa[i-win_f:i], sb[i-win_f:i])
                r_roll.append(r_i)
                t_roll.append(time_arr[i])
            r_roll = np.array(r_roll)
            t_roll = np.array(t_roll)

            # Spectral coherence
            f_coh, Cxy = coherence(sa, sb, fs=FPS, nperseg=min(nperseg, min_len//4))

            results.append({
                "dyad": label,
                "pearson_r": round(r, 3),
                "p_value": round(pval, 4),
                "mean_rolling_r": round(float(np.mean(r_roll)), 3) if len(r_roll) else np.nan,
                "peak_coherence_freq_hz": round(float(f_coh[np.argmax(Cxy)]), 3),
                "peak_coherence": round(float(np.max(Cxy)), 3),
            })

            fig, axes = plt.subplots(1, 3, figsize=(16, 4))
            # Speed overlay
            ax = axes[0]
            ax.plot(time_arr, sa, lw=0.8, alpha=0.8, label=la)
            ax.plot(time_arr, sb, lw=0.8, alpha=0.8, label=lb)
            ax.set_xlabel("Time (s)"); ax.set_ylabel("Speed (px/s)")
            ax.set_title(f"Speed traces  r={r:.3f} p={pval:.3f}"); ax.legend(fontsize=8)
            # Rolling r
            ax = axes[1]
            ax.plot(t_roll, r_roll, lw=1.2, color="purple")
            ax.axhline(0, color="k", lw=0.5)
            ax.axhline(0.5, color="g", ls="--", lw=0.8, label="r=0.5")
            ax.axhline(-0.5, color="r", ls="--", lw=0.8, label="r=-0.5")
            ax.fill_between(t_roll, r_roll, 0, where=r_roll > 0, alpha=0.2, color="g")
            ax.fill_between(t_roll, r_roll, 0, where=r_roll < 0, alpha=0.2, color="r")
            ax.set_xlabel("Time (s)"); ax.set_ylabel("Rolling Pearson r")
            ax.set_title(f"Rolling synchrony ({WINDOW_SEC:.0f}s window)")
            ax.set_ylim(-1, 1); ax.legend(fontsize=8)
            # Coherence
            ax = axes[2]
            ax.plot(f_coh, Cxy, lw=1.5, color="teal")
            ax.set_xlabel("Frequency (Hz)"); ax.set_ylabel("Coherence")
            ax.set_title(f"Spectral coherence\npeak @ {f_coh[np.argmax(Cxy)]:.3f} Hz")
            ax.set_ylim(0, 1)
            plt.suptitle(f"Dyadic Synchrony: {label}", fontweight="bold")
            plt.tight_layout(); plt.show()

        df_sync = pd.DataFrame(results).set_index("dyad")
        print("\nSynchrony summary:")
        print(df_sync.to_string())
        print("\nPearson r > 0.5 → strong synchrony. Peak coherence freq identifies dominant synchrony timescale.")
else:
    print("tracks is None.")
