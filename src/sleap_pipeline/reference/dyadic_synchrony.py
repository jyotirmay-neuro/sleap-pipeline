# TITLE: Dyadic Behavioral Synchrony
# SCOPE: multi_animal
# ORDER: 130
# DESCRIPTION: Pearson correlation of speed series + frequency-domain coherence. Identifies temporal scales of synchronized movement.
# CITATIONS:
#   Pérez-Manrique & Gomila (2018) Neuroscience & Biobehavioral Reviews 94:275-285 — synchrony review
#   Golani et al (2021) Current Biology — coordinated movement in pairs
#   Welch (1967) IEEE Transactions on Audio — Welch power spectral density (scipy.signal.coherence)

"""Dyadic Behavioral Synchrony — callable analysis API + notebook block.

Callable API::

    from sleap_pipeline.reference.dyadic_synchrony import (
        compute_dyadic_synchrony, plot_dyadic_synchrony
    )

    result = compute_dyadic_synchrony(perframe_df=perframe, fps=fps)
    fig = plot_dyadic_synchrony(result)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def compute_dyadic_synchrony(
    perframe_df: pd.DataFrame,
    fps: float = 25.0,
    smooth_sec: float = 2.0,
    max_lag_sec: float = 5.0,
    accustomisation_sec: float = 0.0,
    movement_ds=None,
) -> dict:
    """Pearson cross-correlation of smoothed velocity between animal pairs.

    Returns dict keyed by dyad string "tid_a-tid_b", plus "summary" key.

    Metrics per dyad:
      velocity_cross_correlation : global Pearson r of smoothed velocity
      lag_at_max_s : lag (seconds) at peak cross-correlation
      synchrony_index : max cross-correlation value within max_lag_sec window
    """
    from scipy.ndimage import uniform_filter1d
    from scipy.stats import pearsonr

    accu_frames = int(accustomisation_sec * fps)
    df = perframe_df[perframe_df["frame"] >= accu_frames].copy()

    track_ids = sorted(df["track_id"].unique())
    if len(track_ids) < 2:
        return {"summary": {"velocity_cross_correlation": float("nan"),
                             "lag_at_max_s": float("nan"),
                             "synchrony_index": float("nan")}}

    # Build smoothed velocity per track
    smooth_frames = max(1, int(smooth_sec * fps))
    speeds = {}
    for tid in track_ids:
        sub = df[df["track_id"] == tid].sort_values("frame")
        if "velocity_px_s" in sub.columns:
            v = sub["velocity_px_s"].values.astype(float)
        elif "x" in sub.columns:
            x = sub["x"].values.astype(float)
            y = sub["y"].values.astype(float)
            v = np.concatenate([[0], np.sqrt(np.diff(x) ** 2 + np.diff(y) ** 2) * fps])
        else:
            continue
        speeds[int(tid)] = uniform_filter1d(v, size=smooth_frames)

    pairs = [(track_ids[i], track_ids[j])
             for i in range(len(track_ids))
             for j in range(i + 1, len(track_ids))]

    results = {}
    max_lag_f = int(max_lag_sec * fps)

    for a, b in pairs:
        if int(a) not in speeds or int(b) not in speeds:
            continue
        sa = speeds[int(a)]
        sb = speeds[int(b)]
        min_len = min(len(sa), len(sb))
        sa, sb = sa[:min_len], sb[:min_len]
        if min_len < 10:
            continue

        r, _ = pearsonr(sa, sb)

        # Lagged cross-correlation within max_lag window
        sa_n = (sa - sa.mean()) / (sa.std() + 1e-12)
        sb_n = (sb - sb.mean()) / (sb.std() + 1e-12)
        from scipy.signal import correlate
        xc_full = correlate(sa_n, sb_n, mode="full") / min_len
        n_half = min_len - 1
        lags = np.arange(-n_half, n_half + 1)
        mask = np.abs(lags) <= max_lag_f
        xc = xc_full[mask]
        lags_m = lags[mask]
        peak_idx = int(np.argmax(xc))
        lag_at_max_s = float(lags_m[peak_idx]) / fps
        synchrony_index = float(xc[peak_idx])

        key = f"{int(a)}-{int(b)}"
        results[key] = {
            "track_a": int(a),
            "track_b": int(b),
            "velocity_cross_correlation": float(r),
            "lag_at_max_s": lag_at_max_s,
            "synchrony_index": synchrony_index,
        }

    if results:
        num_keys = ["velocity_cross_correlation", "lag_at_max_s", "synchrony_index"]
        results["summary"] = {
            k: float(np.nanmean([v[k] for v in results.values()
                                  if isinstance(v, dict) and k in v]))
            for k in num_keys
        }
    else:
        results["summary"] = {}

    return results


def plot_dyadic_synchrony(
    result: dict,
    figsize: tuple = (10, 4),
) -> plt.Figure:
    """Bar charts for synchrony metrics per dyad."""
    dyad_keys = [k for k in result if k != "summary" and isinstance(result[k], dict)]
    if not dyad_keys:
        fig, ax = plt.subplots()
        ax.text(0.5, 0.5, "No dyad data", ha="center")
        return fig

    fig, axes = plt.subplots(1, 2, figsize=figsize)
    names = dyad_keys

    for ax, metric, label in [
        (axes[0], "velocity_cross_correlation", "Velocity cross-correlation (r)"),
        (axes[1], "synchrony_index", "Synchrony index (max xcorr)"),
    ]:
        vals = [result[k].get(metric, float("nan")) for k in dyad_keys]
        ax.bar(names, vals, color=[f"C{i}" for i in range(len(dyad_keys))])
        ax.set_title(label, fontsize=9)
        ax.axhline(0, color="k", lw=0.5)
        ax.tick_params(axis="x", labelsize=7)

    fig.tight_layout()
    return fig


# ── NOTEBOOK BLOCK ────────────────────────────────────────────────────────────
# The code below uses injected notebook variables: tracks, node_names, FPS, track_names

import numpy as np  # noqa: F811
import pandas as pd  # noqa: F811
import matplotlib.pyplot as plt  # noqa: F811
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

# ── NOTEBOOK BLOCK ───────────────────────────────────────────────────────────
# The body below runs only when this file is injected into a generated
# notebook, where the managed setup cell has already defined `tracks` (and friends).
# The globals() guard keeps the module importable as a plain API
# (`from sleap_pipeline.reference.dyadic_synchrony import ...`) — without it, import
# raises NameError and every callable in this file becomes unreachable.
_IN_NOTEBOOK = "tracks" in globals()
if _IN_NOTEBOOK and tracks is not None:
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
elif _IN_NOTEBOOK:
    print("tracks is None.")
