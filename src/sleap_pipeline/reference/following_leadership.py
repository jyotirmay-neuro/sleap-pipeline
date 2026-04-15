# TITLE: Following Behavior & Leadership Index
# SCOPE: multi_animal
# ORDER: 120
# DESCRIPTION: Lagged cross-correlation of speed series identifies which animal leads movement. Initiation-based leadership score.
# CITATIONS:
#   Sueur et al (2011) PLOS ONE 6:e21817 — collective movement leadership
#   Reebs (2000) Animal Behaviour 60:777-785 — leadership in group movements
#   Mettke-Hofmann (2014) Animal Cognition — spatial leadership review
#   Long et al (2022) Geographical Analysis — wildlifeDI framework

"""
Leadership / following analysis for dyadic or group-housed animals.

Method 1 — Lagged cross-correlation of speed:
  Compute cross-correlation of smooth speed series of animals A and B.
  Peak lag τ*:
    τ* < 0 → A leads B (A moves first, B follows with delay |τ*|)
    τ* > 0 → B leads A
    τ* = 0 → synchronous

Method 2 — Initiation-based leadership:
  Detect movement initiation events (rest→active transitions per animal).
  For each joint movement initiated by either animal, identify who moved first.
  Leadership score = fraction of initiations where A moved before B.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import correlate
from scipy.ndimage import uniform_filter1d

KEYPOINT   = "thorax"
SMOOTH_SEC = 1.0    # smoothing window for speed series (seconds)
MAX_LAG_SEC = 5.0   # maximum cross-correlation lag to consider
REST_SPEED_PX_S = 5.0   # px/s — below this = resting
MIN_REST_SEC    = 2.0   # minimum resting duration before an initiation counts
ACTIVE_SPEED_PX_S = 10.0 # px/s — above this = active movement

def _smooth_speed(tracks, node_names, t, fps, keypoint=KEYPOINT, smooth_sec=SMOOTH_SEC):
    ki = node_names.index(keypoint) if keypoint in node_names else 0
    xy = tracks[:, t, ki, :]
    x = xy[:, 0].copy(); y = xy[:, 1].copy()
    valid = ~np.isnan(x)
    if valid.sum() < 20:
        return None
    x = np.interp(np.arange(len(x)), np.where(valid)[0], x[valid])
    y = np.interp(np.arange(len(y)), np.where(valid)[0], y[valid])
    vx = np.diff(x) * fps; vy = np.diff(y) * fps
    speed = np.sqrt(vx**2 + vy**2)
    w = max(1, int(smooth_sec * fps))
    return uniform_filter1d(speed, size=w)

def _lagged_xcorr(s1, s2, max_lag_frames):
    s1n = (s1 - s1.mean()) / (s1.std() + 1e-12)
    s2n = (s2 - s2.mean()) / (s2.std() + 1e-12)
    corr = correlate(s1n, s2n, mode="full") / len(s1n)
    n = len(s1n) - 1
    lags = np.arange(-n, n + 1)
    mask = np.abs(lags) <= max_lag_frames
    return lags[mask], corr[mask]

def _leadership_from_initiations(speed_a, speed_b, fps, rest_thresh,
                                  active_thresh, min_rest_sec):
    """Return (score_a, n_joint_events) where score_a = fraction A leads."""
    min_rest_f = int(min_rest_sec * fps)
    def initiations(speed):
        is_rest = speed < rest_thresh
        idx = []
        i = 0
        while i < len(is_rest):
            if is_rest[i]:
                j = i
                while j < len(is_rest) and is_rest[j]:
                    j += 1
                if j - i >= min_rest_f and j < len(speed):
                    if speed[j] > active_thresh:
                        idx.append(j)
                i = j
            else:
                i += 1
        return set(idx)
    init_a = initiations(speed_a)
    init_b = initiations(speed_b)
    window = int(2.0 * fps)
    a_leads = b_leads = 0
    used_b = set()
    for ia in sorted(init_a):
        close_b = [ib for ib in init_b if abs(ib - ia) <= window and ib not in used_b]
        if close_b:
            closest = min(close_b, key=lambda ib: abs(ib - ia))
            if ia <= closest:
                a_leads += 1
            else:
                b_leads += 1
            used_b.add(closest)
    n = a_leads + b_leads
    score_a = a_leads / n if n > 0 else np.nan
    return score_a, n

if tracks is not None:
    n_tracks = tracks.shape[1]
    max_lag_f = int(MAX_LAG_SEC * FPS)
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
        fig, axes = plt.subplots(len(pairs), 1,
                                 figsize=(12, 4 * max(len(pairs), 1)), squeeze=False)
        results = []
        for idx, (a, b) in enumerate(pairs):
            sa, sb = speeds[a], speeds[b]
            lags, xc = _lagged_xcorr(sa, sb, max_lag_f)
            peak_lag_f = lags[np.argmax(xc)]
            peak_lag_s = peak_lag_f / FPS
            peak_corr  = float(np.max(xc))
            la = track_names[a] if a < len(track_names) else f"track_{a}"
            lb = track_names[b] if b < len(track_names) else f"track_{b}"
            score_a, n_events = _leadership_from_initiations(
                sa, sb, FPS, REST_SPEED_PX_S, ACTIVE_SPEED_PX_S, MIN_REST_SEC)
            results.append({
                "dyad": f"{la}↔{lb}",
                "peak_lag_s": round(peak_lag_s, 2),
                "peak_xcorr": round(peak_corr, 3),
                "leader": la if peak_lag_s < 0 else (lb if peak_lag_s > 0 else "synchronous"),
                "leader_lag_abs_s": round(abs(peak_lag_s), 2),
                "initiation_score_A": round(score_a, 3) if not np.isnan(score_a) else np.nan,
                "n_joint_initiations": n_events,
                "note": f"{la} leads by {abs(peak_lag_s):.2f}s" if peak_lag_s < 0
                        else f"{lb} leads by {abs(peak_lag_s):.2f}s" if peak_lag_s > 0
                        else "synchronous",
            })
            ax = axes[idx, 0]
            ax.plot(lags / FPS, xc, lw=1.5)
            ax.axvline(peak_lag_s, color="r", ls="--", lw=1.5,
                       label=f"peak lag={peak_lag_s:.2f}s")
            ax.axvline(0, color="k", lw=0.8, ls=":")
            ax.set_xlabel("Lag τ (s)  [negative: A leads B]")
            ax.set_ylabel("Cross-correlation")
            ax.set_title(f"{la} ↔ {lb}   peak={peak_corr:.3f}  lag={peak_lag_s:.2f}s")
            ax.legend(fontsize=9)
        plt.suptitle("Speed Cross-Correlation (Leadership)", fontweight="bold")
        plt.tight_layout(); plt.show()

        df_lead = pd.DataFrame(results).set_index("dyad")
        print("\nLeadership summary:")
        print(df_lead.to_string())
        print("\nNote: negative peak_lag_s → animal A leads. initiation_score_A > 0.5 → A initiates more.")
else:
    print("tracks is None.")
