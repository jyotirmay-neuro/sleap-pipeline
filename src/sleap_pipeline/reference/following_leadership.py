# TITLE: Following Behavior & Leadership Index
# SCOPE: multi_animal
# ORDER: 120
# DESCRIPTION: Lagged cross-correlation of speed series identifies which animal leads movement. Initiation-based leadership score.
# CITATIONS:
#   Sueur et al (2011) PLOS ONE 6:e21817 — collective movement leadership
#   Reebs (2000) Animal Behaviour 60:777-785 — leadership in group movements
#   Mettke-Hofmann (2014) Animal Cognition — spatial leadership review
#   Long et al (2022) Geographical Analysis — wildlifeDI framework

"""Following Behavior & Leadership — callable analysis API + notebook block.

Callable API::

    from sleap_pipeline.reference.following_leadership import compute_following, plot_following

    result = compute_following(perframe_df=perframe, fps=fps)
    fig = plot_following(result)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def compute_following(
    perframe_df: pd.DataFrame,
    fps: float = 25.0,
    smooth_sec: float = 1.0,
    max_lag_sec: float = 5.0,
    rest_speed_px_s: float = 5.0,
    active_speed_px_s: float = 10.0,
    min_rest_sec: float = 2.0,
    accustomisation_sec: float = 0.0,
    movement_ds=None,
) -> dict:
    """Leadership/following metrics for animal pairs.

    Method: lagged cross-correlation of smoothed velocity. Peak lag tau*:
      tau* < 0 -> track_a leads track_b
      tau* > 0 -> track_b leads track_a
      tau* = 0 -> synchronous

    Returns dict keyed by dyad string "tid_a-tid_b", plus "summary" key.
    """
    from scipy.ndimage import uniform_filter1d
    from scipy.signal import correlate

    accu_frames = int(accustomisation_sec * fps)
    df = perframe_df[perframe_df["frame"] >= accu_frames].copy()

    track_ids = sorted(df["track_id"].unique())
    if len(track_ids) < 2:
        return {"summary": {"leader_fraction": float("nan"),
                             "peak_lag_s": float("nan"),
                             "peak_xcorr": float("nan")}}

    smooth_frames = max(1, int(smooth_sec * fps))

    def _build_speed(sub):
        if "velocity_px_s" in sub.columns:
            v = sub["velocity_px_s"].values.astype(float)
        elif "x" in sub.columns:
            x = sub["x"].values.astype(float)
            y = sub["y"].values.astype(float)
            v = np.concatenate([[0], np.sqrt(np.diff(x) ** 2 + np.diff(y) ** 2) * fps])
        else:
            return None
        return uniform_filter1d(v, size=smooth_frames)

    speeds = {}
    for tid in track_ids:
        sub = df[df["track_id"] == tid].sort_values("frame")
        s = _build_speed(sub)
        if s is not None:
            speeds[int(tid)] = s

    pairs = [(track_ids[i], track_ids[j])
             for i in range(len(track_ids))
             for j in range(i + 1, len(track_ids))]

    max_lag_f = int(max_lag_sec * fps)
    results = {}

    for a, b in pairs:
        if int(a) not in speeds or int(b) not in speeds:
            continue
        sa = speeds[int(a)]
        sb = speeds[int(b)]
        min_len = min(len(sa), len(sb))
        sa, sb = sa[:min_len], sb[:min_len]
        if min_len < 10:
            continue

        sa_n = (sa - sa.mean()) / (sa.std() + 1e-12)
        sb_n = (sb - sb.mean()) / (sb.std() + 1e-12)
        xc_full = correlate(sa_n, sb_n, mode="full") / min_len
        n_half = min_len - 1
        lags = np.arange(-n_half, n_half + 1)
        mask = np.abs(lags) <= max_lag_f
        xc = xc_full[mask]
        lags_m = lags[mask]
        peak_idx = int(np.argmax(xc))
        peak_lag_f = lags_m[peak_idx]
        peak_lag_s = float(peak_lag_f) / fps
        peak_corr = float(xc[peak_idx])

        # Leader fraction: fraction of joint initiations where a leads
        leader_fraction = float("nan")
        min_rest_f = max(1, int(min_rest_sec * fps))

        def _initiations(speed):
            is_rest = speed < rest_speed_px_s
            idx_list = []
            i = 0
            while i < len(is_rest):
                if is_rest[i]:
                    j = i
                    while j < len(is_rest) and is_rest[j]:
                        j += 1
                    if j - i >= min_rest_f and j < len(speed):
                        if speed[j] > active_speed_px_s:
                            idx_list.append(j)
                    i = j
                else:
                    i += 1
            return set(idx_list)

        init_a = _initiations(sa)
        init_b = _initiations(sb)
        window_f = int(2.0 * fps)
        a_leads = b_leads = 0
        used_b = set()
        for ia in sorted(init_a):
            close_b = [ib for ib in init_b if abs(ib - ia) <= window_f and ib not in used_b]
            if close_b:
                closest = min(close_b, key=lambda ib: abs(ib - ia))
                if ia <= closest:
                    a_leads += 1
                else:
                    b_leads += 1
                used_b.add(closest)
        n_events = a_leads + b_leads
        if n_events > 0:
            leader_fraction = float(a_leads) / n_events

        key = f"{int(a)}-{int(b)}"
        results[key] = {
            "track_a": int(a),
            "track_b": int(b),
            "peak_lag_s": peak_lag_s,
            "peak_xcorr": peak_corr,
            "leader_fraction": leader_fraction,
            "n_joint_initiations": n_events,
        }

    if results:
        num_keys = ["peak_lag_s", "peak_xcorr", "leader_fraction"]
        results["summary"] = {
            k: float(np.nanmean([v[k] for v in results.values()
                                  if isinstance(v, dict) and k in v]))
            for k in num_keys
        }
    else:
        results["summary"] = {}

    return results


def plot_following(
    result: dict,
    figsize: tuple = (10, 4),
) -> plt.Figure:
    """Bar charts for leadership metrics per dyad."""
    dyad_keys = [k for k in result if k != "summary" and isinstance(result[k], dict)]
    if not dyad_keys:
        fig, ax = plt.subplots()
        ax.text(0.5, 0.5, "No dyad data", ha="center")
        return fig

    fig, axes = plt.subplots(1, 2, figsize=figsize)
    names = dyad_keys

    for ax, metric, label in [
        (axes[0], "peak_lag_s", "Peak lag (s) — negative: a leads"),
        (axes[1], "leader_fraction", "Leader fraction (a)"),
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

# ── NOTEBOOK BLOCK ───────────────────────────────────────────────────────────
# The body below runs only when this file is injected into a generated
# notebook, where the managed setup cell has already defined `tracks` (and friends).
# The globals() guard keeps the module importable as a plain API
# (`from sleap_pipeline.reference.following_leadership import ...`) — without it, import
# raises NameError and every callable in this file becomes unreachable.
_IN_NOTEBOOK = "tracks" in globals()
if _IN_NOTEBOOK and tracks is not None:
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
elif _IN_NOTEBOOK:
    print("tracks is None.")
