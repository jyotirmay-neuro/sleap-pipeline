# TITLE: Circadian locomotion
# SCOPE: per_video
# ORDER: 170
# DESCRIPTION: Activity bins, rest bouts and fixed-period cosinor amplitude.
"""Activity summaries in recording time. Rhythm estimates require two full cycles."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def compute_circadian(perframe_df, fps=25.0, bin_size_sec=3600.0,
                      period_sec=86400.0, rest_threshold_px_s=2.0,
                      min_rest_sec=1.0, movement_ds=None):
    """Integrate finite speeds per bin. Missing samples break rest bouts.

    activity_rhythm_index is fixed-period cosinor amplitude / mean activity.
    Recording time zero defines phase zero. This descriptive fit requires at
    least two cycles and six nonempty bins.
    """
    if min(fps, bin_size_sec, period_sec, min_rest_sec) <= 0:
        raise ValueError("Time parameters and fps must be positive")
    results = {}
    for tid, sub in perframe_df.groupby("track_id"):
        sub = sub.sort_values("frame")
        frame = sub["frame"].to_numpy()
        speed = sub["velocity_px_s"].to_numpy(float)
        valid = np.isfinite(speed) & (speed >= 0)
        bins = np.floor(frame / fps / bin_size_sec).astype(int)
        distance, exposure = {}, {}
        for b in np.unique(bins):
            use = (bins == b) & valid
            distance[int(b)] = float(speed[use].sum() / fps)
            exposure[int(b)] = float(use.sum() / fps)
        count, run = 0, 0
        for i, resting in enumerate(valid & (speed < rest_threshold_px_s)):
            if i and frame[i] != frame[i-1] + 1:
                count += int(run >= min_rest_sec * fps)
                run = 0
            if resting:
                run += 1
            else:
                count += int(run >= min_rest_sec * fps)
                run = 0
        count += int(run >= min_rest_sec * fps)
        rhythm = phase = float("nan")
        keys = [b for b in distance if exposure[b] > 0]
        if len(keys) >= 6 and (frame[-1] - frame[0] + 1) / fps >= 2 * period_sec:
            angle = 2 * np.pi * (np.array(keys) + 0.5) * bin_size_sec / period_sec
            values = np.array([distance[b] / exposure[b] for b in keys])
            design = np.column_stack([np.ones(len(keys)), np.cos(angle), np.sin(angle)])
            coef = np.linalg.lstsq(design, values, rcond=None)[0]
            if coef[0] > 0:
                rhythm = float(np.hypot(coef[1], coef[2]) / coef[0])
                phase = float(np.arctan2(coef[2], coef[1]) % (2*np.pi) * period_sec / (2*np.pi))
        results[tid] = dict(distance_per_bin=distance, observed_seconds_per_bin=exposure,
                            activity_rhythm_index=rhythm, peak_phase_sec=phase,
                            rest_bout_count=count)
    results["summary"] = {"n_tracks": len(results)}
    return results


def plot_circadian(result, track_names=None, figsize=(10, 4)):
    fig, ax = plt.subplots(figsize=figsize)
    for i, (tid, row) in enumerate((k, v) for k, v in result.items() if k != "summary"):
        values = row["distance_per_bin"]
        ax.plot(list(values), list(values.values()), label=track_names[i] if track_names else str(tid))
    ax.set(xlabel="Time bin", ylabel="Distance (px)")
    if ax.lines:
        ax.legend()
    return fig


# ── NOTEBOOK BLOCK ──
# result = compute_circadian(perframe, fps=FPS)
# fig = plot_circadian(result, track_names=track_names)
