# TITLE: Rotarod tracking
# SCOPE: per_video
# ORDER: 180
# DESCRIPTION: Sustained detection-loss candidates and position stability.
"""Detection loss identifies candidate falls for review against video."""
import numpy as np
import matplotlib.pyplot as plt


def compute_rotarod(perframe_df, fps=25.0, fall_nan_threshold=0.5,
                     window_sec=1.0, position_scale_px=20.0, movement_ds=None):
    """Return the onset of the first full window exceeding missingness cutoff.

    Tracks must contain a visible sample before a fall candidate. Frame gaps
    count as missing. latency_to_fall_s is NaN when no candidate is found.
    coherence_score = 1 / (1 + median rolling radial spread / position_scale_px).
    Filled tracks require position_source to recover detection loss.
    """
    if fps <= 0 or window_sec <= 0 or position_scale_px <= 0:
        raise ValueError("fps, window_sec and position_scale_px must be positive")
    if not 0 <= fall_nan_threshold <= 1:
        raise ValueError("fall_nan_threshold must be between zero and one")
    results = {}
    window = max(1, int(round(window_sec * fps)))
    for tid, sub in perframe_df.groupby("track_id"):
        sub = sub.sort_values("frame").set_index("frame")
        if sub.index.has_duplicates:
            raise ValueError("Duplicate frame for track")
        sub = sub.reindex(range(int(sub.index.min()), int(sub.index.max()) + 1))
        xcol, ycol = ("x_px", "y_px") if "x_px" in sub else ("x", "y")
        visible = sub[[xcol, ycol]].notna().all(axis=1)
        if "position_source" in sub:
            visible &= sub["position_source"].eq(1)
        loss = (~visible).rolling(window, min_periods=window).mean()
        eligible = visible.cumsum().shift(window, fill_value=0).gt(0)
        hits = np.flatnonzero((loss > fall_nan_threshold) & eligible)
        latency = float((hits[0] - window + 1) / fps) if len(hits) else float("nan")
        xy = sub[[xcol, ycol]].where(visible)
        variance = xy.rolling(window, min_periods=window).var(ddof=0).sum(axis=1, min_count=2)
        spread = np.sqrt(variance.dropna())
        coherence = float(1 / (1 + spread.median() / position_scale_px)) if len(spread) else float("nan")
        results[tid] = dict(latency_to_fall_s=latency, fall_candidate=bool(len(hits)),
                            coherence_score=coherence, observed_fraction=float(visible.mean()))
    results["summary"] = {"n_tracks": len(results)}
    return results


def plot_rotarod(result, track_names=None, figsize=(8, 4)):
    rows = [(k, v) for k, v in result.items() if k != "summary"]
    fig, ax = plt.subplots(figsize=figsize)
    ax.bar([track_names[i] if track_names else str(k) for i, (k, _) in enumerate(rows)],
           [v["latency_to_fall_s"] for _, v in rows])
    ax.set(ylabel="Candidate fall onset (s)", xlabel="Animal")
    return fig


# ── NOTEBOOK BLOCK ──
# result = compute_rotarod(perframe, fps=FPS)
# fig = plot_rotarod(result, track_names=track_names)
