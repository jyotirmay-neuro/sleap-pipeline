# TITLE: Anxiety composite
# SCOPE: per_video
# ORDER: 190
# DESCRIPTION: Weighted standardized OFT and EPM measures with explicit reference statistics.
"""An exploratory weighted score with higher values oriented toward avoidance."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

DEFAULT_WEIGHTS = {"center_time_pct": -1.0, "open_arm_time_pct": -1.0,
                   "thigmotaxis_index": 1.0, "freeze_time_pct": 0.5}


def compute_anxiety_composite(perframe_df, fps=25.0, zones=None, weights=None,
                               reference_stats=None, movement_ds=None):
    """Combine available metrics using z scores and absolute-weight normalization.

    reference_stats maps metric names to (mean, standard_deviation), preferably
    from a prespecified reference cohort. Without it, standardize across this
    recording's animals. A single animal or a constant metric has undefined
    standardized scores. Raw component values and the reference are returned.
    """
    from sleap_pipeline.reference.open_field_test import compute_oft
    from sleap_pipeline.reference.elevated_plus_maze import compute_epm
    if fps <= 0:
        raise ValueError("fps must be positive")
    weights = dict(DEFAULT_WEIGHTS if weights is None else weights)
    if not weights or any(not np.isfinite(w) for w in weights.values()):
        raise ValueError("Supply finite metric weights")
    oft = compute_oft(perframe_df, fps=fps, zones=zones)
    epm = compute_epm(perframe_df, fps=fps)
    rows = {tid: {**row, **epm.get(tid, {})} for tid, row in oft.items() if tid != "summary"}
    table = pd.DataFrame.from_dict(rows, orient="index").reindex(columns=list(weights))
    refs = {}
    for metric in weights:
        values = table[metric].dropna()
        mean, sd = (reference_stats.get(metric, (np.nan, np.nan))
                    if reference_stats is not None else
                    (values.mean(), values.std(ddof=1)))
        if np.isfinite(sd) and sd < 0:
            raise ValueError("Reference standard deviations must be nonnegative")
        refs[metric] = (float(mean), float(sd))
    results = {}
    for tid, row in table.iterrows():
        components = {}
        for metric, weight in weights.items():
            mean, sd = refs[metric]
            if weight and np.isfinite(row[metric]) and np.isfinite(mean) and np.isfinite(sd) and sd > 0:
                components[metric] = float((row[metric] - mean) / sd)
        denominator = sum(abs(weights[m]) for m in components)
        score = (sum(weights[m] * z for m, z in components.items()) / denominator
                 if denominator else float("nan"))
        results[tid] = {"composite_z_score": float(score), "components": components,
                        "raw_metrics": row.to_dict(), "n_components": len(components)}
    results["summary"] = {"n_tracks": len(rows), "reference_stats": refs,
                           "reference_population": "supplied" if reference_stats is not None else "within_recording"}
    return results


def plot_anxiety_composite(result, track_names=None, figsize=(8, 4)):
    rows = [(k, v) for k, v in result.items() if k != "summary"]
    fig, ax = plt.subplots(figsize=figsize)
    ax.bar([track_names[i] if track_names else str(k) for i, (k, _) in enumerate(rows)],
           [v["composite_z_score"] for _, v in rows])
    ax.axhline(0, color="grey", linewidth=0.8)
    ax.set(ylabel="Weighted standardized score", xlabel="Animal")
    return fig


# â”€â”€ NOTEBOOK BLOCK â”€â”€
# result = compute_anxiety_composite(perframe, fps=FPS)
# fig = plot_anxiety_composite(result, track_names=track_names)
