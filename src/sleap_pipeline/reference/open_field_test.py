# TITLE: Open Field Test (OFT) Standard Metrics
# SCOPE: per_video
# ORDER: 50
# DESCRIPTION: Center time %, thigmotaxis index, latency to first center entry, locomotion summary. Requires center zone defined in Step 1.
# CITATIONS:
#   Hall (1934) Journal of Comparative Psychology 18:385-403 — original OFT
#   Walsh & Cummins (1976) Psychological Bulletin 83:482-504 — locomotion norms
#   Prut & Belzung (2003) European Journal of Pharmacology 463:3-33 — comprehensive review
#   Seibenhener & Bhave (2015) Journal of Visualized Experiments 96:e52434

"""
Open Field Test standard analysis.

Requires analysis_config.json to have zones named "center" and/or "periphery"
(defined in Step 1 napari ROI selection). Thigmotaxis can also be computed
from a Shapely wall zone if arena boundary is known.

Standard interpretations:
  center_time_pct < 5%  → high anxiety (typical naive mice)
  center_time_pct > 20% → reduced anxiety (anxiolytic effect)
  thigmotaxis_index > 0.85 → marked wall-hugging
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# ── Adjust these to match your zone names from Step 1 ────────────────────────
CENTER_ZONE = "center"       # name of center zone in analysis_config
PERIPHERY_ZONE = "periphery" # name of periphery zone (or None)

if not perframe.empty:
    results = []
    for tid in perframe["track_id"].unique():
        sub = perframe[perframe["track_id"] == tid].sort_values("frame")
        n = len(sub)
        label = track_names[tid] if tid < len(track_names) else f"track_{int(tid)}"

        # Center zone metrics
        if "zone" in sub.columns:
            in_center = sub["zone"] == CENTER_ZONE
            center_frames = in_center.sum()
            center_time_pct = 100.0 * center_frames / max(n, 1)
            # Latency to first center entry
            first_center = sub.loc[in_center, "time_sec"]
            latency_center_s = float(first_center.iloc[0]) if len(first_center) else np.nan
            # Center entries (zone transitions)
            center_entries = int((np.diff(in_center.values.astype(int)) == 1).sum())
        else:
            center_time_pct = latency_center_s = center_entries = np.nan

        # Thigmotaxis (periphery zone if defined)
        if "zone" in sub.columns and PERIPHERY_ZONE:
            in_periph = sub["zone"] == PERIPHERY_ZONE
            thigmotaxis_index = float(in_periph.sum()) / max(n, 1)
        else:
            thigmotaxis_index = np.nan

        # Locomotion
        total_dist = float(sub["velocity_px_s"].sum() / FPS) if "velocity_px_s" in sub.columns else np.nan
        mean_vel = float(sub["velocity_px_s"].mean()) if "velocity_px_s" in sub.columns else np.nan
        immob_pct = 100.0 * sub["freezing"].mean() if "freezing" in sub.columns else np.nan
        session_dur = float(sub["time_sec"].max() - sub["time_sec"].min()) if n > 1 else np.nan

        results.append({
            "track": label,
            "session_duration_s": round(session_dur, 1),
            "total_distance_px": round(total_dist, 1),
            "mean_velocity_px_s": round(mean_vel, 2),
            "immobility_pct": round(immob_pct, 1),
            "center_time_pct": round(center_time_pct, 1),
            "center_entries": center_entries,
            "latency_first_center_s": round(latency_center_s, 1) if not np.isnan(latency_center_s) else np.nan,
            "thigmotaxis_index": round(thigmotaxis_index, 3),
        })

    df_oft = pd.DataFrame(results).set_index("track")
    display(df_oft)

    # Visualization
    metrics_to_plot = ["center_time_pct", "thigmotaxis_index", "mean_velocity_px_s", "immobility_pct"]
    fig, axes = plt.subplots(1, len(metrics_to_plot), figsize=(14, 4))
    labels_plot = ["Center time (%)", "Thigmotaxis index", "Mean velocity (px/s)", "Immobility (%)"]
    for ax, col, lbl in zip(axes, metrics_to_plot, labels_plot):
        vals = df_oft[col].dropna()
        if len(vals):
            ax.bar(vals.index, vals.values, alpha=0.8)
        ax.set_title(lbl)
        ax.set_xlabel("Track")
        ax.tick_params(axis="x", rotation=30)
    plt.suptitle("Open Field Test Summary", fontweight="bold")
    plt.tight_layout(); plt.show()

    print("\nNote: center_time_pct, thigmotaxis_index require zones 'center'/'periphery' from Step 1 ROI.")
else:
    print("perframe is empty.")
