# TITLE: Elevated Plus Maze (EPM) Metrics
# SCOPE: per_video
# ORDER: 60
# DESCRIPTION: Open/closed arm time %, entry counts, composite anxiety index. Requires 4 arm zones + center zone in Step 1.
# CITATIONS:
#   Pellow et al (1985) J Neuroscience Methods 14:149-167 — EPM design & validation
#   Walf & Frye (2007) Nature Protocols 2:322-328 — EPM methodology review
#   Lister (1987) Psychopharmacology 92:180-185 — EPM anxiety index

"""
Elevated Plus Maze analysis.

Zone naming convention (set in Step 1 napari ROI):
  open_left, open_right   → open arms (or any name containing "open")
  closed_top, closed_bot  → closed arms (or any name containing "closed")
  center                  → center platform

Composite anxiety index (Lister 1987):
  anxiety_index = 1 - 0.5 * (OAT% / 100 + OAE%)
  Range [0, 1]:  higher = more anxious

Standard norms (naive mice, 5-min session):
  open arm time:  ~10-20% (low anxiety), <5% (high anxiety)
  total entries:  ~20-30 entries
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ── Adjust to match your zone names from Step 1 ──────────────────────────────
OPEN_ARM_KEYWORD   = "open"    # zones with this word = open arms
CLOSED_ARM_KEYWORD = "closed"  # zones with this word = closed arms
CENTER_ZONE        = "center"

def _classify_zone(zone_name):
    z = str(zone_name).lower()
    if OPEN_ARM_KEYWORD in z:
        return "open"
    if CLOSED_ARM_KEYWORD in z:
        return "closed"
    if CENTER_ZONE in z:
        return "center"
    return "other"

if not perframe.empty and "zone" in perframe.columns:
    perframe = perframe.copy()
    perframe["arm_class"] = perframe["zone"].map(_classify_zone)
    results = []
    for tid in perframe["track_id"].unique():
        sub = perframe[perframe["track_id"] == tid].sort_values("frame")
        n = max(len(sub), 1)
        label = track_names[tid] if tid < len(track_names) else f"track_{int(tid)}"
        in_open   = sub["arm_class"] == "open"
        in_closed = sub["arm_class"] == "closed"
        in_arm    = in_open | in_closed
        open_frames   = in_open.sum()
        closed_frames = in_closed.sum()
        arm_frames    = in_arm.sum()
        open_time_pct   = 100.0 * open_frames / max(arm_frames, 1)
        closed_time_pct = 100.0 * closed_frames / max(arm_frames, 1)
        open_entries   = int((np.diff(in_open.values.astype(int))   == 1).sum())
        closed_entries = int((np.diff(in_closed.values.astype(int)) == 1).sum())
        total_entries  = open_entries + closed_entries
        open_entry_pct = 100.0 * open_entries / max(total_entries, 1)
        # Composite anxiety index (Lister 1987)
        anxiety_index = 1.0 - 0.5 * (open_time_pct / 100.0 + open_entry_pct / 100.0)
        results.append({
            "track": label,
            "open_arm_time_pct":   round(open_time_pct, 1),
            "closed_arm_time_pct": round(closed_time_pct, 1),
            "open_arm_entries":    open_entries,
            "closed_arm_entries":  closed_entries,
            "total_arm_entries":   total_entries,
            "open_entry_pct":      round(open_entry_pct, 1),
            "anxiety_index":       round(anxiety_index, 3),
        })
    df_epm = pd.DataFrame(results).set_index("track")
    display(df_epm)

    # Grouped bar chart
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    df_epm[["open_arm_time_pct", "closed_arm_time_pct"]].plot(
        kind="bar", ax=axes[0], color=["#e74c3c", "#3498db"], alpha=0.8)
    axes[0].set_title("Arm Time (%)"); axes[0].set_xlabel("Track")
    axes[0].tick_params(axis="x", rotation=30)
    df_epm[["open_arm_entries", "closed_arm_entries"]].plot(
        kind="bar", ax=axes[1], color=["#e74c3c", "#3498db"], alpha=0.8)
    axes[1].set_title("Arm Entries"); axes[1].set_xlabel("Track")
    axes[1].tick_params(axis="x", rotation=30)
    df_epm[["anxiety_index"]].plot(kind="bar", ax=axes[2], color="purple", alpha=0.8)
    axes[2].set_ylim(0, 1)
    axes[2].set_title("Anxiety Index\n(Lister 1987)")
    axes[2].set_xlabel("Track")
    axes[2].tick_params(axis="x", rotation=30)
    plt.suptitle("Elevated Plus Maze Summary", fontweight="bold")
    plt.tight_layout(); plt.show()
    print("\nNote: zone keywords 'open'/'closed' set at top of cell. Adjust to match Step 1 zone names.")
else:
    print("perframe is empty or no 'zone' column. Run pipeline Steps 1 & 5 first.")
