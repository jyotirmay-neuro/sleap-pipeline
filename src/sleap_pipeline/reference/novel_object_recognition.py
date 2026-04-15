# TITLE: Novel Object Recognition (NOR) — Discrimination Index
# SCOPE: per_video
# ORDER: 80
# DESCRIPTION: D1 (absolute), D2 (discrimination index), preference index. Requires two object zones defined in Step 1.
# CITATIONS:
#   Ennaceur & Delacour (1988) Behavioural Brain Research 31:47-59 — original NOR paradigm
#   Antunes & Biala (2012) Cognitive Processing 13:93-110 — comprehensive review of DI variants
#   Leger et al (2013) J Neuroscience Methods 216:74-80 — standardization of NOR metrics

"""
Novel Object Recognition analysis.

Requires two object zones defined in Step 1 napari ROI, named to include
NOVEL_KEYWORD and FAMILIAR_KEYWORD (e.g., "novel_object", "familiar_object").

Key metrics:
  D1 = t_novel - t_familiar         (absolute discrimination; seconds)
  D2 = (t_novel - t_familiar) /     (discrimination index; normalised)
       (t_novel + t_familiar)
  PI  = t_novel / (t_novel + t_familiar) (preference index; range 0-1)

D2 > 0  → preference for novel (memory intact)
D2 ≈ 0  → chance (memory impaired)
D2 < 0  → perseveration on familiar
Standard cut-off: D2 > 0.2 = intact recognition memory (strain-dependent).
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ── Adjust to match your object names from Step 1 ────────────────────────────
NOVEL_KEYWORD    = "novel"
FAMILIAR_KEYWORD = "familiar"

def _exploration_time(sub, obj_keyword):
    """Sum of time frames where 'interacting_<obj>' is True."""
    col = next((c for c in sub.columns
                if c.startswith("interacting_") and obj_keyword.lower() in c.lower()), None)
    if col is None:
        # fall back to in_vicinity
        col = next((c for c in sub.columns
                    if c.startswith("in_vicinity_") and obj_keyword.lower() in c.lower()), None)
    if col is None:
        return np.nan, col
    t = float(sub[col].sum()) / FPS
    return t, col

if not perframe.empty:
    # Check available object interaction columns
    inter_cols = [c for c in perframe.columns if c.startswith("interacting_")]
    if not inter_cols:
        print("No 'interacting_*' columns found. Ensure objects are defined in Step 1 ROI selection.")
    else:
        print(f"Object interaction columns: {inter_cols}")
        results = []
        for tid in perframe["track_id"].unique():
            sub = perframe[perframe["track_id"] == tid].sort_values("frame")
            label = track_names[tid] if tid < len(track_names) else f"track_{int(tid)}"
            t_novel, col_n    = _exploration_time(sub, NOVEL_KEYWORD)
            t_familiar, col_f = _exploration_time(sub, FAMILIAR_KEYWORD)
            if np.isnan(t_novel) or np.isnan(t_familiar):
                print(f"  Track {label}: could not find novel/familiar object columns. "
                      f"Set NOVEL_KEYWORD / FAMILIAR_KEYWORD to match: {[c.split('_',2)[-1] for c in inter_cols]}")
                continue
            total_explor = t_novel + t_familiar
            D1 = t_novel - t_familiar
            D2 = D1 / total_explor if total_explor > 0 else np.nan
            PI = t_novel / total_explor if total_explor > 0 else np.nan
            results.append({
                "track": label,
                "t_novel_s": round(t_novel, 2),
                "t_familiar_s": round(t_familiar, 2),
                "total_exploration_s": round(total_explor, 2),
                "D1_s": round(D1, 2),
                "D2_discrimination_index": round(D2, 3) if not np.isnan(D2) else np.nan,
                "preference_index": round(PI, 3) if not np.isnan(PI) else np.nan,
            })
        if results:
            df_nor = pd.DataFrame(results).set_index("track")
            display(df_nor)
            # Bar chart
            fig, axes = plt.subplots(1, 3, figsize=(13, 4))
            df_nor[["t_novel_s", "t_familiar_s"]].plot(
                kind="bar", ax=axes[0], color=["#e74c3c", "#3498db"], alpha=0.8)
            axes[0].set_title("Exploration time (s)"); axes[0].tick_params(axis="x", rotation=30)
            df_nor["D2_discrimination_index"].plot(
                kind="bar", ax=axes[1], color="purple", alpha=0.8)
            axes[1].axhline(0, color="k", lw=0.8)
            axes[1].axhline(0.2, color="g", ls="--", lw=1, label="D2=0.2 threshold")
            axes[1].set_ylim(-1, 1)
            axes[1].set_title("D2 Discrimination Index\nD2>0.2 = memory intact")
            axes[1].legend(fontsize=8); axes[1].tick_params(axis="x", rotation=30)
            df_nor["preference_index"].plot(
                kind="bar", ax=axes[2], color="darkorange", alpha=0.8)
            axes[2].axhline(0.5, color="k", ls="--", lw=1, label="chance (0.5)")
            axes[2].set_ylim(0, 1)
            axes[2].set_title("Preference Index\n0.5 = no preference")
            axes[2].legend(fontsize=8); axes[2].tick_params(axis="x", rotation=30)
            plt.suptitle("Novel Object Recognition", fontweight="bold")
            plt.tight_layout(); plt.show()
else:
    print("perframe is empty.")
