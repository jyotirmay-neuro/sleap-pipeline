# TITLE: Y-Maze Spontaneous Alternation
# SCOPE: per_video
# ORDER: 90
# DESCRIPTION: Spontaneous alternation %, arm entries per arm, entry sequence. Requires 3 arm zones in Step 1.
# CITATIONS:
#   Hughes (1965) Science 148:1756-1758 — original spontaneous alternation description
#   Deacon & Rawlins (2006) Nature Protocols 1:7-12 — Y-maze methodology
#   Bertaina-Anglade et al (2006) Behavioural Brain Research 167:261-268 — sensitivity of Y-maze

"""
Y-Maze Spontaneous Alternation.

Requires 3 arm zones defined in Step 1 ROI (e.g., "arm_a", "arm_b", "arm_c").
Alternation: any consecutive 3-entry sequence visits all 3 different arms.

Formula:
  alternation% = (actual_alternations / (total_arm_entries - 2)) × 100
  Chance level = 44.4% (for 3 arms, random entry)
  Normal range:  60–70% (mice), 65–75% (rats)

Low alternation% → spatial working memory impairment.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from itertools import groupby

# ── Adjust arm zone names from Step 1 ────────────────────────────────────────
ARM_ZONES = ["arm_a", "arm_b", "arm_c"]   # names of the 3 arms in analysis_config
# Alternative: auto-detect zones that look like arms
# ARM_ZONES = None  # set to None to auto-detect zones containing "arm"

def _get_arm_sequence(sub, arm_zones):
    """Extract arm visit sequence (only arm-entry events, ignoring non-arm frames)."""
    in_arm = sub[sub["zone"].isin(arm_zones)].copy()
    if in_arm.empty:
        return []
    # Run-length encode: consecutive frames in same arm = 1 entry
    sequence = []
    for arm, group in groupby(in_arm.sort_values("frame")["zone"]):
        sequence.append(arm)
    return sequence

def spontaneous_alternation(sequence):
    """Compute spontaneous alternation % from arm entry sequence."""
    if len(sequence) < 3:
        return np.nan, 0, 0
    n_entries = len(sequence)
    alternations = 0
    for i in range(len(sequence) - 2):
        triplet = set(sequence[i:i+3])
        if len(triplet) == 3:  # all 3 different arms
            alternations += 1
    pct = 100.0 * alternations / (n_entries - 2) if n_entries > 2 else np.nan
    return pct, alternations, n_entries

if not perframe.empty and "zone" in perframe.columns:
    # Auto-detect arm zones if not set
    if ARM_ZONES is None:
        all_zones = perframe["zone"].unique()
        ARM_ZONES = [z for z in all_zones if "arm" in str(z).lower()]
        print(f"Auto-detected arm zones: {ARM_ZONES}")
    else:
        detected = [z for z in ARM_ZONES if z in perframe["zone"].unique()]
        missing = [z for z in ARM_ZONES if z not in perframe["zone"].unique()]
        if missing:
            print(f"Warning: arm zones not found in data: {missing}")
            print(f"Available zones: {list(perframe['zone'].unique())}")
            ARM_ZONES = detected

    if len(ARM_ZONES) < 3:
        print(f"Need 3 arm zones; found {len(ARM_ZONES)}: {ARM_ZONES}")
        print("Set ARM_ZONES at top of cell to match your Step 1 zone names.")
    else:
        results = []
        for tid in perframe["track_id"].unique():
            sub = perframe[perframe["track_id"] == tid].sort_values("frame")
            label = track_names[tid] if tid < len(track_names) else f"track_{int(tid)}"
            seq = _get_arm_sequence(sub, ARM_ZONES)
            alt_pct, n_alt, n_entries = spontaneous_alternation(seq)
            arm_counts = {arm: seq.count(arm) for arm in ARM_ZONES}
            row = {"track": label,
                   "total_arm_entries": n_entries,
                   "alternations": n_alt,
                   "alternation_pct": round(alt_pct, 1) if not np.isnan(alt_pct) else np.nan,
                   "entry_sequence_len": len(seq)}
            for arm in ARM_ZONES:
                row[f"entries_{arm}"] = arm_counts.get(arm, 0)
            results.append(row)
        df_ymaze = pd.DataFrame(results).set_index("track")
        display(df_ymaze)

        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        # Alternation %
        vals = df_ymaze["alternation_pct"].dropna()
        axes[0].bar(vals.index, vals.values, alpha=0.8, color="steelblue")
        axes[0].axhline(44.4, color="r", ls="--", lw=1.5, label="Chance (44.4%)")
        axes[0].axhline(65.0, color="g", ls="--", lw=1.0, label="Normal (~65%)")
        axes[0].set_ylim(0, 100)
        axes[0].set_title("Spontaneous Alternation (%)")
        axes[0].set_xlabel("Track"); axes[0].legend(fontsize=9)
        axes[0].tick_params(axis="x", rotation=30)
        # Arm entries breakdown
        arm_cols = [c for c in df_ymaze.columns if c.startswith("entries_")]
        if arm_cols:
            df_ymaze[arm_cols].plot(kind="bar", ax=axes[1], alpha=0.8)
            axes[1].set_title("Arm Entries per Arm")
            axes[1].set_xlabel("Track"); axes[1].tick_params(axis="x", rotation=30)
        plt.suptitle("Y-Maze Spontaneous Alternation", fontweight="bold")
        plt.tight_layout(); plt.show()
else:
    print("perframe is empty or no zone column.")
