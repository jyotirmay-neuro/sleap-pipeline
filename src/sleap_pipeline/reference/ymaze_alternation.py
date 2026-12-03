# TITLE: Y-Maze Spontaneous Alternation
# SCOPE: per_video
# ORDER: 90
# DESCRIPTION: Spontaneous alternation %, arm entries per arm, entry sequence. Requires 3 arm zones in Step 1.
# CITATIONS:
#   Hughes (1965) Science 148:1756-1758 — original spontaneous alternation description
#   Deacon & Rawlins (2006) Nature Protocols 1:7-12 — Y-maze methodology
#   Bertaina-Anglade et al (2006) Behavioural Brain Research 167:261-268 — sensitivity of Y-maze

"""Y-Maze Spontaneous Alternation — callable analysis API + notebook block.

Callable API::

    from sleap_pipeline.reference.ymaze_alternation import compute_ymaze, plot_ymaze

    result = compute_ymaze(perframe_df=perframe, fps=fps)
    fig = plot_ymaze(result, track_names=track_names)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from itertools import groupby


def _get_arm_sequence(sub, arm_zones):
    """Extract arm visit sequence (run-length encoded)."""
    if "zone" not in sub.columns:
        return []
    in_arm = sub[sub["zone"].isin(arm_zones)].copy()
    if in_arm.empty:
        return []
    sequence = []
    for arm, group in groupby(in_arm.sort_values("frame")["zone"]):
        sequence.append(arm)
    return sequence


def _spontaneous_alternation(sequence):
    """Compute spontaneous alternation % from arm entry sequence."""
    if len(sequence) < 3:
        return float("nan"), 0, len(sequence)
    n_entries = len(sequence)
    alternations = 0
    for i in range(len(sequence) - 2):
        triplet = set(sequence[i:i + 3])
        if len(triplet) == 3:
            alternations += 1
    pct = 100.0 * alternations / (n_entries - 2) if n_entries > 2 else float("nan")
    return pct, alternations, n_entries


def compute_ymaze(
    perframe_df: pd.DataFrame,
    fps: float = 25.0,
    arm_zones: list | None = None,
    arm_keyword: str = "arm",
    accustomisation_sec: float = 0.0,
    movement_ds=None,
) -> dict:
    """Y-Maze spontaneous alternation metrics.

    Alternation% = (actual_alternations / (total_arm_entries - 2)) * 100
    Chance level = 44.4% (random entry, 3 arms)
    Normal range: 60-70% (mice), 65-75% (rats)

    Low alternation% -> spatial working memory impairment.
    """
    accu_frames = int(accustomisation_sec * fps)
    df = perframe_df[perframe_df["frame"] >= accu_frames].copy()

    # Auto-detect arm zones if not provided
    if arm_zones is None and "zone" in df.columns:
        all_zones = df["zone"].unique()
        arm_zones = [z for z in all_zones if arm_keyword.lower() in str(z).lower()]

    if not arm_zones:
        arm_zones = ["arm_a", "arm_b", "arm_c"]  # default names

    results = {}
    for tid in df["track_id"].unique():
        sub = df[df["track_id"] == tid].sort_values("frame")
        seq = _get_arm_sequence(sub, arm_zones)
        alt_pct, n_alt, n_entries = _spontaneous_alternation(seq)
        arm_counts = {arm: seq.count(arm) for arm in arm_zones}
        total_entries = n_entries

        # Arm preference index: max arm fraction vs uniform (1/n_arms)
        n_arms = len(arm_zones)
        if total_entries > 0:
            fracs = [arm_counts.get(arm, 0) / total_entries for arm in arm_zones]
            arm_preference_index = float(max(fracs)) - (1.0 / n_arms)
        else:
            arm_preference_index = float("nan")

        results[int(tid)] = {
            "spontaneous_alternation_pct": alt_pct,
            "arm_entries_total": total_entries,
            "alternation_count": n_alt,
            "arm_preference_index": arm_preference_index,
        }
        # Add per-arm counts
        for arm in arm_zones:
            results[int(tid)][f"entries_{arm}"] = arm_counts.get(arm, 0)

    if results:
        num_keys = ["spontaneous_alternation_pct", "arm_entries_total",
                    "alternation_count", "arm_preference_index"]
        results["summary"] = {
            k: float(np.nanmean([v[k] for v in results.values()
                                  if isinstance(v, dict) and k in v]))
            for k in num_keys
        }
    else:
        results["summary"] = {}

    return results


def plot_ymaze(
    result: dict,
    track_names: list | None = None,
    figsize: tuple = (10, 4),
) -> plt.Figure:
    """Bar charts for Y-maze metrics per track."""
    track_ids = [k for k in result if k != "summary"]
    if not track_ids:
        fig, ax = plt.subplots()
        ax.text(0.5, 0.5, "No data", ha="center")
        return fig

    names = track_names[:len(track_ids)] if track_names else [f"Track {t}" for t in track_ids]
    fig, axes = plt.subplots(1, 2, figsize=figsize)

    alt_pcts = [result[t].get("spontaneous_alternation_pct", float("nan")) for t in track_ids]
    axes[0].bar(names, alt_pcts, color=[f"C{i}" for i in range(len(track_ids))])
    axes[0].axhline(44.4, color="r", ls="--", lw=1.5, label="Chance (44.4%)")
    axes[0].axhline(65.0, color="g", ls="--", lw=1.0, label="Normal (~65%)")
    axes[0].set_ylim(0, 100)
    axes[0].set_title("Spontaneous Alternation (%)", fontsize=9)
    axes[0].legend(fontsize=8)
    axes[0].tick_params(axis="x", labelsize=7)

    entries = [result[t].get("arm_entries_total", 0) for t in track_ids]
    axes[1].bar(names, entries, color=[f"C{i}" for i in range(len(track_ids))])
    axes[1].set_title("Total arm entries", fontsize=9)
    axes[1].tick_params(axis="x", labelsize=7)

    fig.tight_layout()
    return fig


# ── NOTEBOOK BLOCK ────────────────────────────────────────────────────────────
# The code below uses injected notebook variables: perframe, FPS, track_names

import numpy as np  # noqa: F811
import pandas as pd  # noqa: F811
import matplotlib.pyplot as plt  # noqa: F811
from itertools import groupby  # noqa: F811

# ── Adjust arm zone names from Step 1 ────────────────────────────────────────
ARM_ZONES = ["arm_a", "arm_b", "arm_c"]   # names of the 3 arms in analysis_config
# Alternative: auto-detect zones that look like arms
# ARM_ZONES = None  # set to None to auto-detect zones containing "arm"

# ``_get_arm_sequence`` is defined once, above, alongside the callable API.
# The notebook block used to redefine it here; because module-level defs are
# evaluated in order, that later copy won and silently stripped the
# "no zone column" guard from the public compute_ymaze() path.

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

# ── NOTEBOOK BLOCK ───────────────────────────────────────────────────────────
# The body below runs only when this file is injected into a generated
# notebook, where the managed setup cell has already defined `perframe` (and friends).
# The globals() guard keeps the module importable as a plain API
# (`from sleap_pipeline.reference.ymaze_alternation import ...`) — without it, import
# raises NameError and every callable in this file becomes unreachable.
_IN_NOTEBOOK = "perframe" in globals()
if _IN_NOTEBOOK and not perframe.empty and "zone" in perframe.columns:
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
elif _IN_NOTEBOOK:
    print("perframe is empty or no zone column.")
