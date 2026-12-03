# TITLE: Elevated Plus Maze (EPM) Metrics
# SCOPE: per_video
# ORDER: 60
# DESCRIPTION: Open/closed arm time %, entry counts, composite anxiety index. Requires 4 arm zones + center zone in Step 1.
# CITATIONS:
#   Pellow et al (1985) J Neuroscience Methods 14:149-167 — EPM design & validation
#   Walf & Frye (2007) Nature Protocols 2:322-328 — EPM methodology review
#   Lister (1987) Psychopharmacology 92:180-185 — EPM anxiety index

"""Elevated Plus Maze — callable analysis API + notebook block.

Callable API::

    from sleap_pipeline.reference.elevated_plus_maze import compute_epm, plot_epm

    result = compute_epm(perframe_df=perframe, fps=fps)
    fig = plot_epm(result, track_names=track_names)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def compute_epm(
    perframe_df: pd.DataFrame,
    fps: float = 25.0,
    open_arm_zone: str = "open_arm",
    closed_arm_zone: str = "closed_arm",
    center_zone: str = "center",
    open_arm_keyword: str = "open",
    closed_arm_keyword: str = "closed",
    accustomisation_sec: float = 0.0,
    movement_ds=None,
) -> dict:
    """Elevated Plus Maze metrics: open arm time %, entries, latency.

    Standard interpretation (Pellow et al. 1985 Pharmacol Biochem Behav):
      open_arm_time_pct < 20%  -> elevated anxiety
      open_arm_time_pct > 40%  -> reduced anxiety (anxiolytic effect)

    Zone classification uses keyword matching: zones whose name contains
    open_arm_keyword are classified as open, closed_arm_keyword as closed.
    """
    accu_frames = int(accustomisation_sec * fps)
    df = perframe_df[perframe_df["frame"] >= accu_frames].copy()

    def _classify(zone_name):
        z = str(zone_name).lower()
        if open_arm_keyword in z:
            return "open"
        if closed_arm_keyword in z:
            return "closed"
        if center_zone.lower() in z:
            return "center"
        return "other"

    results = {}
    for tid in df["track_id"].unique():
        sub = df[df["track_id"] == tid].sort_values("frame")
        n = len(sub)
        if "zone" not in sub.columns:
            results[int(tid)] = {
                "open_arm_time_pct": float("nan"),
                "open_arm_entries": 0,
                "latency_open_arm_s": float("nan"),
                "closed_arm_time_pct": float("nan"),
                "open_entry_pct": float("nan"),
                "anxiety_index": float("nan"),
            }
            continue

        arm_class = sub["zone"].map(_classify)
        in_open = (arm_class == "open")
        in_closed = (arm_class == "closed")
        arm_frames = int((in_open | in_closed).sum())

        open_time_pct = 100.0 * in_open.sum() / max(arm_frames, 1)
        closed_time_pct = 100.0 * in_closed.sum() / max(arm_frames, 1)
        open_entries = int((np.diff(in_open.values.astype(int)) == 1).sum())
        closed_entries = int((np.diff(in_closed.values.astype(int)) == 1).sum())
        total_entries = open_entries + closed_entries
        open_entry_pct = 100.0 * open_entries / max(total_entries, 1)
        anxiety_index = 1.0 - 0.5 * (open_time_pct / 100.0 + open_entry_pct / 100.0)

        latency_open = float(
            sub.loc[in_open, "time_sec"].iloc[0]
        ) if in_open.any() else float("nan")

        results[int(tid)] = {
            "open_arm_time_pct": float(open_time_pct),
            "open_arm_entries": open_entries,
            "latency_open_arm_s": latency_open,
            "closed_arm_time_pct": float(closed_time_pct),
            "open_entry_pct": float(open_entry_pct),
            "anxiety_index": float(anxiety_index),
        }

    if results:
        keys = list(next(iter(results.values())).keys())
        results["summary"] = {
            k: float(np.nanmean([v[k] for v in results.values()
                                  if isinstance(v, dict) and k in v]))
            for k in keys
        }
    else:
        results["summary"] = {}
    return results


def plot_epm(
    result: dict,
    track_names: list | None = None,
    figsize: tuple = (10, 4),
) -> plt.Figure:
    """Bar charts for key EPM metrics."""
    track_ids = [k for k in result if k != "summary"]
    if not track_ids:
        fig, ax = plt.subplots()
        ax.text(0.5, 0.5, "No data", ha="center")
        return fig

    names = track_names[:len(track_ids)] if track_names else [f"Track {t}" for t in track_ids]
    fig, axes = plt.subplots(1, 3, figsize=figsize)

    for ax, metric, label in [
        (axes[0], "open_arm_time_pct", "Open arm time (%)"),
        (axes[1], "open_arm_entries", "Open arm entries"),
        (axes[2], "anxiety_index", "Anxiety index (Lister 1987)"),
    ]:
        vals = [result[t].get(metric, float("nan")) for t in track_ids]
        ax.bar(names, vals, color=[f"C{i}" for i in range(len(track_ids))])
        ax.set_title(label, fontsize=9)
        ax.tick_params(axis="x", labelsize=7)

    axes[2].set_ylim(0, 1)
    fig.tight_layout()
    return fig


# ── NOTEBOOK BLOCK ────────────────────────────────────────────────────────────
# The code below uses injected notebook variables: perframe, FPS, track_names

import numpy as np  # noqa: F811
import pandas as pd  # noqa: F811
import matplotlib.pyplot as plt  # noqa: F811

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

# ── NOTEBOOK BLOCK ───────────────────────────────────────────────────────────
# The body below runs only when this file is injected into a generated
# notebook, where the managed setup cell has already defined `perframe` (and friends).
# The globals() guard keeps the module importable as a plain API
# (`from sleap_pipeline.reference.elevated_plus_maze import ...`) — without it, import
# raises NameError and every callable in this file becomes unreachable.
_IN_NOTEBOOK = "perframe" in globals()
if _IN_NOTEBOOK and not perframe.empty and "zone" in perframe.columns:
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
elif _IN_NOTEBOOK:
    print("perframe is empty or no 'zone' column. Run pipeline Steps 1 & 5 first.")
