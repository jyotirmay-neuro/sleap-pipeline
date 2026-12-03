# TITLE: Novel Object Recognition (NOR) — Discrimination Index
# SCOPE: per_video
# ORDER: 80
# DESCRIPTION: D1 (absolute), D2 (discrimination index), preference index. Requires two object zones defined in Step 1.
# CITATIONS:
#   Ennaceur & Delacour (1988) Behavioural Brain Research 31:47-59 — original NOR paradigm
#   Antunes & Biala (2012) Cognitive Processing 13:93-110 — comprehensive review of DI variants
#   Leger et al (2013) J Neuroscience Methods 216:74-80 — standardization of NOR metrics

"""Novel Object Recognition — callable analysis API + notebook block.

Callable API::

    from sleap_pipeline.reference.novel_object_recognition import compute_nor, plot_nor

    result = compute_nor(perframe_df=perframe, fps=fps)
    fig = plot_nor(result, track_names=track_names)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def compute_nor(
    perframe_df: pd.DataFrame,
    fps: float = 25.0,
    novel_zone: str = "novel_object",
    familiar_zone: str = "familiar_object",
    novel_keyword: str = "novel",
    familiar_keyword: str = "familiar",
    accustomisation_sec: float = 0.0,
    movement_ds=None,
) -> dict:
    """Novel Object Recognition: D1, D2, preference index.

    Zone matching: first checks for exact zone name, then keyword match in 'zone' column.
    Also checks for interacting_* columns (Step 5 object proximity metrics).

    D2 > 0 -> preference for novel (memory intact)
    D2 ~ 0 -> chance level (memory impaired)
    Standard threshold: D2 > 0.2 = intact recognition memory.
    """
    accu_frames = int(accustomisation_sec * fps)
    df = perframe_df[perframe_df["frame"] >= accu_frames].copy()

    results = {}
    for tid in df["track_id"].unique():
        sub = df[df["track_id"] == tid].sort_values("frame")
        n = len(sub)

        t_novel = t_familiar = float("nan")

        # Check interacting_* columns first
        if any(c.startswith("interacting_") for c in sub.columns):
            novel_col = next(
                (c for c in sub.columns
                 if c.startswith("interacting_") and novel_keyword.lower() in c.lower()),
                None
            )
            familiar_col = next(
                (c for c in sub.columns
                 if c.startswith("interacting_") and familiar_keyword.lower() in c.lower()),
                None
            )
            if novel_col:
                t_novel = float(sub[novel_col].sum()) / fps
            if familiar_col:
                t_familiar = float(sub[familiar_col].sum()) / fps

        # Fall back to zone column
        if np.isnan(t_novel) and "zone" in sub.columns:
            in_novel = (sub["zone"] == novel_zone) | sub["zone"].str.contains(novel_keyword, case=False, na=False)
            in_familiar = (sub["zone"] == familiar_zone) | sub["zone"].str.contains(familiar_keyword, case=False, na=False)
            t_novel = float(in_novel.sum()) / fps
            t_familiar = float(in_familiar.sum()) / fps

        total = t_novel + t_familiar if not (np.isnan(t_novel) or np.isnan(t_familiar)) else float("nan")
        D1 = t_novel - t_familiar if not np.isnan(total) else float("nan")
        D2 = D1 / total if (not np.isnan(total) and total > 0) else float("nan")
        PI = t_novel / total if (not np.isnan(total) and total > 0) else float("nan")

        results[int(tid)] = {
            "t_novel_s": t_novel if not np.isnan(t_novel) else float("nan"),
            "t_familiar_s": t_familiar if not np.isnan(t_familiar) else float("nan"),
            "total_exploration_s": total,
            "D1_s": D1,
            "D2_discrimination_index": D2,
            "preference_index": PI,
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


def plot_nor(
    result: dict,
    track_names: list | None = None,
    figsize: tuple = (12, 4),
) -> plt.Figure:
    """Bar charts for NOR metrics per track."""
    track_ids = [k for k in result if k != "summary"]
    if not track_ids:
        fig, ax = plt.subplots()
        ax.text(0.5, 0.5, "No data", ha="center")
        return fig

    names = track_names[:len(track_ids)] if track_names else [f"Track {t}" for t in track_ids]
    fig, axes = plt.subplots(1, 3, figsize=figsize)

    t_novel = [result[t].get("t_novel_s", float("nan")) for t in track_ids]
    t_fam = [result[t].get("t_familiar_s", float("nan")) for t in track_ids]
    x = np.arange(len(names))
    w = 0.35
    axes[0].bar(x - w / 2, t_novel, w, label="Novel", color="C0")
    axes[0].bar(x + w / 2, t_fam, w, label="Familiar", color="C1")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names, fontsize=7)
    axes[0].set_title("Exploration time (s)", fontsize=9)
    axes[0].legend(fontsize=8)

    d2 = [result[t].get("D2_discrimination_index", float("nan")) for t in track_ids]
    axes[1].bar(names, d2, color=[f"C{i}" for i in range(len(track_ids))])
    axes[1].axhline(0, color="k", lw=0.8)
    axes[1].axhline(0.2, color="g", ls="--", lw=1, label="D2=0.2")
    axes[1].set_ylim(-1, 1)
    axes[1].set_title("D2 Discrimination Index", fontsize=9)
    axes[1].legend(fontsize=8)
    axes[1].tick_params(axis="x", labelsize=7)

    pi = [result[t].get("preference_index", float("nan")) for t in track_ids]
    axes[2].bar(names, pi, color=[f"C{i}" for i in range(len(track_ids))])
    axes[2].axhline(0.5, color="k", ls="--", lw=1)
    axes[2].set_ylim(0, 1)
    axes[2].set_title("Preference Index", fontsize=9)
    axes[2].tick_params(axis="x", labelsize=7)

    fig.tight_layout()
    return fig


# ── NOTEBOOK BLOCK ────────────────────────────────────────────────────────────
# The code below uses injected notebook variables: perframe, FPS, track_names

import numpy as np  # noqa: F811
import pandas as pd  # noqa: F811
import matplotlib.pyplot as plt  # noqa: F811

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

# ── NOTEBOOK BLOCK ───────────────────────────────────────────────────────────
# The body below runs only when this file is injected into a generated
# notebook, where the managed setup cell has already defined `perframe` (and friends).
# The globals() guard keeps the module importable as a plain API
# (`from sleap_pipeline.reference.novel_object_recognition import ...`) — without it, import
# raises NameError and every callable in this file becomes unreachable.
_IN_NOTEBOOK = "perframe" in globals()
if _IN_NOTEBOOK and not perframe.empty:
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
elif _IN_NOTEBOOK:
    print("perframe is empty.")
