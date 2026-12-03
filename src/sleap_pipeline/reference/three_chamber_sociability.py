# TITLE: Three-Chamber Sociability Test
# SCOPE: per_video
# ORDER: 120
# DESCRIPTION: Sociability index, social novelty index, chamber time fractions.
# CITATIONS:
#   Crawley (2004) Brain Research 1021:74-82 — three-chamber social test design
#   Yang et al (2011) Genes Brain Behav 10:157-168 — mDppa3 sociability norms

"""Three-Chamber Sociability Test — callable analysis API + notebook block.

Callable API::

    from sleap_pipeline.reference.three_chamber_sociability import (
        compute_three_chamber, plot_three_chamber
    )

    result = compute_three_chamber(perframe_df=perframe, fps=fps)
    fig = plot_three_chamber(result, track_names=track_names)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def compute_three_chamber(
    perframe_df: pd.DataFrame,
    fps: float = 25.0,
    social_chamber_zone: str = "social_chamber",
    empty_chamber_zone: str = "empty_chamber",
    novel_chamber_zone: str = "novel_chamber",
    center_chamber_zone: str = "center_chamber",
    accustomisation_sec: float = 0.0,
    movement_ds=None,
) -> dict:
    """Compute three-chamber sociability and social novelty metrics.

    Sociability index = (social - empty) / (social + empty).
      > 0 : preference for social stimulus
      < 0 : avoidance of social stimulus

    Social novelty index = (novel - familiar) / (novel + familiar).

    Returns dict keyed by track_id + "summary" key.
    """
    accu = int(accustomisation_sec * fps)
    df = perframe_df[perframe_df["frame"] >= accu].copy()
    results = {}
    for tid in df["track_id"].unique():
        sub = df[df["track_id"] == tid].sort_values("frame")
        n = len(sub)
        if "zone" not in sub.columns:
            results[int(tid)] = {
                "sociability_index": float("nan"),
                "social_novelty_index": float("nan"),
                "social_chamber_time_pct": float("nan"),
                "empty_chamber_time_pct": float("nan"),
                "novel_chamber_time_pct": float("nan"),
            }
            continue
        zone = sub["zone"]
        t_social = (zone == social_chamber_zone).sum()
        t_empty = (zone == empty_chamber_zone).sum()
        t_novel = (zone == novel_chamber_zone).sum()
        soc_idx = ((t_social - t_empty) / (t_social + t_empty)
                   if (t_social + t_empty) > 0 else float("nan"))
        nov_idx = ((t_novel - t_social) / (t_novel + t_social)
                   if (t_novel + t_social) > 0 else float("nan"))
        results[int(tid)] = {
            "sociability_index": float(soc_idx),
            "social_novelty_index": float(nov_idx),
            "social_chamber_time_pct": 100.0 * t_social / max(n, 1),
            "empty_chamber_time_pct": 100.0 * t_empty / max(n, 1),
            "novel_chamber_time_pct": 100.0 * t_novel / max(n, 1),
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


def plot_three_chamber(
    result: dict,
    track_names: list | None = None,
    figsize: tuple = (10, 4),
) -> plt.Figure:
    """Bar charts for sociability and social novelty indices per track."""
    track_ids = [k for k in result if k != "summary"]
    if not track_ids:
        fig, ax = plt.subplots()
        ax.text(0.5, 0.5, "No data", ha="center")
        return fig

    names = track_names[:len(track_ids)] if track_names else [f"T{t}" for t in track_ids]
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    for ax, m, label in [
        (axes[0], "sociability_index", "Sociability index"),
        (axes[1], "social_novelty_index", "Social novelty index"),
    ]:
        vals = [result[t].get(m, float("nan")) for t in track_ids]
        bars = ax.bar(names, vals, color=[f"C{i}" for i in range(len(track_ids))])
        ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
        ax.set_title(label, fontsize=9)
        ax.set_ylim(-1, 1)
        ax.tick_params(axis="x", labelsize=7)
    fig.tight_layout()
    return fig


# ── NOTEBOOK BLOCK ────────────────────────────────────────────────────────────
# Standard usage example — inject perframe, FPS, track_names from notebook context.
#
#   result = compute_three_chamber(
#       perframe_df=perframe,
#       fps=FPS,
#       social_chamber_zone="social_chamber",
#       empty_chamber_zone="empty_chamber",
#   )
#   fig = plot_three_chamber(result, track_names=track_names)
#   fig.savefig(output_dir / "three_chamber.png", dpi=150)
#   print(result["summary"])
