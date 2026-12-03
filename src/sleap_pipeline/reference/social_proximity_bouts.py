# TITLE: Social Proximity Bouts & Approach/Avoidance Events
# SCOPE: multi_animal
# ORDER: 110
# DESCRIPTION: Proximity duration, bout count/duration, approach and avoidance event counts per dyad. Requires ≥2 animals.
# CITATIONS:
#   Golden et al (2011) Nature Protocols 6:1987-1997 — social interaction test methodology
#   Benhamou et al (2014) Methods in Ecology and Evolution — IAB attraction/avoidance index
#   Crawley (2004) Brain Research 1021:74-82 — three-chamber social interaction test
#   SimBA: Nilsson et al (2020) Nature Neuroscience 23:1454-1463

"""Social Proximity Bouts — callable analysis API + notebook block.

Callable API::

    from sleap_pipeline.reference.social_proximity_bouts import (
        compute_social_proximity, plot_social_proximity
    )

    result = compute_social_proximity(perframe_df=perframe, fps=fps)
    fig = plot_social_proximity(result)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from itertools import groupby


def _detect_proximity_bouts(binary, fps, min_dur_sec=0.5, merge_gap_sec=0.5):
    """Run-length encode binary array into bouts list of (start, end) frames."""
    min_frames = max(1, int(min_dur_sec * fps))
    merge_frames = max(0, int(merge_gap_sec * fps))
    bouts_raw = []
    idx = 0
    for val, grp in groupby(binary):
        n = sum(1 for _ in grp)
        bouts_raw.append((bool(val), idx, idx + n))
        idx += n
    merged = []
    for is_true, start, end in bouts_raw:
        if not is_true:
            continue
        if merged and (start - merged[-1][1]) <= merge_frames:
            merged[-1] = (merged[-1][0], end)
        else:
            merged.append((start, end))
    return [(s, e) for s, e in merged if (e - s) >= min_frames]


def compute_social_proximity(
    perframe_df: pd.DataFrame,
    fps: float = 25.0,
    proximity_threshold_px: float = 80.0,
    min_bout_sec: float = 0.5,
    merge_gap_sec: float = 0.5,
    approach_speed_px_s: float = 5.0,
    avoidance_speed_px_s: float = 10.0,
    accustomisation_sec: float = 0.0,
    movement_ds=None,
) -> dict:
    """Social proximity metrics per dyad.

    Uses inter_animal_dist_px column when available, otherwise computes
    pairwise Euclidean distance from x/y columns.

    Returns dict keyed by dyad string "tid_a-tid_b", plus "summary" key.
    """
    accu_frames = int(accustomisation_sec * fps)
    df = perframe_df[perframe_df["frame"] >= accu_frames].copy()

    track_ids = sorted(df["track_id"].unique())
    if len(track_ids) < 2:
        return {"summary": {"proximity_time_s": float("nan"),
                             "proximity_fraction": float("nan"),
                             "proximity_bouts": 0,
                             "mean_bout_duration_s": float("nan")}}

    results = {}
    pairs = [(track_ids[i], track_ids[j])
             for i in range(len(track_ids))
             for j in range(i + 1, len(track_ids))]

    for a, b in pairs:
        sub_a = df[df["track_id"] == a].sort_values("frame").set_index("frame")
        sub_b = df[df["track_id"] == b].sort_values("frame").set_index("frame")
        common_frames = sub_a.index.intersection(sub_b.index)
        if len(common_frames) < 2:
            continue

        # Prefer pre-computed inter_animal_dist_px from track_a side
        if "inter_animal_dist_px" in sub_a.columns:
            dist = sub_a.loc[common_frames, "inter_animal_dist_px"].values
        else:
            xa = sub_a.loc[common_frames, "x"].values
            ya = sub_a.loc[common_frames, "y"].values
            xb = sub_b.loc[common_frames, "x"].values
            yb = sub_b.loc[common_frames, "y"].values
            dist = np.sqrt((xa - xb) ** 2 + (ya - yb) ** 2)

        n = len(dist)
        in_prox = dist < proximity_threshold_px
        prox_time_s = float(in_prox.sum()) / fps
        prox_frac = float(in_prox.mean())

        bouts = _detect_proximity_bouts(in_prox, fps, min_bout_sec, merge_gap_sec)
        n_bouts = len(bouts)
        mean_bout = float(np.mean([(e - s) / fps for s, e in bouts])) if bouts else 0.0

        d_diff = np.diff(dist)
        closing = d_diff < -(approach_speed_px_s / fps)
        crossing_near = np.diff(in_prox.astype(int)) == 1
        approaches = int((closing[:-1] & crossing_near[1:]).sum()) if len(d_diff) > 1 else 0

        separating = d_diff > (avoidance_speed_px_s / fps)
        # d_diff[i] is the change between frames i and i+1, so the "was close"
        # state for that step is in_prox[i] -- in_prox[:-1], not one shorter
        # again. The extra slice made the two arrays 499 and 498 long and
        # raised a broadcast error for every non-empty pair.
        was_close = in_prox[:-1]
        avoidances = int((separating & was_close).sum()) if len(d_diff) > 1 else 0

        key = f"{int(a)}-{int(b)}"
        results[key] = {
            "track_a": int(a),
            "track_b": int(b),
            "proximity_time_s": prox_time_s,
            "proximity_fraction": prox_frac,
            "proximity_bouts": n_bouts,
            "mean_bout_duration_s": mean_bout,
            "approach_events": approaches,
            "avoidance_events": avoidances,
        }

    if results:
        num_keys = ["proximity_time_s", "proximity_fraction", "proximity_bouts",
                    "mean_bout_duration_s", "approach_events", "avoidance_events"]
        results["summary"] = {
            k: float(np.nanmean([v[k] for v in results.values()
                                  if isinstance(v, dict) and k in v]))
            for k in num_keys
        }
    else:
        results["summary"] = {}

    return results


def plot_social_proximity(
    result: dict,
    figsize: tuple = (10, 4),
) -> plt.Figure:
    """Bar charts for proximity fraction and bout count per dyad."""
    dyad_keys = [k for k in result if k != "summary" and isinstance(result[k], dict)]
    if not dyad_keys:
        fig, ax = plt.subplots()
        ax.text(0.5, 0.5, "No dyad data", ha="center")
        return fig

    fig, axes = plt.subplots(1, 3, figsize=figsize)
    names = dyad_keys

    for ax, metric, label in [
        (axes[0], "proximity_fraction", "Proximity fraction"),
        (axes[1], "proximity_bouts", "Proximity bouts"),
        (axes[2], "mean_bout_duration_s", "Mean bout duration (s)"),
    ]:
        vals = [result[k].get(metric, float("nan")) for k in dyad_keys]
        ax.bar(names, vals, color=[f"C{i}" for i in range(len(dyad_keys))])
        ax.set_title(label, fontsize=9)
        ax.tick_params(axis="x", labelsize=7)

    fig.tight_layout()
    return fig


# ── NOTEBOOK BLOCK ────────────────────────────────────────────────────────────
# The code below uses injected notebook variables: interanimal, FPS, track_names

import numpy as np  # noqa: F811
import pandas as pd  # noqa: F811
import matplotlib.pyplot as plt  # noqa: F811
from itertools import groupby  # noqa: F811

# ── Configure ─────────────────────────────────────────────────────────────────
PROXIMITY_THRESHOLD_PX = 80   # px — calibrate to ~1–2 body lengths
MIN_BOUT_DURATION_SEC  = 0.5  # seconds — minimum bout to count
MERGE_GAP_SEC          = 0.5  # seconds — merge bouts separated by gap < this
APPROACH_SPEED_PX_S    = 5.0  # px/s — minimum closing speed to count as approach
AVOIDANCE_SPEED_PX_S   = 10.0 # px/s — minimum separation speed to count as avoidance

def _detect_bouts(binary_series, fps, min_dur_sec, merge_gap_sec):
    """Run-length encode binary series → bouts dict."""
    min_frames = max(1, int(min_dur_sec * fps))
    merge_frames = max(0, int(merge_gap_sec * fps))
    bouts = []
    idx = 0
    for val, grp in groupby(binary_series):
        n = sum(1 for _ in grp)
        bouts.append((bool(val), idx, idx + n))
        idx += n
    # Merge
    merged = []
    for is_true, start, end in bouts:
        if not is_true:
            continue
        if merged and (start - merged[-1][1]) <= merge_frames:
            merged[-1] = (merged[-1][0], end)
        else:
            merged.append((start, end))
    # Filter min duration
    return [(s, e) for s, e in merged if (e - s) >= min_frames]

# ── NOTEBOOK BLOCK ───────────────────────────────────────────────────────────
# The body below runs only when this file is injected into a generated
# notebook, where the managed setup cell has already defined `interanimal` (and friends).
# The globals() guard keeps the module importable as a plain API
# (`from sleap_pipeline.reference.social_proximity_bouts import ...`) — without it, import
# raises NameError and every callable in this file becomes unreachable.
_IN_NOTEBOOK = "interanimal" in globals()
if _IN_NOTEBOOK and not interanimal.empty and "distance_px" in interanimal.columns:
    dyads = interanimal[["track_a", "track_b"]].drop_duplicates().values.tolist()
    results = []
    fig_rows = len(dyads)
    fig, axes = plt.subplots(fig_rows, 1,
                             figsize=(14, 3 * max(fig_rows, 1)), squeeze=False)

    for idx, (a, b) in enumerate(dyads):
        df_d = interanimal[(interanimal["track_a"] == a) &
                           (interanimal["track_b"] == b)].sort_values("frame").copy()
        if df_d.empty:
            continue
        dist = df_d["distance_px"].values
        t    = df_d["time_sec"].values if "time_sec" in df_d.columns else df_d.index.values / FPS

        in_prox = dist < PROXIMITY_THRESHOLD_PX
        prox_time_s = float(in_prox.sum()) / FPS
        prox_frac   = float(in_prox.mean())

        bouts = _detect_bouts(in_prox, FPS, MIN_BOUT_DURATION_SEC, MERGE_GAP_SEC)
        n_bouts   = len(bouts)
        mean_bout = float(np.mean([(e - s) / FPS for s, e in bouts])) if bouts else 0.0
        max_bout  = float(np.max([(e - s) / FPS for s, e in bouts])) if bouts else 0.0

        # Approach events: d[t] > threshold AND d[t+1] < d[t] (closing) AND far → near crossing
        d_diff = np.diff(dist)
        closing = d_diff < -APPROACH_SPEED_PX_S / FPS
        crossing_near = np.diff(in_prox.astype(int)) == 1
        approaches = int((closing[:-1] & crossing_near[1:]).sum())

        # Avoidance: was close, now moving away rapidly
        separating = d_diff > AVOIDANCE_SPEED_PX_S / FPS
        was_close = in_prox[:-1]
        avoidances = int((separating & was_close[:-1]).sum())

        la = track_names[a] if a < len(track_names) else f"track_{a}"
        lb = track_names[b] if b < len(track_names) else f"track_{b}"
        dyad_label = f"{la}↔{lb}"
        results.append({
            "dyad": dyad_label,
            "proximity_threshold_px": PROXIMITY_THRESHOLD_PX,
            "proximity_time_s": round(prox_time_s, 1),
            "proximity_fraction": round(prox_frac, 3),
            "proximity_bouts": n_bouts,
            "mean_bout_duration_s": round(mean_bout, 2),
            "max_bout_duration_s": round(max_bout, 2),
            "approach_events": approaches,
            "avoidance_events": avoidances,
        })

        ax = axes[idx, 0]
        ax.plot(t, dist, lw=0.8, color="steelblue", alpha=0.8, label="distance")
        ax.axhline(PROXIMITY_THRESHOLD_PX, color="r", ls="--", lw=1,
                   label=f"threshold ({PROXIMITY_THRESHOLD_PX}px)")
        for s, e in bouts:
            ax.axvspan(t[min(s, len(t)-1)], t[min(e-1, len(t)-1)],
                       alpha=0.2, color="orange")
        ax.set_ylabel("Distance (px)")
        ax.set_title(f"{dyad_label}  bouts={n_bouts}  prox={prox_frac:.1%}  approaches={approaches}")
        ax.legend(fontsize=8, loc="upper right")
        if idx == fig_rows - 1:
            ax.set_xlabel("Time (s)")

    plt.suptitle("Social Proximity Analysis", fontweight="bold")
    plt.tight_layout(); plt.show()

    df_social = pd.DataFrame(results).set_index("dyad")
    print("\nSocial proximity summary:")
    display(df_social)
elif _IN_NOTEBOOK:
    print("interanimal DataFrame is empty. Requires ≥2 animals and Step 5 metrics.")
