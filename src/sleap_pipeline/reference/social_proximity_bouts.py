# TITLE: Social Proximity Bouts & Approach/Avoidance Events
# SCOPE: multi_animal
# ORDER: 110
# DESCRIPTION: Proximity duration, bout count/duration, approach and avoidance event counts per dyad. Requires ≥2 animals.
# CITATIONS:
#   Golden et al (2011) Nature Protocols 6:1987-1997 — social interaction test methodology
#   Benhamou et al (2014) Methods in Ecology and Evolution — IAB attraction/avoidance index
#   Crawley (2004) Brain Research 1021:74-82 — three-chamber social interaction test
#   SimBA: Nilsson et al (2020) Nature Neuroscience 23:1454-1463

"""
Social proximity analysis for dyadic or group-housed animals.

Metrics per dyad (a, b):
  proximity_time_s       : total seconds within PROXIMITY_THRESHOLD px
  proximity_fraction     : proportion of session in proximity
  proximity_bouts        : number of distinct proximity episodes
  mean_bout_duration_s   : average episode length
  approach_count_a→b     : animal a moves toward b while far
  avoidance_count_a←b    : animal a moves away from b while close
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from itertools import groupby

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

if not interanimal.empty and "distance_px" in interanimal.columns:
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
else:
    print("interanimal DataFrame is empty. Requires ≥2 animals and Step 5 metrics.")
