# TITLE: Morris Water Maze (MWM) Metrics
# SCOPE: per_video
# ORDER: 70
# DESCRIPTION: Gallagher cumulative proximity, CIPL path efficiency, escape latency, quadrant time. Requires platform zone & start position.
# CITATIONS:
#   Morris (1984) Phil Trans R Soc Lond B 308:87-113 — original MWM paradigm
#   Gallagher et al (1993) Behavioral Neuroscience 107:618-626 — spatial learning index / proximity measure
#   Vorhees & Williams (2006) Nature Protocols 1:848-858 — MWM methodology
#   Corrected Integrated Path Length: Maei et al (2009) Frontiers in Integrative Neuroscience 3:4

"""
Morris Water Maze analysis.

Requires in Step 1 ROI selection:
  - zone named "platform" (or matching PLATFORM_ZONE) at the hidden platform location
  - (optional) zones named by quadrant: "target_quadrant", "opposite_quadrant", etc.

Key metrics:
  cumulative_proximity: Gallagher (1993) measure — sum of distances to platform over trial.
    Lower = better learning (closer to platform more often).
  CIPL (Corrected Integrated Path Length): actual path / straight-line distance.
    Lower = more efficient path (1.0 = perfect beeline).
  escape_latency: time until animal enters platform zone.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from shapely.geometry import Point

# ── Configure for your experiment ────────────────────────────────────────────
PLATFORM_ZONE   = "platform"    # zone name containing the hidden platform
TARGET_QUADRANT = "target_quadrant"  # optional; zone name for probe trial
KEYPOINT        = "thorax"

def _get_xy_valid(tracks, node_names, t, keypoint=KEYPOINT):
    ki = node_names.index(keypoint) if keypoint in node_names else 0
    xy = tracks[:, t, ki, :]
    valid = ~np.isnan(xy[:, 0])
    frames = np.where(valid)[0]
    return xy[valid, 0], xy[valid, 1], frames

if not perframe.empty and "zone" in perframe.columns:
    # Load analysis_config to get platform centroid
    import json
    acfg_path = DATA_DIR / "analysis_config.json"
    platform_cx, platform_cy = None, None
    if acfg_path.exists():
        with open(acfg_path) as f:
            acfg = json.load(f)
        for z in acfg.get("zones", []):
            if z["name"].lower() == PLATFORM_ZONE.lower():
                coords = np.array(z["coordinates"])[:, ::-1]  # (row,col) → (x,y)
                platform_cx = float(np.mean(coords[:, 0]))
                platform_cy = float(np.mean(coords[:, 1]))
                break
        if platform_cx is None:
            for obj in acfg.get("objects", []):
                if obj["name"].lower() == PLATFORM_ZONE.lower():
                    coords = np.array(obj["coordinates"])[:, ::-1]
                    platform_cx = float(np.mean(coords[:, 0]))
                    platform_cy = float(np.mean(coords[:, 1]))
                    break

    results = []
    for tid in perframe["track_id"].unique():
        sub = perframe[perframe["track_id"] == tid].sort_values("frame")
        label = track_names[tid] if tid < len(track_names) else f"track_{int(tid)}"
        n = len(sub)
        session_dur = float(sub["time_sec"].max() - sub["time_sec"].min()) if n > 1 else np.nan

        # Escape latency
        if "zone" in sub.columns:
            in_platform = sub["zone"] == PLATFORM_ZONE
            plat_frames = sub.loc[in_platform, "time_sec"]
            escape_latency_s = float(plat_frames.iloc[0]) if len(plat_frames) else session_dur
        else:
            escape_latency_s = np.nan

        # Cumulative proximity & CIPL (requires platform location)
        cum_prox = path_eff = np.nan
        if platform_cx is not None and "x_px" in sub.columns:
            pos_x = sub["x_px"].values
            pos_y = sub["y_px"].values
            valid_pos = ~np.isnan(pos_x)
            if valid_pos.sum() > 5:
                dist_to_plat = np.sqrt((pos_x[valid_pos] - platform_cx)**2 +
                                       (pos_y[valid_pos] - platform_cy)**2)
                cum_prox = float(np.sum(dist_to_plat)) / FPS
                # CIPL: actual path / straight-line start-to-platform
                start_dist = np.sqrt((pos_x[valid_pos][0] - platform_cx)**2 +
                                     (pos_y[valid_pos][0] - platform_cy)**2)
                path_len = float(np.sum(np.sqrt(
                    np.diff(pos_x[valid_pos])**2 + np.diff(pos_y[valid_pos])**2)))
                path_eff = path_len / max(start_dist, 1.0)

        # Target quadrant time (probe trial)
        tq_pct = np.nan
        if "zone" in sub.columns:
            in_tq = sub["zone"] == TARGET_QUADRANT
            tq_pct = 100.0 * in_tq.sum() / max(n, 1)

        # Swimming speed (motor control)
        swim_speed = float(sub["velocity_px_s"].mean()) if "velocity_px_s" in sub.columns else np.nan

        results.append({
            "track": label,
            "escape_latency_s": round(escape_latency_s, 1),
            "cumulative_proximity_px_s": round(cum_prox, 0) if not np.isnan(cum_prox) else np.nan,
            "CIPL": round(path_eff, 2) if not np.isnan(path_eff) else np.nan,
            "target_quadrant_pct": round(tq_pct, 1) if not np.isnan(tq_pct) else np.nan,
            "mean_swim_speed_px_s": round(swim_speed, 2),
        })

    df_mwm = pd.DataFrame(results).set_index("track")
    display(df_mwm)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, col, lbl in zip(
        axes,
        ["escape_latency_s", "cumulative_proximity_px_s", "CIPL"],
        ["Escape Latency (s)", "Cumulative Proximity (px·s)\nGallagher 1993 — lower=better", "CIPL\nMaei 2009 — lower=better"],
    ):
        vals = df_mwm[col].dropna()
        if len(vals):
            ax.bar(vals.index, vals.values, alpha=0.8)
        ax.set_title(lbl); ax.set_xlabel("Track")
        ax.tick_params(axis="x", rotation=30)
    plt.suptitle("Morris Water Maze Summary", fontweight="bold")
    plt.tight_layout(); plt.show()
    if platform_cx is None:
        print("\nWarning: platform zone not found in analysis_config.json — cumulative_proximity and CIPL unavailable.")
        print(f"Create a zone named '{PLATFORM_ZONE}' in Step 1 ROI selection.")
else:
    print("perframe is empty or no zone column.")
