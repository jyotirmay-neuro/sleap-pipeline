"""Behavioural metrics calculation: per-frame, rolling, cumulative, summary."""

import logging
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from shapely.geometry import Point, Polygon
from shapely.prepared import prep

from sleap_pipeline.coord_transform import CoordTransform
from sleap_pipeline.stitcher import bout_stats, count_transitions, discrete_frechet
from sleap_pipeline.utils import node_idx


class MetricsCalculator:
    """Compute all behavioural metrics from processed tracks."""

    def __init__(self, analysis_config: dict, pipeline_cfg: dict,
                 node_names: List[str], transform: CoordTransform) -> None:
        self.acfg = analysis_config
        self.pcfg = pipeline_cfg
        self.node_names = node_names
        self.transform = transform
        self.fps = float(analysis_config.get("fps", 30.0))
        self.mcfg = pipeline_cfg.get("metrics", {})
        self._build_geometry()

    def _build_geometry(self) -> None:
        self.zones: dict = {}
        self.objects: dict = {}
        self.zone_boundary_polys: dict = {}
        bw = self.mcfg.get("zone_boundary_width_px", 20.0)
        for z in self.acfg.get("zones", []):
            c = np.array(z["coordinates"])[:, ::-1]
            poly = Polygon(c)
            self.zones[z["name"]] = prep(poly)
            try:
                inner = poly.buffer(-bw)
                if not inner.is_empty:
                    self.zone_boundary_polys[z["name"]] = prep(
                        poly.difference(inner))
            except Exception:
                pass
        for o in self.acfg.get("objects", []):
            c = np.array(o["coordinates"])[:, ::-1]
            poly = Polygon(c)
            self.objects[o["name"]] = {
                "poly": poly, "prep": prep(poly),
                "centroid": np.array(poly.centroid.coords[0]),
            }

    def compute(self, tracks: np.ndarray):
        accu_sec = float(self.mcfg.get("accustomisation_sec", 0.0))
        accu_frames = int(round(accu_sec * self.fps))
        n_frames = tracks.shape[0]

        if accu_frames > 0:
            logging.info(
                f"Accustomisation period: {accu_sec}s = {accu_frames} frames "
                f"excluded from metrics.")

        tracks_trim = tracks[accu_frames:] if accu_frames < n_frames else tracks
        starting_zones = self._starting_zones(tracks, accu_frames)

        perframe = self._perframe(tracks_trim, frame_offset=accu_frames)
        interanimal = self._interanimal(tracks_trim, perframe)
        rolling = self._rolling(perframe)
        cumulative = self._cumulative(perframe)
        summary = self._summary(perframe, cumulative, interanimal,
                                starting_zones)
        zone_trans = self._zone_transitions(perframe)
        return perframe, rolling, cumulative, summary, interanimal, zone_trans

    def _starting_zones(self, tracks: np.ndarray,
                        accu_frames: int) -> dict:
        ti = node_idx(self.node_names, "thorax", 1)
        result = {}
        n_frames, n_tracks, _, _ = tracks.shape
        for t in range(n_tracks):
            zone = "None"
            for f in range(accu_frames, n_frames):
                th = tracks[f, t, ti]
                if np.isnan(th).any():
                    continue
                pt = Point(float(th[0]), float(th[1]))
                for zname, zpoly in self.zones.items():
                    if zpoly.contains(pt):
                        zone = zname
                        break
                break
            result[t] = zone
        return result

    def _perframe(self, tracks: np.ndarray,
                  frame_offset: int = 0) -> pd.DataFrame:
        hi = node_idx(self.node_names, "head", 0)
        ti = node_idx(self.node_names, "thorax", 1)
        ori = self.mcfg.get("orientation_angle", 45.0)
        hdt = self.mcfg.get("heading_dist_thresh", 20.0)
        fvt = self.mcfg.get("freeze_vel_thresh", 1.0)
        vic = self.mcfg.get("interaction_vicinity_px", 50.0)
        n_frames, n_tracks, _, _ = tracks.shape
        records = []
        for f in range(n_frames):
            abs_f = f + frame_offset
            t_sec = abs_f / self.fps
            for t in range(n_tracks):
                th = tracks[f, t, ti]
                hd = tracks[f, t, hi]
                if np.isnan(th).any():
                    continue
                vel = np.nan
                if f > 0:
                    prev = tracks[f - 1, t, ti]
                    if not np.isnan(prev).any():
                        vel = float(np.linalg.norm(th - prev)) * self.fps
                ang_vel = 0.0
                if f > 1:
                    p2 = tracks[f - 2, t, ti]
                    p1 = tracks[f - 1, t, ti]
                    if not (np.isnan(p2).any() or np.isnan(p1).any()):
                        v1 = p1 - p2
                        v2 = th - p1
                        n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
                        if n1 > 0 and n2 > 0:
                            cos_a = np.clip(
                                np.dot(v1, v2) / (n1 * n2), -1, 1)
                            ang_vel = float(
                                np.degrees(np.arccos(cos_a))) * self.fps
                pt = Point(float(th[0]), float(th[1]))
                zone = "None"
                for zname, zpoly in self.zones.items():
                    if zpoly.contains(pt):
                        zone = zname
                        break
                in_boundary = {}
                for zname, bpoly in self.zone_boundary_polys.items():
                    in_boundary[f"in_boundary_{zname}"] = bpoly.contains(pt)
                row = {
                    "frame": abs_f, "time_sec": t_sec, "track_id": t,
                    "x_px": float(th[0]), "y_px": float(th[1]),
                    "velocity_px_s": vel,
                    "freezing": (not np.isnan(vel)) and (vel < fvt),
                    "angular_vel_deg_s": ang_vel,
                    "zone": zone,
                    **in_boundary,
                }
                vec_body = hd - th
                norm_body = float(np.linalg.norm(vec_body))
                for oname, obj in self.objects.items():
                    dist = float(obj["poly"].distance(pt))
                    inside = obj["prep"].contains(pt)
                    in_vic = (not inside) and (dist <= vic)
                    facing = False
                    if (norm_body > 0 and not np.isnan(hd).any()
                            and dist >= hdt):
                        vo = obj["centroid"] - th
                        no = float(np.linalg.norm(vo))
                        if no > 0:
                            cos_a = float(
                                np.dot(vec_body, vo) / (norm_body * no))
                            angle = np.degrees(
                                np.arccos(np.clip(cos_a, -1, 1)))
                            facing = angle <= (ori / 2.0)
                    row[f"dist_{oname}_px"] = dist
                    row[f"inside_{oname}"] = inside
                    row[f"in_vicinity_{oname}"] = in_vic
                    row[f"facing_{oname}"] = facing
                    row[f"interacting_{oname}"] = inside or (in_vic and facing)
                records.append(row)

        detected_df = pd.DataFrame(records)

        # Build a full-range template covering every (frame, track_id) combo
        all_frames = [f + frame_offset for f in range(n_frames)]
        all_tracks = list(range(n_tracks))
        template_rows = [
            {"frame": fr, "track_id": tr, "time_sec": fr / self.fps}
            for fr in all_frames
            for tr in all_tracks
        ]
        template_df = pd.DataFrame(template_rows)

        if detected_df.empty:
            full_df = template_df.copy()
            full_df["velocity_px_s"] = 0.0
            full_df["angular_vel_deg_s"] = 0.0
            full_df["freezing"] = True
            full_df["zone"] = "None"
            full_df["x_px"] = np.nan
            full_df["y_px"] = np.nan
            return full_df

        # Left-merge: every template row gets detected values where available
        full_df = template_df.merge(
            detected_df.drop(columns=["time_sec"]),
            on=["frame", "track_id"],
            how="left",
        )

        # Zero-fill numeric motion fields for undetected frames
        full_df["velocity_px_s"] = full_df["velocity_px_s"].fillna(0.0)
        full_df["angular_vel_deg_s"] = full_df["angular_vel_deg_s"].fillna(0.0)
        full_df["freezing"] = full_df["freezing"].fillna(True)
        full_df["zone"] = full_df["zone"].fillna("None")
        # x_px, y_px intentionally left as NaN for undetected frames

        # Fill boolean flag columns for undetected frames
        for col in full_df.columns:
            if any(col.startswith(p) for p in [
                "in_boundary_", "inside_", "in_vicinity_",
                "facing_", "interacting_",
            ]):
                full_df[col] = full_df[col].fillna(False)

        return full_df

    def _interanimal(self, tracks: np.ndarray,
                     perframe: pd.DataFrame) -> pd.DataFrame:
        ti = node_idx(self.node_names, "thorax", 1)
        ds = self.pcfg["trajectory_similarity"]["downsample"]
        win_m = self.pcfg["trajectory_similarity"]["sliding_window_min"]
        kern = self.pcfg["trajectory_similarity"]["trail_spatial_kernel_px"]
        min_ov = self.pcfg["trajectory_similarity"]["trail_min_overlap_frac"]
        win_f = int(win_m * 60 * self.fps)
        n_frames, n_tracks, _, _ = tracks.shape
        records = []
        for f in range(n_frames):
            t_sec = f / self.fps
            positions = {}
            for t in range(n_tracks):
                pos = tracks[f, t, ti]
                if not np.isnan(pos).any():
                    positions[t] = pos
            if len(positions) < 2:
                continue
            track_ids = sorted(positions.keys())
            all_dists = []
            pairs_this_frame = []
            for i_idx, a in enumerate(track_ids):
                for b in track_ids[i_idx + 1:]:
                    dist = float(np.linalg.norm(positions[a] - positions[b]))
                    all_dists.append(dist)
                    pairs_this_frame.append({
                        "frame": f, "time_sec": t_sec,
                        "track_a": a, "track_b": b,
                        "distance_px": dist,
                    })
            gm = float(np.mean(all_dists))
            gn = float(np.min(all_dists))
            for r in pairs_this_frame:
                r["group_mean_dist"] = gm
                r["group_min_dist"] = gn
            records.extend(pairs_this_frame)
        df = pd.DataFrame(records)
        if df.empty:
            return df

        # Sliding-window trail similarity
        win_f_clamped = min(win_f, n_frames)
        step_f_clamped = max(1, win_f_clamped // 10)
        all_pairs = df[["track_a", "track_b"]].drop_duplicates().values.tolist()
        sim_records = []
        for a, b in all_pairs:
            for f_end in range(win_f_clamped, n_frames + step_f_clamped,
                               step_f_clamped):
                f_end = min(f_end, n_frames)
                f_start = max(0, f_end - win_f_clamped)
                pa = tracks[f_start:f_end:ds, int(a), ti, :]
                pb = tracks[f_start:f_end:ds, int(b), ti, :]
                va = ~np.isnan(pa[:, 0])
                vb = ~np.isnan(pb[:, 0])
                pav, pbv = pa[va], pb[vb]
                if len(pav) < 5 or len(pbv) < 5:
                    continue
                ov_ba = float(np.mean(cdist(pbv, pav).min(axis=1) <= kern))
                ov_ab = float(np.mean(cdist(pav, pbv).min(axis=1) <= kern))
                sim_records.append({
                    "_merge_f": f_end, "track_a": a, "track_b": b,
                    "trail_overlap_ab": ov_ab,
                    "trail_overlap_ba": ov_ba,
                    "is_following": (ov_ba >= min_ov) or (ov_ab >= min_ov),
                })
                if f_end >= n_frames:
                    break

        if sim_records:
            sim_df = pd.DataFrame(sim_records)
            df["_merge_f"] = df["frame"]
            df = pd.merge_asof(
                df.sort_values("_merge_f"),
                sim_df.sort_values("_merge_f"),
                on="_merge_f", by=["track_a", "track_b"],
                direction="nearest",
                suffixes=("", "_sim")).drop(columns=["_merge_f"])
        else:
            df["trail_overlap_ab"] = np.nan
            df["trail_overlap_ba"] = np.nan
            df["is_following"] = False

        # Global Frechet
        df["global_frechet"] = np.nan
        for a, b in all_pairs:
            pa = tracks[::ds, int(a), ti, :]
            pb = tracks[::ds, int(b), ti, :]
            va = ~np.isnan(pa[:, 0])
            vb = ~np.isnan(pb[:, 0])
            pav, pbv = pa[va], pb[vb]
            if len(pav) > 5 and len(pbv) > 5:
                fret = discrete_frechet(pav, pbv)
                mask = (df["track_a"] == a) & (df["track_b"] == b)
                df.loc[mask, "global_frechet"] = fret
        return df

    def _rolling(self, df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            return pd.DataFrame()
        win_f = int(self.mcfg.get("bin_size_min", 20) * 60 * self.fps)
        results = []
        for t in df["track_id"].unique():
            sub = df[df["track_id"] == t].sort_values("frame").copy()
            sub["prev_zone"] = sub["zone"].shift(1)
            sub["entry"] = ((sub["zone"] != sub["prev_zone"])
                            & (sub["zone"] != "None"))
            agg = {
                "frame": sub["frame"], "time_sec": sub["time_sec"],
                "track_id": t,
                "avg_vel": sub["velocity_px_s"].rolling(
                    win_f, min_periods=1).mean(),
                "avg_freeze": sub["freezing"].rolling(
                    win_f, min_periods=1).mean(),
                "avg_ang_vel": sub["angular_vel_deg_s"].rolling(
                    win_f, min_periods=1).mean(),
                "zone_entries": sub["entry"].rolling(
                    win_f, min_periods=1).sum(),
            }
            for col in sub.columns:
                if any(col.startswith(p) for p in [
                    "dist_", "facing_", "interacting_", "inside_",
                    "in_vicinity_", "in_boundary_",
                ]):
                    agg[col] = sub[col].rolling(
                        win_f, min_periods=1).mean()
            for zname in self.zones:
                in_z = (sub["zone"] == zname).astype(float)
                agg[f"time_in_{zname}_s"] = (
                    in_z.rolling(win_f, min_periods=1).sum() / self.fps)
            results.append(pd.DataFrame(agg))
        return pd.concat(results, ignore_index=True)

    def _cumulative(self, df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            return pd.DataFrame()
        results = []
        for t in df["track_id"].unique():
            sub = df[df["track_id"] == t].sort_values("frame").copy()
            c = {
                "frame": sub["frame"], "time_sec": sub["time_sec"],
                "track_id": t,
                "cum_distance_px": (
                    sub["velocity_px_s"] / self.fps).cumsum(),
                "cum_freeze_time_s": (
                    sub["freezing"].astype(float) / self.fps).cumsum(),
            }
            for zname in self.zones:
                c[f"cum_time_{zname}_s"] = (
                    (sub["zone"] == zname).astype(float) / self.fps
                ).cumsum()
            for oname in self.objects:
                icol = f"interacting_{oname}"
                if icol in sub.columns:
                    c[f"cum_interaction_{oname}_s"] = (
                        sub[icol].astype(float) / self.fps).cumsum()
            results.append(pd.DataFrame(c))
        return pd.concat(results, ignore_index=True)

    def _summary(self, df, cum_df, ia_df,
                 starting_zones: dict = None) -> pd.DataFrame:
        if df.empty:
            return pd.DataFrame()
        rows = []
        for t in df["track_id"].unique():
            sub = df[df["track_id"] == t].sort_values("frame")
            cum = cum_df[cum_df["track_id"] == t].sort_values("frame")
            row = {"track_id": t}
            if starting_zones:
                row["starting_zone"] = starting_zones.get(t, "None")
            row["total_distance_px"] = (
                float(cum["cum_distance_px"].iloc[-1]) if len(cum)
                else np.nan)
            row["total_freeze_time_s"] = (
                float(cum["cum_freeze_time_s"].iloc[-1]) if len(cum)
                else np.nan)
            row["total_frames_detected"] = len(sub)
            row["session_duration_s"] = (
                float(sub["time_sec"].max() - sub["time_sec"].min())
                if len(sub) > 1 else np.nan)
            fb = bout_stats(sub["freezing"].values)
            row["freeze_bout_count"] = fb["count"]
            row["freeze_mean_duration_s"] = fb["mean_dur"] / self.fps
            row["freeze_max_duration_s"] = fb["max_dur"] / self.fps
            for zname in self.zones:
                in_z = sub["zone"] == zname
                row[f"time_{zname}_s"] = float(in_z.sum()) / self.fps
                row[f"time_{zname}_frac"] = (
                    float(in_z.sum()) / max(len(sub), 1))
                row[f"entries_{zname}"] = int(
                    count_transitions(in_z.values))
                fe = sub.loc[in_z, "time_sec"]
                row[f"latency_{zname}_s"] = (
                    float(fe.iloc[0]) if len(fe) else np.nan)
                bcol = f"in_boundary_{zname}"
                if bcol in sub.columns:
                    row[f"boundary_time_{zname}_s"] = (
                        float(sub[bcol].sum()) / self.fps)
            for oname in self.objects:
                icol = f"interacting_{oname}"
                if icol in sub.columns:
                    ib = bout_stats(sub[icol].values)
                    row[f"interaction_time_{oname}_s"] = (
                        float(sub[icol].sum()) / self.fps)
                    row[f"interaction_bouts_{oname}"] = ib["count"]
                    row[f"interaction_mean_dur_{oname}_s"] = (
                        ib["mean_dur"] / self.fps)
            if not ia_df.empty and "global_frechet" in ia_df.columns:
                for a, b in ia_df[
                        ["track_a", "track_b"]].drop_duplicates().values:
                    if a == t or b == t:
                        other = b if a == t else a
                        val = ia_df.loc[
                            (ia_df["track_a"] == a)
                            & (ia_df["track_b"] == b),
                            "global_frechet"].dropna()
                        if len(val):
                            row[f"frechet_to_track{other}"] = float(
                                val.iloc[0])
            rows.append(row)
        return pd.DataFrame(rows)

    def _zone_transitions(self, df: pd.DataFrame) -> pd.DataFrame:
        cols = ["track_id", "from_zone", "to_zone", "count"]
        if df.empty:
            return pd.DataFrame(columns=cols)
        rows = []
        for t in df["track_id"].unique():
            sub = df[df["track_id"] == t].sort_values("frame")
            zones = sub["zone"].values
            for i in range(1, len(zones)):
                if (zones[i] != zones[i - 1]
                        and zones[i] != "None"
                        and zones[i - 1] != "None"):
                    rows.append({
                        "track_id": t,
                        "from_zone": zones[i - 1],
                        "to_zone": zones[i],
                    })
        if not rows:
            return pd.DataFrame(columns=cols)
        return (pd.DataFrame(rows)
                .groupby(["track_id", "from_zone", "to_zone"])
                .size().reset_index(name="count"))
