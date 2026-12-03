"""Behavioural metrics calculation: per-frame, rolling, cumulative, summary."""

import logging
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import shapely
from scipy.spatial.distance import cdist
from shapely.geometry import Point, Polygon
from shapely.prepared import prep

from sleap_pipeline.coord_transform import CoordTransform
from sleap_pipeline.stitcher import bout_stats, count_transitions, discrete_frechet



# ── Signal helpers ────────────────────────────────────────────────────────────

def min_duration_filter(mask: np.ndarray, min_frames: int) -> np.ndarray:
    """Drop runs of ``True`` shorter than *min_frames* from a boolean array.

    Behavioural states such as freezing or object interaction are only
    meaningful above a minimum duration; without this filter a state that
    chatters around its threshold produces hundreds of 1-2 frame "bouts".
    """
    mask = np.asarray(mask, dtype=bool)
    if min_frames <= 1 or mask.size == 0:
        return mask
    out = mask.copy()
    padded = np.concatenate([[False], mask, [False]])
    edges = np.flatnonzero(padded[1:] != padded[:-1])
    for s, e in zip(edges[0::2], edges[1::2]):
        if e - s < min_frames:
            out[s:e] = False
    return out


def debounce_labels(labels: np.ndarray, min_frames: int) -> np.ndarray:
    """Collapse label runs shorter than *min_frames* into the preceding label.

    Applied to the per-frame zone assignment so that an animal sitting on a
    zone boundary does not register hundreds of spurious entries.
    """
    labels = np.asarray(labels, dtype=object)
    if min_frames <= 1 or labels.size == 0:
        return labels
    out = labels.copy()
    changes = np.flatnonzero(out[1:] != out[:-1]) + 1
    starts = np.concatenate([[0], changes])
    ends = np.concatenate([changes, [len(out)]])
    for s, e in zip(starts, ends):
        if e - s < min_frames and s > 0:
            out[s:e] = out[s - 1]
    return out


def _rolling_mean_2d(arr: np.ndarray, win: int) -> np.ndarray:
    """NaN-aware centred rolling mean along axis 0 of an (F, ...) array."""
    if win <= 1:
        return arr
    flat = arr.reshape(len(arr), -1)
    smoothed = (pd.DataFrame(flat)
                .rolling(win, center=True, min_periods=1).mean()
                .to_numpy())
    return smoothed.reshape(arr.shape)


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
        # Raw (unprepared) polygons for shapely's vectorised predicates.
        self.zone_polys: dict = {}
        self.zone_boundary_raw: dict = {}
        bw = self.mcfg.get("zone_boundary_width_px", 20.0)
        for z in self.acfg.get("zones", []):
            c = np.array(z["coordinates"])[:, ::-1]
            poly = Polygon(c)
            self.zones[z["name"]] = prep(poly)
            self.zone_polys[z["name"]] = poly
            try:
                inner = poly.buffer(-bw)
                if not inner.is_empty:
                    ring = poly.difference(inner)
                    self.zone_boundary_polys[z["name"]] = prep(ring)
                    self.zone_boundary_raw[z["name"]] = ring
            except Exception:
                pass
        for o in self.acfg.get("objects", []):
            c = np.array(o["coordinates"])[:, ::-1]
            poly = Polygon(c)
            self.objects[o["name"]] = {
                "poly": poly, "prep": prep(poly),
                "centroid": np.array(poly.centroid.coords[0]),
            }

    def _pose(self, tracks: np.ndarray):
        """Per frame and animal: position and unit heading, from the body.

        Positions come from the parts that agree with the body's geometry
        (:mod:`sleap_pipeline.body`), reported at the resolved anchor, so one
        misplaced part does not move the animal. Without geometry to judge by,
        the anchor alone is used and the heading points from it to the front
        of the body chain.
        """
        from sleap_pipeline.body import body_chain, body_pose, resolve_anchor
        anchor = resolve_anchor(self.node_names, self.pcfg)
        front = body_chain(self.node_names, self.pcfg)[0]
        pos = heading = None
        try:
            pos, heading, _ = body_pose(tracks, self.node_names, self.pcfg, anchor)
            pos, heading = pos.astype(np.float64), heading.astype(np.float64)
        except ValueError as exc:
            logging.warning(f"Body placement unavailable ({exc}); using the anchor alone")
            pos = tracks[:, :, anchor, :].astype(np.float64)
        # A fitted heading needs three agreeing parts; elsewhere (and on a
        # two-part skeleton, always) fall back to anchor -> front of the chain.
        vec = tracks[:, :, front, :] - tracks[:, :, anchor, :]
        norm = np.linalg.norm(vec, axis=-1, keepdims=True)
        with np.errstate(invalid="ignore", divide="ignore"):
            simple = np.where(norm > 0, vec / norm, np.nan)
        if front == anchor:
            simple[:] = np.nan
        if heading is None:
            heading = simple
        else:
            gap = np.isnan(heading[..., 0])
            heading[gap] = simple[gap]
        return pos, heading

    def compute(self, tracks: np.ndarray, movement_ds=None,
                position_source: Optional[np.ndarray] = None):
        """Compute all behavioural metrics.

        Parameters
        ----------
        tracks : ndarray, shape (F, T, N, 2)
        position_source : ndarray (F, T), optional
            Codes from :mod:`sleap_pipeline.expansion`. When given, speed,
            turning and freezing are only measured where the animal was
            TRACKED: a held position reads as standing still and an
            interpolated one as smooth motion, neither of which was seen.
        movement_ds : xr.Dataset or None
            Optional movement library Dataset for filtered kinematics.
            When provided, velocity values in the perframe DataFrame are
            replaced with movement's speed output (better filtered).
        """
        accu_sec = float(self.mcfg.get("accustomisation_sec", 0.0))
        accu_frames = int(round(accu_sec * self.fps))
        n_frames = tracks.shape[0]

        if accu_frames > 0:
            logging.info(
                f"Accustomisation period: {accu_sec}s = {accu_frames} frames "
                f"excluded from metrics.")

        start = accu_frames if accu_frames < n_frames else 0
        pos_all, heading_all = self._pose(tracks)
        starting_zones = self._starting_zones(pos_all, accu_frames)
        pos, heading = pos_all[start:], heading_all[start:]
        source = (np.asarray(position_source)[start:start + len(pos)]
                  if position_source is not None
                  and np.asarray(position_source).shape[:2] == tracks.shape[:2]
                  else None)

        # Extract movement kinematics if available
        _movement_kinematics: dict = {}
        if movement_ds is not None:
            try:
                from sleap_pipeline.movement_bridge import extract_kinematics
                _movement_kinematics = extract_kinematics(movement_ds)
            except Exception as exc:
                logging.debug(f"movement kinematics extraction skipped: {exc}")

        perframe = self._perframe(pos, heading, source, frame_offset=start,
                                  movement_kinematics=_movement_kinematics)
        interanimal = self._interanimal(pos, perframe)
        rolling = self._rolling(perframe)
        cumulative = self._cumulative(perframe)
        summary = self._summary(perframe, cumulative, interanimal,
                                starting_zones)
        zone_trans = self._zone_transitions(perframe)
        return perframe, rolling, cumulative, summary, interanimal, zone_trans

    def _starting_zones(self, pos: np.ndarray,
                        accu_frames: int) -> dict:
        result = {}
        n_frames, n_tracks = pos.shape[:2]
        for t in range(n_tracks):
            zone = "None"
            for f in range(accu_frames, n_frames):
                th = pos[f, t]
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

    def _speed_and_turn(self, thorax: np.ndarray, detected: np.ndarray):
        """Return (speed_px_s, abs_turn_deg_s, signed_turn_deg_s), each (F, T).

        Speed is a central difference of a lightly smoothed thorax path.  A
        raw one-frame difference amplifies pose-estimation jitter into
        hundreds of px/s of phantom velocity, which then swamps any
        velocity threshold; smoothing over ``speed_smooth_window_s``
        suppresses that without blurring real locomotion bouts.
        """
        win = max(1, int(round(
            float(self.mcfg.get("speed_smooth_window_s", 0.25)) * self.fps)))
        smooth = _rolling_mean_2d(thorax, win)              # (F, T, 2)
        d = np.gradient(smooth, axis=0) * self.fps          # px/s per axis
        speed = np.linalg.norm(d, axis=2)

        heading = np.arctan2(d[..., 1], d[..., 0])
        turn = np.diff(heading, axis=0, prepend=heading[:1])
        turn = (turn + np.pi) % (2 * np.pi) - np.pi          # wrap to +/-pi
        signed = np.degrees(turn) * self.fps
        # A heading is undefined when the animal is not moving; suppress the
        # random turn values that would otherwise dominate the mean.
        moving = speed > float(self.mcfg.get("heading_min_speed_px_s", 5.0))
        signed = np.where(moving, signed, 0.0)

        speed = np.where(detected, speed, np.nan)
        signed = np.where(detected, signed, np.nan)
        return speed, np.abs(signed), signed

    def _assign_zones(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Vectorised first-match zone label for flat x/y arrays.

        Uses ``intersects_xy`` rather than ``contains``: a point exactly on a
        zone edge counts as inside.  Wall-hugging animals sit on the arena
        boundary for most of a session, and strict containment makes their
        zone label flicker on every frame.
        """
        zone = np.full(len(x), "None", dtype=object)
        valid = ~np.isnan(x)
        for name, poly in self.zone_polys.items():
            unset = valid & (zone == "None")
            if not unset.any():
                break
            hit = np.zeros(len(x), dtype=bool)
            hit[unset] = shapely.intersects_xy(poly, x[unset], y[unset])
            zone[hit] = name
        return zone

    def _perframe(self, pos: np.ndarray, heading: Optional[np.ndarray] = None,
                  source: Optional[np.ndarray] = None,
                  frame_offset: int = 0,
                  movement_kinematics: dict = None) -> pd.DataFrame:
        """Per-frame table from body positions ``(F, T, 2)`` and unit headings.

        Full tracks ``(F, T, N, 2)`` are accepted too and placed first.
        """
        from sleap_pipeline.expansion import TRACKED
        if pos.ndim == 4:
            pos, heading = self._pose(pos)
        ori = self.mcfg.get("orientation_angle", 45.0)
        hdt = self.mcfg.get("heading_dist_thresh", 20.0)
        fvt = self.mcfg.get("freeze_vel_thresh", 1.0)
        vic = self.mcfg.get("interaction_vicinity_px", 50.0)
        n_frames, n_tracks = pos.shape[:2]

        thorax = pos                                       # (F, T, 2) body position
        placed = ~np.isnan(thorax).any(axis=2)             # (F, T)
        # Motion is only measured where it was seen.
        detected = placed & (source == TRACKED) if source is not None else placed

        speed, abs_turn, signed_turn = self._speed_and_turn(thorax, detected)

        # Movement-library speed overrides the internal estimate when present.
        if movement_kinematics and "speed" in movement_kinematics:
            try:
                arr = np.asarray(movement_kinematics["speed"])
                sl = arr[frame_offset:frame_offset + n_frames,
                         :n_tracks]
                speed[:len(sl), :sl.shape[1]] = np.where(
                    detected[:len(sl), :sl.shape[1]], sl, np.nan)
            except Exception as exc:
                logging.debug(f"movement speed override skipped: {exc}")

        # Freezing: below threshold, and sustained for a minimum duration.
        min_freeze_f = max(1, int(round(
            float(self.mcfg.get("freeze_min_duration_s", 1.0)) * self.fps)))
        below = detected & (speed < fvt)
        freezing = np.zeros_like(below)
        for t in range(n_tracks):
            freezing[:, t] = min_duration_filter(below[:, t], min_freeze_f)

        # Flatten frame-major so row order matches (frame, track_id).
        flat_x = thorax[..., 0].ravel()
        flat_y = thorax[..., 1].ravel()
        n_rows = flat_x.size

        zone = self._assign_zones(flat_x, flat_y)
        zone_min_f = max(1, int(round(
            float(self.mcfg.get("zone_min_dwell_s", 0.5)) * self.fps)))
        zone_2d = zone.reshape(n_frames, n_tracks)
        for t in range(n_tracks):
            zone_2d[:, t] = debounce_labels(zone_2d[:, t], zone_min_f)
        zone = zone_2d.ravel()

        data = {
            "frame": np.repeat(np.arange(n_frames) + frame_offset, n_tracks),
            "time_sec": np.repeat(
                (np.arange(n_frames) + frame_offset) / self.fps, n_tracks),
            "track_id": np.tile(np.arange(n_tracks), n_frames),
            "x_px": flat_x,
            "y_px": flat_y,
            "detected": detected.ravel(),
            "heading_deg": np.degrees(np.arctan2(heading[..., 1], heading[..., 0])).ravel(),
            "velocity_px_s": speed.ravel(),
            "freezing": freezing.ravel(),
            "angular_vel_deg_s": abs_turn.ravel(),
            "turn_rate_deg_s": signed_turn.ravel(),
            "zone": zone,
        }
        if source is not None:
            data["position_source"] = source.astype(np.int8).ravel()

        valid = ~np.isnan(flat_x)
        for zname, ring in self.zone_boundary_raw.items():
            col = np.zeros(n_rows, dtype=bool)
            col[valid] = shapely.intersects_xy(
                ring, flat_x[valid], flat_y[valid])
            data[f"in_boundary_{zname}"] = col

        if self.objects:
            body = heading.reshape(n_rows, 2)              # unit heading
            body_norm = np.linalg.norm(body, axis=1)
            min_int_f = max(1, int(round(
                float(self.mcfg.get("interaction_min_duration_s", 0.5))
                * self.fps)))
            pts = shapely.points(np.where(valid, flat_x, 0.0),
                                 np.where(valid, flat_y, 0.0))
            for oname, obj in self.objects.items():
                dist = np.full(n_rows, np.nan)
                dist[valid] = shapely.distance(obj["poly"], pts[valid])
                inside = np.zeros(n_rows, dtype=bool)
                inside[valid] = shapely.intersects_xy(
                    obj["poly"], flat_x[valid], flat_y[valid])
                in_vic = (~inside) & (dist <= vic)

                to_obj = obj["centroid"] - np.column_stack([flat_x, flat_y])
                to_norm = np.linalg.norm(to_obj, axis=1)
                denom = body_norm * to_norm
                with np.errstate(invalid="ignore", divide="ignore"):
                    cos_a = np.where(
                        denom > 0,
                        (body * to_obj).sum(axis=1) / denom, np.nan)
                angle = np.degrees(np.arccos(np.clip(cos_a, -1, 1)))
                facing = np.nan_to_num(angle, nan=180.0) <= (ori / 2.0)
                facing &= (body_norm > 0) & (dist >= hdt) & valid

                interacting = inside | (in_vic & facing)
                inter_2d = interacting.reshape(n_frames, n_tracks)
                for t in range(n_tracks):
                    inter_2d[:, t] = min_duration_filter(
                        inter_2d[:, t], min_int_f)

                data[f"dist_{oname}_px"] = dist
                data[f"inside_{oname}"] = inside
                data[f"in_vicinity_{oname}"] = in_vic
                data[f"facing_{oname}"] = facing
                data[f"interacting_{oname}"] = inter_2d.ravel()

        return pd.DataFrame(data)

    def _interanimal(self, pos: np.ndarray,
                     perframe: pd.DataFrame) -> pd.DataFrame:
        ds = self.pcfg["trajectory_similarity"]["downsample"]
        win_m = self.pcfg["trajectory_similarity"]["sliding_window_min"]
        kern = self.pcfg["trajectory_similarity"]["trail_spatial_kernel_px"]
        min_ov = self.pcfg["trajectory_similarity"]["trail_min_overlap_frac"]
        win_f = int(win_m * 60 * self.fps)
        n_frames, n_tracks = pos.shape[:2]
        records = []
        for f in range(n_frames):
            t_sec = f / self.fps
            positions = {}
            for t in range(n_tracks):
                xy = pos[f, t]
                if not np.isnan(xy).any():
                    positions[t] = xy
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
                pa = pos[f_start:f_end:ds, int(a), :]
                pb = pos[f_start:f_end:ds, int(b), :]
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
            pa = pos[::ds, int(a), :]
            pb = pos[::ds, int(b), :]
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
                # Distance accrues only over detected frames; a tracking gap
                # contributes nothing rather than a fabricated zero.
                "cum_distance_px": (
                    sub["velocity_px_s"].fillna(0.0) / self.fps).cumsum(),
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
            det = (sub["detected"].to_numpy(dtype=bool)
                   if "detected" in sub.columns
                   else np.ones(len(sub), dtype=bool))
            n_det = int(det.sum())
            row = {"track_id": t}
            if starting_zones:
                row["starting_zone"] = starting_zones.get(t, "None")
            row["total_distance_px"] = (
                float(cum["cum_distance_px"].iloc[-1]) if len(cum)
                else np.nan)
            row["total_freeze_time_s"] = (
                float(cum["cum_freeze_time_s"].iloc[-1]) if len(cum)
                else np.nan)
            row["total_frames"] = len(sub)
            row["total_frames_detected"] = n_det
            # Every rate/fraction below is scaled by this; a session with 60%
            # coverage cannot be compared to one with 99% without it.
            row["detection_coverage"] = n_det / max(len(sub), 1)
            row["session_duration_s"] = (
                float(sub["time_sec"].max() - sub["time_sec"].min())
                if len(sub) > 1 else np.nan)
            row["mean_velocity_px_s"] = float(
                np.nanmean(sub["velocity_px_s"].to_numpy(dtype=float))
            ) if n_det else np.nan
            row["freeze_frac"] = (
                float(sub["freezing"].to_numpy(dtype=bool)[det].mean())
                if n_det else np.nan)
            fb = bout_stats(sub["freezing"].values)
            row["freeze_bout_count"] = fb["count"]
            row["freeze_mean_duration_s"] = fb["mean_dur"] / self.fps
            row["freeze_max_duration_s"] = fb["max_dur"] / self.fps
            for zname in self.zones:
                in_z = sub["zone"] == zname
                row[f"time_{zname}_s"] = float(in_z.sum()) / self.fps
                # Fraction of *detected* time, so tracking gaps do not read
                # as time spent outside every zone.
                row[f"time_{zname}_frac"] = (
                    float(in_z.to_numpy(dtype=bool)[det].mean())
                    if n_det else np.nan)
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
