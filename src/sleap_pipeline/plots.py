"""Plot generation: trajectories, heatmaps, ethograms, velocity, interanimal."""

import copy
import logging
import traceback
from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize

from sleap_pipeline.coord_transform import CoordTransform
from sleap_pipeline.utils import node_idx

try:
    import imageio
    _IMAGEIO_OK = True
except ImportError:
    _IMAGEIO_OK = False


# ── PlotStyle ────────────────────────────────────────────────────────────────

@dataclass
class PlotStyle:
    dpi: int = 300
    fig_width: float = 10.0
    fig_height: float = 8.0
    font_family: str = "sans-serif"
    font_size_axis_label: int = 11
    font_size_tick: int = 9
    font_size_legend: int = 8
    line_width_track: float = 1.0
    line_width_zone: float = 1.5
    line_width_object: float = 1.5
    track_alpha: float = 0.8
    zone_line_alpha: float = 0.9
    object_line_alpha: float = 0.9
    trajectory_cmap: str = "viridis"
    heatmap_cmap: str = "hot"
    scatter_point_size: float = 1.0
    scatter_alpha: float = 0.03
    background_frame_alpha: float = 0.5
    gif_fps: int = 10
    gif_window_min: int = 5

    @classmethod
    def from_config(cls, cfg: dict) -> "PlotStyle":
        ps = cfg.get("plot_style", {})
        kwargs = {}
        for f in cls.__dataclass_fields__:
            if f in ps:
                kwargs[f] = ps[f]
        return cls(**kwargs)

    def apply(self) -> None:
        plt.rcParams.update({
            "font.family": self.font_family,
            "axes.labelsize": self.font_size_axis_label,
            "xtick.labelsize": self.font_size_tick,
            "ytick.labelsize": self.font_size_tick,
            "legend.fontsize": self.font_size_legend,
            "figure.dpi": self.dpi,
            "savefig.dpi": self.dpi,
            "lines.linewidth": self.line_width_track,
            "axes.spines.top": False,
            "axes.spines.right": False,
        })


# ── Zone / object outline helpers ────────────────────────────────────────────

def draw_zone_outlines(ax, zones, cfg, transform, style,
                       legend_handles=None):
    zone_colours = cfg.get("colours", {}).get("zones", [])
    for i, z in enumerate(zones):
        colour = (zone_colours[i % len(zone_colours)]
                  if zone_colours else f"C{i}")
        c = np.array(z["coordinates"])[:, ::-1]
        xd, yd = transform.to_display(c[:, 0], c[:, 1])
        xs = np.append(xd, xd[0])
        ys = np.append(yd, yd[0])
        ax.plot(xs, ys, color=colour, lw=style.line_width_zone,
                alpha=style.zone_line_alpha, zorder=3)
        if legend_handles is not None:
            legend_handles.append(
                mpatches.Patch(color=colour, label=z["name"],
                               fill=False, linewidth=style.line_width_zone))


def draw_object_outlines(ax, objects, cfg, transform, style,
                         legend_handles=None):
    obj_colours = cfg.get("colours", {}).get("objects", [])
    for i, o in enumerate(objects):
        colour = (obj_colours[i % len(obj_colours)]
                  if obj_colours else f"C{i + 5}")
        c = np.array(o["coordinates"])[:, ::-1]
        xd, yd = transform.to_display(c[:, 0], c[:, 1])
        xs = np.append(xd, xd[0])
        ys = np.append(yd, yd[0])
        ax.plot(xs, ys, color=colour, lw=style.line_width_object,
                alpha=style.object_line_alpha, linestyle="--", zorder=3)
        if legend_handles is not None:
            legend_handles.append(
                mpatches.Patch(color=colour, label=o["name"],
                               fill=False, linewidth=style.line_width_object,
                               linestyle="--"))


# ── PlotGenerator ────────────────────────────────────────────────────────────

class PlotGenerator:
    def __init__(self, dirs, analysis_cfg, pipeline_cfg, node_names,
                 fps, transform, arena_frame, suffix="") -> None:
        self.dirs = dirs
        self.acfg = analysis_cfg
        self.pcfg = pipeline_cfg
        self.node_names = node_names
        self.fps = fps
        self.transform = transform
        self.arena_frame = arena_frame
        self.suffix = suffix
        self.style = PlotStyle.from_config(pipeline_cfg)
        self.style.apply()
        self.zones = analysis_cfg.get("zones", [])
        self.objects = analysis_cfg.get("objects", [])
        self.track_cols = pipeline_cfg.get("colours", {}).get("tracks", [])
        self._ti = node_idx(node_names, "thorax", 0)

    def _tc(self, t):
        return (self.track_cols[t % len(self.track_cols)]
                if self.track_cols else f"C{t}")

    def _xy(self, tracks, t):
        x, y = tracks[:, t, self._ti, 0], tracks[:, t, self._ti, 1]
        return self.transform.to_display(x, y)

    def _save(self, fig, sub_dir, name):
        out = self.dirs[sub_dir] / (name + self.suffix + ".png")
        fig.savefig(out, dpi=self.style.dpi, bbox_inches="tight",
                    facecolor="white")
        plt.close(fig)

    def _add_bg(self, ax):
        if self.arena_frame is None:
            return
        # Always use display dimensions for extent so the background aligns
        # with the axis limits set by _setup_std(), regardless of any
        # rounding differences in the actual frame shape.
        w = self.transform.display_width
        h = self.transform.display_height
        ax.imshow(self.arena_frame, extent=[0, w, h, 0],
                  aspect="auto", alpha=self.style.background_frame_alpha,
                  zorder=0)

    def _setup_std(self, ax, with_bg=False):
        w, h = self.transform.display_width, self.transform.display_height
        ax.set_xlim(0, w)
        ax.set_ylim(h, 0)
        ox = self.transform.crop_x0
        oy = self.transform.crop_y0
        ax.set_xlabel(f"x (px, crop origin x={ox})")
        ax.set_ylabel(f"y (px, crop origin y={oy})")
        if with_bg:
            self._add_bg(ax)

    def _annot(self, ax, handles=None):
        draw_zone_outlines(ax, self.zones, self.pcfg, self.transform,
                           self.style, handles)
        draw_object_outlines(ax, self.objects, self.pcfg, self.transform,
                             self.style, handles)

    def _fig(self):
        return plt.subplots(
            figsize=(self.style.fig_width, self.style.fig_height))

    def _leg(self, ax, handles):
        if handles:
            ax.legend(handles=handles,
                      fontsize=self.style.font_size_legend,
                      loc="upper right")

    # 1. Individual trajectories
    def _trajectory_plots(self, tracks):
        for t in range(tracks.shape[1]):
            col = self._tc(t)
            xd, yd = self._xy(tracks, t)
            mask = ~np.isnan(xd) & ~np.isnan(yd)
            for (with_bg, std, nm) in [
                (False, False, f"track{t}_traj_autozoom"),
                (True, False, f"track{t}_traj_autozoom_bg"),
                (False, True, f"track{t}_traj_std"),
                (True, True, f"track{t}_traj_std_bg"),
            ]:
                fig, ax = self._fig()
                hs = []
                if std:
                    self._setup_std(ax, with_bg=with_bg)
                else:
                    ax.set_xlabel("x (px)")
                    ax.set_ylabel("y (px)")
                    if with_bg:
                        self._add_bg(ax)
                self._annot(ax, hs)
                if mask.sum() > 1:
                    ax.plot(xd[mask], yd[mask], color=col,
                            alpha=self.style.track_alpha,
                            lw=self.style.line_width_track)
                self._leg(ax, hs)
                self._save(fig, "traj", nm)

    # 2. Time-gradient trajectories
    def _gradient_trajectory_plots(self, tracks):
        cmap = plt.get_cmap(self.style.trajectory_cmap)
        for t in range(tracks.shape[1]):
            xd, yd = self._xy(tracks, t)
            mask = ~np.isnan(xd) & ~np.isnan(yd)
            if mask.sum() < 2:
                continue
            xv, yv = xd[mask], yd[mask]
            pts = np.column_stack([xv, yv]).reshape(-1, 1, 2)
            segs = np.concatenate([pts[:-1], pts[1:]], axis=1)
            lc = LineCollection(segs, cmap=cmap, norm=Normalize(0, 1),
                                linewidth=self.style.line_width_track,
                                alpha=self.style.track_alpha)
            lc.set_array(np.linspace(0, 1, len(xv) - 1))
            for (std, nm) in [
                (False, f"track{t}_traj_gradient_autozoom"),
                (True, f"track{t}_traj_gradient_std"),
            ]:
                fig, ax = self._fig()
                hs = []
                if std:
                    self._setup_std(ax)
                else:
                    ax.set_xlabel("x (px)")
                    ax.set_ylabel("y (px)")
                self._annot(ax, hs)
                ax.add_collection(copy.copy(lc))
                cb = fig.colorbar(lc, ax=ax, fraction=0.03, pad=0.04)
                cb.set_label("Time")
                cb.set_ticks([0, .5, 1])
                cb.set_ticklabels(["start", "mid", "end"])
                if not std and mask.sum() > 0:
                    m = 50
                    ax.set_xlim(np.nanmin(xd) - m, np.nanmax(xd) + m)
                    ax.set_ylim(np.nanmax(yd) + m, np.nanmin(yd) - m)
                self._leg(ax, hs)
                self._save(fig, "traj", nm)

    # 3. All-tracks overlay
    def _overlay_plots(self, tracks):
        for (with_bg, nm) in [
            (False, "overlay_std"), (True, "overlay_std_bg"),
        ]:
            fig, ax = self._fig()
            hs = []
            self._setup_std(ax, with_bg=with_bg)
            self._annot(ax, hs)
            for t in range(tracks.shape[1]):
                xd, yd = self._xy(tracks, t)
                mask = ~np.isnan(xd) & ~np.isnan(yd)
                if mask.sum() > 1:
                    l, = ax.plot(
                        xd[mask], yd[mask], color=self._tc(t),
                        alpha=self.style.track_alpha,
                        lw=self.style.line_width_track,
                        label=f"Track {t}")
                    hs.append(l)
            self._leg(ax, hs)
            self._save(fig, "traj", nm)

    # 4. Gradient overlay
    def _gradient_overlay(self, tracks):
        cmap = plt.get_cmap(self.style.trajectory_cmap)
        fig, ax = self._fig()
        hs = []
        self._setup_std(ax)
        self._annot(ax, hs)
        for t in range(tracks.shape[1]):
            xd, yd = self._xy(tracks, t)
            mask = ~np.isnan(xd) & ~np.isnan(yd)
            if mask.sum() < 2:
                continue
            xv, yv = xd[mask], yd[mask]
            pts = np.column_stack([xv, yv]).reshape(-1, 1, 2)
            segs = np.concatenate([pts[:-1], pts[1:]], axis=1)
            lc = LineCollection(segs, cmap=cmap, norm=Normalize(0, 1),
                                linewidth=self.style.line_width_track,
                                alpha=self.style.track_alpha)
            lc.set_array(np.linspace(0, 1, len(xv) - 1))
            ax.add_collection(copy.copy(lc))
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=Normalize(0, 1))
        sm.set_array([])
        cb = fig.colorbar(sm, ax=ax, fraction=0.03, pad=0.04)
        cb.set_label("Time")
        cb.set_ticks([0, .5, 1])
        cb.set_ticklabels(["start", "mid", "end"])
        self._leg(ax, hs)
        self._save(fig, "traj", "overlay_gradient_std")

    # 5. Dwell heatmaps
    def _heatmap_plots(self, tracks):
        w, h = self.transform.display_width, self.transform.display_height
        bin_sz = 10
        fps = self.fps

        def _plot(positions, nm, with_bg=False):
            valid = positions[~np.isnan(positions[:, 0])]
            if len(valid) < 10:
                return
            bins_x = max(1, w // bin_sz)
            bins_y = max(1, h // bin_sz)
            hm, _, _ = np.histogram2d(
                valid[:, 0], valid[:, 1],
                bins=[bins_x, bins_y], range=[[0, w], [0, h]])
            hm_min = hm / (fps * 60.0)
            vmax = (np.percentile(hm_min[hm_min > 0], 95)
                    if (hm_min > 0).any() else 1.0)
            vmax = max(vmax, 1e-6)
            fig, ax = self._fig()
            ax.set_facecolor("white")
            if with_bg:
                self._add_bg(ax)
            hm_alpha = 0.7 if with_bg else 1.0
            im = ax.imshow(
                hm_min.T, origin="upper", cmap="YlOrRd",
                vmin=0, vmax=vmax, extent=[0, w, h, 0], aspect="equal",
                alpha=hm_alpha, zorder=1)
            fig.colorbar(im, ax=ax, fraction=0.03, pad=0.04,
                         label="Time spent (min)")
            self._annot(ax)
            self._setup_std(ax)
            self._save(fig, "heatmaps", nm)

        for t in range(tracks.shape[1]):
            xd, yd = self._xy(tracks, t)
            pos = np.column_stack([xd, yd])
            _plot(pos, f"track{t}_heatmap")
            _plot(pos, f"track{t}_heatmap_bg", with_bg=True)

        all_pos = []
        for t in range(tracks.shape[1]):
            xd, yd = self._xy(tracks, t)
            all_pos.append(np.column_stack([xd, yd]))
        combined = np.vstack(all_pos)
        _plot(combined, "all_heatmap")
        _plot(combined, "all_heatmap_bg", with_bg=True)

    # 6. Temporal scatter
    def _temporal_scatter(self, tracks):
        cmap = plt.get_cmap(self.style.trajectory_cmap)
        nf = tracks.shape[0]

        def _plot(pt_arr, nm):
            valid = pt_arr[~np.isnan(pt_arr[:, 0])]
            if len(valid) < 10:
                return
            fig, ax = self._fig()
            ax.set_facecolor("white")
            ax.scatter(valid[:, 0], valid[:, 1], c=cmap(valid[:, 2]),
                       s=self.style.scatter_point_size,
                       alpha=self.style.scatter_alpha,
                       linewidths=0, rasterized=True)
            sm = plt.cm.ScalarMappable(cmap=cmap, norm=Normalize(0, 1))
            sm.set_array([])
            cb = fig.colorbar(sm, ax=ax, fraction=0.03, pad=0.04)
            cb.set_label("Time")
            cb.set_ticks([0, .5, 1])
            cb.set_ticklabels(["start", "mid", "end"])
            hs = []
            self._annot(ax, hs)
            self._setup_std(ax)
            self._leg(ax, hs)
            self._save(fig, "heatmaps", nm)

        tn = np.linspace(0, 1, nf)
        for t in range(tracks.shape[1]):
            xd, yd = self._xy(tracks, t)
            _plot(np.column_stack([xd, yd, tn]),
                  f"track{t}_temporal_scatter")
        all_pt = []
        for t in range(tracks.shape[1]):
            xd, yd = self._xy(tracks, t)
            all_pt.append(np.column_stack([xd, yd, tn]))
        _plot(np.vstack(all_pt), "all_temporal_scatter")

    # 7. Ethogram
    def _ethogram(self, metrics_df):
        if metrics_df.empty:
            return
        zone_names = [z["name"] for z in self.zones] + ["None"]
        zone_cmap = plt.cm.get_cmap("tab20", len(zone_names))
        zone_to_id = {z: i for i, z in enumerate(zone_names)}
        zone_rgba = [zone_cmap(i) for i in range(len(zone_names))]
        track_ids = sorted(metrics_df["track_id"].unique())
        nt = len(track_ids)
        max_time_min = metrics_df["time_sec"].max() / 60.0

        fig, ax = plt.subplots(
            figsize=(7.0, max(1.5, nt * 0.35 + 0.8)))

        for ri, t in enumerate(track_ids):
            sub = metrics_df[metrics_df["track_id"] == t].sort_values(
                "time_sec")
            times = sub["time_sec"].values / 60.0
            zones = sub["zone"].values
            if len(times) == 0:
                continue
            starts = [0]
            cz = zones[0]
            for k in range(1, len(zones)):
                if zones[k] != cz:
                    starts.append(k)
                    cz = zones[k]
            starts.append(len(zones))
            for k in range(len(starts) - 1):
                s, e = starts[k], starts[k + 1]
                colour = zone_rgba[zone_to_id.get(
                    zones[s], len(zone_names) - 1)]
                t0 = times[s]
                t1 = times[e - 1] + 1.0 / (self.fps * 60.0)
                ax.barh(ri, t1 - t0, left=t0, height=0.8,
                        color=colour, linewidth=0)

        handles = [
            plt.Rectangle((0, 0), 1, 1, color=zone_rgba[zone_to_id[z]],
                           label=z)
            for z in zone_names
        ]
        ax.legend(handles=handles, fontsize=self.style.font_size_legend,
                  loc="upper right", framealpha=0.8)
        ax.set_yticks(range(nt))
        ax.set_yticklabels([f"Track {t}" for t in track_ids])
        ax.set_xlabel("Time (min)")
        ax.set_xlim(0, max_time_min)

        if max_time_min <= 60:
            tick_step = 10
        elif max_time_min <= 180:
            tick_step = 30
        else:
            tick_step = 60
        ax.set_xticks(np.arange(0, max_time_min + tick_step, tick_step))
        self._save(fig, "ethogram", "ethogram")

    # 8. Velocity profiles
    def _velocity_profiles(self, metrics_df):
        if metrics_df.empty:
            return
        fvt = self.pcfg.get("metrics", {}).get("freeze_vel_thresh", 1.0)

        for t in sorted(metrics_df["track_id"].unique()):
            sub = metrics_df[metrics_df["track_id"] == t].sort_values(
                "time_sec")
            time_min = sub["time_sec"].values / 60.0
            vel = sub["velocity_px_s"].values
            frz = sub["freezing"].values

            fig, ax = plt.subplots(figsize=(7.0, 2.5))

            fstarts = np.where(np.diff(frz.astype(int)) == 1)[0]
            fends = np.where(np.diff(frz.astype(int)) == -1)[0]
            if len(frz) > 0 and frz[0]:
                fstarts = np.concatenate([[0], fstarts])
            if len(frz) > 0 and frz[-1]:
                fends = np.concatenate([fends, [len(frz) - 1]])
            for s, e in zip(fstarts, fends):
                if s < len(time_min) and e < len(time_min):
                    ax.axvspan(time_min[s], time_min[e],
                               color="steelblue", alpha=0.2, linewidth=0)

            n_pts = len(time_min)
            max_plot_pts = 50_000
            if n_pts > max_plot_pts:
                step = n_pts // max_plot_pts
                ax.plot(time_min[::step], vel[::step],
                        color="black", lw=0.5)
            else:
                ax.plot(time_min, vel, color="black", lw=0.7)

            ax.axhline(fvt, color="red", ls="--", lw=1,
                       label=f"freeze threshold ({fvt} px/s)")
            ax.set_xlabel("Time (min)")
            ax.set_ylabel("Velocity (px/s)")
            if len(time_min):
                ax.set_xlim(time_min.min(), time_min.max())
                t_range = time_min.max() - time_min.min()
                if t_range <= 60:
                    tick_step = 10
                elif t_range <= 180:
                    tick_step = 30
                else:
                    tick_step = 60
                ax.set_xticks(np.arange(
                    int(time_min.min() // tick_step) * tick_step,
                    time_min.max() + tick_step, tick_step))
            ax.legend(fontsize=self.style.font_size_legend)
            self._save(fig, "velocity", f"track{t}_velocity")

    # 9. Velocity overlay (all tracks + mean)
    def _velocity_overlay(self, metrics_df):
        if metrics_df.empty:
            return
        fvt = self.pcfg.get("metrics", {}).get("freeze_vel_thresh", 1.0)
        track_ids = sorted(metrics_df["track_id"].unique())

        fig, ax = plt.subplots(figsize=(7.0, 3.0))
        for t in track_ids:
            sub = metrics_df[metrics_df["track_id"] == t].sort_values(
                "time_sec")
            time_min = sub["time_sec"].values / 60.0
            vel = sub["velocity_px_s"].values
            n_pts = len(time_min)
            step = max(1, n_pts // 50_000)
            ax.plot(time_min[::step], vel[::step], color=self._tc(t),
                    lw=0.5, alpha=0.6, label=f"Track {t}")

        # Mean velocity across all tracks per frame
        grp = (metrics_df.groupby("frame")["velocity_px_s"]
               .mean().reset_index())
        grp["time_min"] = grp["frame"] / self.fps / 60.0
        grp = grp.sort_values("time_min")
        n_pts = len(grp)
        step = max(1, n_pts // 50_000)
        ax.plot(grp["time_min"].values[::step],
                grp["velocity_px_s"].values[::step],
                color="black", lw=1.2, alpha=0.9, label="Mean")

        ax.axhline(fvt, color="red", ls="--", lw=1,
                   label=f"freeze thresh ({fvt} px/s)")
        ax.set_xlabel("Time (min)")
        ax.set_ylabel("Velocity (px/s)")
        if not grp.empty:
            ax.set_xlim(grp["time_min"].min(), grp["time_min"].max())
        ax.legend(fontsize=self.style.font_size_legend, loc="upper right")
        self._save(fig, "velocity", "velocity_overlay")

    # 10. Rolling metric plots
    def _rolling_plots(self, rolling_df):
        if rolling_df.empty:
            return
        track_ids = sorted(rolling_df["track_id"].unique())
        fvt = self.pcfg.get("metrics", {}).get("freeze_vel_thresh", 1.0)

        def _time_axis(ax, time_min):
            if len(time_min) == 0:
                return
            ax.set_xlim(time_min.min(), time_min.max())
            t_range = time_min.max() - time_min.min()
            tick_step = 10 if t_range <= 60 else (30 if t_range <= 180 else 60)
            ax.set_xticks(np.arange(
                int(time_min.min() // tick_step) * tick_step,
                time_min.max() + tick_step, tick_step))
            ax.set_xlabel("Time (min)")

        # Per-track rolling velocity
        for t in track_ids:
            sub = rolling_df[rolling_df["track_id"] == t].sort_values(
                "time_sec")
            time_min = sub["time_sec"].values / 60.0
            fig, ax = plt.subplots(figsize=(7.0, 2.5))
            ax.plot(time_min, sub["avg_vel"].values, color="black", lw=0.7)
            ax.axhline(fvt, color="red", ls="--", lw=1,
                       label=f"freeze thresh ({fvt} px/s)")
            ax.set_ylabel("Rolling avg velocity (px/s)")
            _time_axis(ax, time_min)
            ax.legend(fontsize=self.style.font_size_legend)
            self._save(fig, "rolling", f"track{t}_rolling_velocity")

        # Per-track rolling freeze fraction
        for t in track_ids:
            sub = rolling_df[rolling_df["track_id"] == t].sort_values(
                "time_sec")
            time_min = sub["time_sec"].values / 60.0
            fig, ax = plt.subplots(figsize=(7.0, 2.5))
            ax.fill_between(time_min, sub["avg_freeze"].values,
                            color="steelblue", alpha=0.4)
            ax.plot(time_min, sub["avg_freeze"].values,
                    color="steelblue", lw=0.7)
            ax.set_ylabel("Rolling freeze fraction")
            ax.set_ylim(0, 1)
            _time_axis(ax, time_min)
            self._save(fig, "rolling", f"track{t}_rolling_freeze")

        # Overlay rolling velocity (all tracks + mean)
        fig, ax = plt.subplots(figsize=(7.0, 3.0))
        all_time = []
        for t in track_ids:
            sub = rolling_df[rolling_df["track_id"] == t].sort_values(
                "time_sec")
            time_min = sub["time_sec"].values / 60.0
            ax.plot(time_min, sub["avg_vel"].values, color=self._tc(t),
                    lw=0.7, alpha=0.6, label=f"Track {t}")
            all_time.append(time_min)
        grp = (rolling_df.groupby("frame")["avg_vel"]
               .mean().reset_index())
        grp_time = rolling_df.groupby("frame")["time_sec"].first()
        grp = grp.join(grp_time, on="frame")
        grp["time_min"] = grp["time_sec"] / 60.0
        grp = grp.sort_values("time_min")
        ax.plot(grp["time_min"].values, grp["avg_vel"].values,
                color="black", lw=1.2, label="Mean")
        ax.axhline(fvt, color="red", ls="--", lw=1)
        ax.set_ylabel("Rolling avg velocity (px/s)")
        if len(all_time) > 0:
            cat = np.concatenate(all_time)
            _time_axis(ax, cat)
        ax.legend(fontsize=self.style.font_size_legend, loc="upper right")
        self._save(fig, "rolling", "rolling_velocity_overlay")

        # Overlay rolling freeze (all tracks + mean)
        fig, ax = plt.subplots(figsize=(7.0, 3.0))
        for t in track_ids:
            sub = rolling_df[rolling_df["track_id"] == t].sort_values(
                "time_sec")
            time_min = sub["time_sec"].values / 60.0
            ax.plot(time_min, sub["avg_freeze"].values, color=self._tc(t),
                    lw=0.7, alpha=0.6, label=f"Track {t}")
        grp2 = (rolling_df.groupby("frame")["avg_freeze"]
                .mean().reset_index())
        grp2_time = rolling_df.groupby("frame")["time_sec"].first()
        grp2 = grp2.join(grp2_time, on="frame")
        grp2["time_min"] = grp2["time_sec"] / 60.0
        grp2 = grp2.sort_values("time_min")
        ax.plot(grp2["time_min"].values, grp2["avg_freeze"].values,
                color="black", lw=1.2, label="Mean")
        ax.set_ylabel("Rolling freeze fraction")
        ax.set_ylim(0, 1)
        if len(all_time) > 0:
            _time_axis(ax, np.concatenate(all_time))
        ax.legend(fontsize=self.style.font_size_legend, loc="upper right")
        self._save(fig, "rolling", "rolling_freeze_overlay")

        # Per-track rolling angular velocity
        if "avg_ang_vel" in rolling_df.columns:
            for t in track_ids:
                sub = rolling_df[rolling_df["track_id"] == t].sort_values(
                    "time_sec")
                time_min = sub["time_sec"].values / 60.0
                fig, ax = plt.subplots(figsize=(7.0, 2.5))
                ax.plot(time_min, sub["avg_ang_vel"].values,
                        color="black", lw=0.7)
                ax.set_ylabel("Rolling avg angular vel (deg/s)")
                _time_axis(ax, time_min)
                self._save(fig, "rolling", f"track{t}_rolling_angular_vel")

    # 11. Cumulative metric plots
    def _cumulative_plots(self, cumulative_df):
        if cumulative_df.empty:
            return
        track_ids = sorted(cumulative_df["track_id"].unique())

        def _time_axis(ax, time_min):
            if len(time_min) == 0:
                return
            ax.set_xlim(time_min.min(), time_min.max())
            t_range = time_min.max() - time_min.min()
            tick_step = 10 if t_range <= 60 else (30 if t_range <= 180 else 60)
            ax.set_xticks(np.arange(
                int(time_min.min() // tick_step) * tick_step,
                time_min.max() + tick_step, tick_step))
            ax.set_xlabel("Time (min)")

        # --- Cumulative distance ---
        # Per-track
        for t in track_ids:
            sub = cumulative_df[cumulative_df["track_id"] == t].sort_values(
                "time_sec")
            time_min = sub["time_sec"].values / 60.0
            fig, ax = plt.subplots(figsize=(7.0, 2.5))
            ax.plot(time_min, sub["cum_distance_px"].values,
                    color=self._tc(t), lw=1.0)
            ax.set_ylabel("Cumulative distance (px)")
            _time_axis(ax, time_min)
            self._save(fig, "cumulative", f"track{t}_cum_distance")

        # Overlay
        fig, ax = plt.subplots(figsize=(7.0, 3.0))
        all_time = []
        for t in track_ids:
            sub = cumulative_df[cumulative_df["track_id"] == t].sort_values(
                "time_sec")
            time_min = sub["time_sec"].values / 60.0
            ax.plot(time_min, sub["cum_distance_px"].values,
                    color=self._tc(t), lw=1.0, label=f"Track {t}")
            all_time.append(time_min)
        ax.set_ylabel("Cumulative distance (px)")
        if all_time:
            _time_axis(ax, np.concatenate(all_time))
        ax.legend(fontsize=self.style.font_size_legend, loc="upper left")
        self._save(fig, "cumulative", "cum_distance_overlay")

        # --- Cumulative freeze time ---
        # Per-track
        for t in track_ids:
            sub = cumulative_df[cumulative_df["track_id"] == t].sort_values(
                "time_sec")
            time_min = sub["time_sec"].values / 60.0
            fig, ax = plt.subplots(figsize=(7.0, 2.5))
            ax.plot(time_min, sub["cum_freeze_time_s"].values / 60.0,
                    color="steelblue", lw=1.0)
            ax.set_ylabel("Cumulative freeze time (min)")
            _time_axis(ax, time_min)
            self._save(fig, "cumulative", f"track{t}_cum_freeze")

        # Overlay
        fig, ax = plt.subplots(figsize=(7.0, 3.0))
        for t in track_ids:
            sub = cumulative_df[cumulative_df["track_id"] == t].sort_values(
                "time_sec")
            time_min = sub["time_sec"].values / 60.0
            ax.plot(time_min, sub["cum_freeze_time_s"].values / 60.0,
                    color=self._tc(t), lw=1.0, label=f"Track {t}")
        ax.set_ylabel("Cumulative freeze time (min)")
        if all_time:
            _time_axis(ax, np.concatenate(all_time))
        ax.legend(fontsize=self.style.font_size_legend, loc="upper left")
        self._save(fig, "cumulative", "cum_freeze_overlay")

        # --- Cumulative zone time (one plot per zone) ---
        zone_cols = [c for c in cumulative_df.columns
                     if c.startswith("cum_time_") and c.endswith("_s")]
        for zcol in zone_cols:
            zname = zcol.replace("cum_time_", "").replace("_s", "")
            # Per-track
            for t in track_ids:
                sub = cumulative_df[
                    cumulative_df["track_id"] == t].sort_values("time_sec")
                time_min = sub["time_sec"].values / 60.0
                fig, ax = plt.subplots(figsize=(7.0, 2.5))
                ax.plot(time_min, sub[zcol].values / 60.0,
                        color=self._tc(t), lw=1.0)
                ax.set_ylabel(f"Cumulative time in {zname} (min)")
                _time_axis(ax, time_min)
                self._save(fig, "cumulative",
                           f"track{t}_cum_zone_{zname}")

            # Overlay
            fig, ax = plt.subplots(figsize=(7.0, 3.0))
            for t in track_ids:
                sub = cumulative_df[
                    cumulative_df["track_id"] == t].sort_values("time_sec")
                time_min = sub["time_sec"].values / 60.0
                ax.plot(time_min, sub[zcol].values / 60.0,
                        color=self._tc(t), lw=1.0, label=f"Track {t}")
            ax.set_ylabel(f"Cumulative time in {zname} (min)")
            if all_time:
                _time_axis(ax, np.concatenate(all_time))
            ax.legend(fontsize=self.style.font_size_legend, loc="upper left")
            self._save(fig, "cumulative", f"cum_zone_{zname}_overlay")

        # --- Cumulative interaction time (one plot per object) ---
        int_cols = [c for c in cumulative_df.columns
                    if c.startswith("cum_interaction_") and c.endswith("_s")]
        for icol in int_cols:
            oname = icol.replace("cum_interaction_", "").replace("_s", "")
            # Per-track
            for t in track_ids:
                sub = cumulative_df[
                    cumulative_df["track_id"] == t].sort_values("time_sec")
                time_min = sub["time_sec"].values / 60.0
                fig, ax = plt.subplots(figsize=(7.0, 2.5))
                ax.plot(time_min, sub[icol].values / 60.0,
                        color=self._tc(t), lw=1.0)
                ax.set_ylabel(f"Cumulative interaction {oname} (min)")
                _time_axis(ax, time_min)
                self._save(fig, "cumulative",
                           f"track{t}_cum_interaction_{oname}")

            # Overlay
            fig, ax = plt.subplots(figsize=(7.0, 3.0))
            for t in track_ids:
                sub = cumulative_df[
                    cumulative_df["track_id"] == t].sort_values("time_sec")
                time_min = sub["time_sec"].values / 60.0
                ax.plot(time_min, sub[icol].values / 60.0,
                        color=self._tc(t), lw=1.0, label=f"Track {t}")
            ax.set_ylabel(f"Cumulative interaction {oname} (min)")
            if all_time:
                _time_axis(ax, np.concatenate(all_time))
            ax.legend(fontsize=self.style.font_size_legend, loc="upper left")
            self._save(fig, "cumulative",
                       f"cum_interaction_{oname}_overlay")

    # 12. Inter-animal plots
    def _interanimal_plots(self, ia_df: pd.DataFrame) -> None:
        if ia_df.empty:
            return
        pairs = ia_df[["track_a", "track_b"]].drop_duplicates().values.tolist()
        n_pairs = len(pairs)
        if n_pairs == 0:
            return
        pair_labels = [f"T{a}-T{b}" for a, b in pairs]
        ia_df = ia_df.copy()
        ia_df["time_min"] = ia_df["time_sec"] / 60.0
        max_t_min = float(ia_df["time_min"].max())
        prox_thresh = self.pcfg.get("metrics", {}).get(
            "interaction_vicinity_px", 50.0)
        fig_w = 7.0

        # 1. Proximity raster
        fig, ax = plt.subplots(
            figsize=(fig_w, max(3, n_pairs * 0.6 + 1)))
        close_colour = "#e6194b"
        far_colour = "#dddddd"
        for ri, (a, b) in enumerate(pairs):
            sub = ia_df[(ia_df["track_a"] == a) & (ia_df["track_b"] == b)
                        ].sort_values("time_min")
            if sub.empty:
                continue
            times = sub["time_min"].values
            close = (sub["distance_px"].values < prox_thresh)
            states = close.astype(int)
            changes = np.where(
                np.diff(states, prepend=states[0] + 1,
                        append=states[-1] + 1))[0]
            for k in range(len(changes) - 1):
                s, e = changes[k], changes[k + 1]
                is_close = bool(states[s])
                t0 = times[s]
                t1 = times[min(e, len(times) - 1)]
                ax.barh(ri, t1 - t0, left=t0, height=0.7,
                        color=close_colour if is_close else far_colour,
                        linewidth=0)
        ax.set_yticks(range(n_pairs))
        ax.set_yticklabels(pair_labels, fontsize=self.style.font_size_tick)
        ax.set_xlabel("Time (min)")
        ax.set_xlim(0, max_t_min)
        from matplotlib.patches import Patch
        ax.legend(
            handles=[
                Patch(color=close_colour,
                      label=f"< {prox_thresh:.0f} px"),
                Patch(color=far_colour,
                      label=f">= {prox_thresh:.0f} px"),
            ],
            fontsize=self.style.font_size_legend, loc="upper right")
        self._save(fig, "interanimal", "proximity_raster")

        # 2. Distance heatmap
        bin_min = max(0.5, min(1.0, max_t_min / 30))
        n_bins = max(1, int(np.ceil(max_t_min / bin_min)))
        bin_edges = np.linspace(0, max_t_min, n_bins + 1)
        dist_matrix = np.full((n_pairs, n_bins), np.nan)
        for pi, (a, b) in enumerate(pairs):
            sub = ia_df[(ia_df["track_a"] == a) & (ia_df["track_b"] == b)
                        ].sort_values("time_min")
            if sub.empty:
                continue
            for bi in range(n_bins):
                mask = ((sub["time_min"] >= bin_edges[bi])
                        & (sub["time_min"] < bin_edges[bi + 1]))
                if mask.sum() > 0:
                    dist_matrix[pi, bi] = sub.loc[
                        mask, "distance_px"].mean()
        fig, ax = plt.subplots(
            figsize=(fig_w, max(3, n_pairs * 0.5 + 1)))
        ax.set_facecolor("white")
        vmax_d = (np.nanpercentile(dist_matrix, 95)
                  if not np.all(np.isnan(dist_matrix)) else 1.0)
        im = ax.imshow(
            dist_matrix, aspect="auto", origin="upper",
            cmap="RdYlGn_r", vmin=0, vmax=max(vmax_d, 1.0),
            extent=[0, max_t_min, n_pairs, 0])
        fig.colorbar(im, ax=ax, fraction=0.03, pad=0.04,
                     label="Mean distance (px)")
        ax.set_yticks(np.arange(n_pairs) + 0.5)
        ax.set_yticklabels(pair_labels, fontsize=self.style.font_size_tick)
        ax.set_xlabel("Time (min)")
        self._save(fig, "interanimal", "distance_heatmap")

        # 3. Group summary
        grp = ia_df.drop_duplicates("frame").sort_values("time_min")
        if not grp.empty:
            fig, ax = plt.subplots(
                figsize=(fig_w, max(4, self.style.fig_height // 2)))
            ax.plot(grp["time_min"], grp["group_mean_dist"],
                    color="#1f77b4", lw=1.2, label="Group mean distance")
            ax.plot(grp["time_min"], grp["group_min_dist"],
                    color="#d62728", lw=1.2, linestyle="--",
                    label="Group min distance")
            ax.axhline(prox_thresh, color="gray", lw=0.8, ls=":",
                       label=f"proximity threshold ({prox_thresh:.0f} px)")
            ax.set_xlabel("Time (min)")
            ax.set_ylabel("Distance (px)")
            ax.set_xlim(0, max_t_min)
            ax.legend(fontsize=self.style.font_size_legend)
            self._save(fig, "interanimal", "group_distances")

        # 4. Trail similarity heatmap
        if ("trail_overlap_ab" in ia_df.columns
                and ia_df["trail_overlap_ab"].notna().any()):
            sim_matrix = np.full((n_pairs, n_bins), np.nan)
            for pi, (a, b) in enumerate(pairs):
                sub = ia_df[
                    (ia_df["track_a"] == a) & (ia_df["track_b"] == b)
                ].sort_values("time_min")
                if sub.empty or sub["trail_overlap_ab"].isna().all():
                    continue
                overlap = sub[
                    ["trail_overlap_ab", "trail_overlap_ba"]].max(axis=1)
                for bi in range(n_bins):
                    mask = ((sub["time_min"] >= bin_edges[bi])
                            & (sub["time_min"] < bin_edges[bi + 1]))
                    if mask.sum() > 0 and overlap[mask].notna().any():
                        sim_matrix[pi, bi] = overlap[mask].mean()
            if not np.all(np.isnan(sim_matrix)):
                thresh = self.pcfg.get("trajectory_similarity", {}).get(
                    "trail_min_overlap_frac", 0.3)
                fig, ax = plt.subplots(
                    figsize=(fig_w, max(3, n_pairs * 0.5 + 1)))
                ax.set_facecolor("white")
                im = ax.imshow(
                    sim_matrix, aspect="auto", origin="upper",
                    cmap="hot", vmin=0, vmax=1,
                    extent=[0, max_t_min, n_pairs, 0])
                fig.colorbar(im, ax=ax, fraction=0.03, pad=0.04,
                             label="Trail overlap (0-1)")
                ax.text(0.01, -0.12,
                        f"Following threshold: {thresh:.2f}",
                        transform=ax.transAxes,
                        fontsize=self.style.font_size_legend - 1,
                        color="gray")
                ax.set_yticks(np.arange(n_pairs) + 0.5)
                ax.set_yticklabels(pair_labels,
                                   fontsize=self.style.font_size_tick)
                ax.set_xlabel("Time (min)")
                self._save(fig, "interanimal", "trail_similarity_heatmap")

    def generate_all(self, tracks, metrics_df, interanimal_df=None,
                      rolling_df=None, cumulative_df=None):
        jobs = [
            ("trajectory plots", lambda: self._trajectory_plots(tracks)),
            ("gradient trajectory plots",
             lambda: self._gradient_trajectory_plots(tracks)),
            ("overlay plots", lambda: self._overlay_plots(tracks)),
            ("gradient overlay", lambda: self._gradient_overlay(tracks)),
            ("heatmap plots", lambda: self._heatmap_plots(tracks)),
            ("temporal scatter", lambda: self._temporal_scatter(tracks)),
            ("ethogram", lambda: self._ethogram(metrics_df)),
            ("velocity profiles",
             lambda: self._velocity_profiles(metrics_df)),
            ("velocity overlay",
             lambda: self._velocity_overlay(metrics_df)),
        ]
        if rolling_df is not None and not rolling_df.empty:
            jobs.append(
                ("rolling plots",
                 lambda: self._rolling_plots(rolling_df)))
        if cumulative_df is not None and not cumulative_df.empty:
            jobs.append(
                ("cumulative plots",
                 lambda: self._cumulative_plots(cumulative_df)))
        if interanimal_df is not None and not interanimal_df.empty:
            jobs.append(
                ("interanimal plots",
                 lambda: self._interanimal_plots(interanimal_df)))
        for nm, fn in jobs:
            try:
                fn()
                logging.info(f"  Plot done: {nm}")
            except Exception as e:
                logging.error(
                    f"  Plot FAILED ({nm}): {e}\n{traceback.format_exc()}")

    def generate_gif(self, tracks):
        if not _IMAGEIO_OK:
            logging.warning(
                "imageio not available -- skipping animated GIF.")
            return
        try:
            self._animated_heatmap_gif(tracks)
        except Exception as e:
            logging.error(f"GIF failed: {e}")

    def _animated_heatmap_gif(self, tracks):
        nf = tracks.shape[0]
        raw_win_f = int(self.style.gif_window_min * 60 * self.fps)
        win_f = min(raw_win_f, nf)
        step = max(1, win_f // 20)
        w, h = self.transform.display_width, self.transform.display_height
        bin_sz = 10
        out = self.dirs["heatmaps"] / f"animated_heatmap{self.suffix}.gif"

        if w <= 0 or h <= 0:
            logging.warning(
                "GIF skipped: display dimensions are zero.")
            return

        frames_gif = []
        for f_end in range(step, nf + step, step):
            f_end = min(f_end, nf)
            f_start = max(0, f_end - win_f)
            cx, cy = [], []
            for t in range(tracks.shape[1]):
                xd, yd = self._xy(tracks, t)
                cx.append(xd[f_start:f_end])
                cy.append(yd[f_start:f_end])
            cxa = np.concatenate(cx)
            cya = np.concatenate(cy)
            valid = ~np.isnan(cxa) & ~np.isnan(cya)
            if valid.sum() < 5:
                continue
            hm, _, _ = np.histogram2d(
                cxa[valid], cya[valid],
                bins=[max(1, w // bin_sz), max(1, h // bin_sz)],
                range=[[0, w], [0, h]])
            hm_min = hm / (self.fps * 60.0)
            vmax = (np.percentile(hm_min[hm_min > 0], 95)
                    if (hm_min > 0).any() else 1e-6)
            fig, ax = plt.subplots(figsize=(6, 5))
            ax.set_facecolor("white")
            ax.imshow(hm_min.T, origin="upper", cmap="YlOrRd",
                      vmin=0, vmax=max(vmax, 1e-6),
                      extent=[0, w, h, 0], aspect="equal")
            ax.set_xlabel("x (px)")
            ax.set_ylabel("y (px)")
            current_min = min(f_end, nf) / (self.fps * 60.0)
            ax.text(0.02, 0.97, f"{current_min:.1f} min",
                    transform=ax.transAxes, fontsize=9,
                    fontweight="bold", color="black", va="top", ha="left",
                    bbox=dict(boxstyle="round,pad=0.25", fc="white",
                              ec="#aaaaaa", alpha=0.85))
            fig.canvas.draw()
            buf = fig.canvas.buffer_rgba()
            rgba = np.asarray(buf)
            frames_gif.append(rgba[:, :, :3].copy())
            plt.close(fig)
            if f_end >= nf:
                break

        if frames_gif:
            imageio.mimsave(str(out), frames_gif,
                            fps=self.style.gif_fps, loop=0)
            logging.info(
                f"Saved animated GIF -> {out.name} "
                f"({len(frames_gif)} frames)")
