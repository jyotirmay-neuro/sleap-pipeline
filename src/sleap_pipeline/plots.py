"""Figure generation for a single tracking session.

Design rules, applied to every figure here:

**One figure per question.**  A faceted figure that puts all animals on a
shared scale answers "how do they differ"; N separate single-animal PNGs do
not, because the reader cannot hold two files side by side and the axes rarely
match.  Earlier revisions of this module emitted roughly 150 PNGs per session
(four variants of every trajectory, per animal) totalling hundreds of
megabytes; nothing in that pile answered a question that the twelve figures
below do not.

**Shared scales.**  Every facet of a comparison figure uses the same colour
limits and the same axis limits.  A per-panel 95th-percentile normalisation
makes two animals look identical when one moved ten times as much.

**Colour by job.**  Identity uses the categorical palette, magnitude uses a
single-hue sequential ramp, signed quantities use a diverging ramp with a
neutral midpoint.  See :mod:`sleap_pipeline.palette`.

**Show the missing data.**  Tracking gaps are drawn, never silently treated as
zero, so a reader can tell "the animal was still" from "the tracker lost it".

**Density, honestly.**  A 90 000-sample speed trace has more samples than the
figure has pixels.  Plain decimation drops the peaks; these figures draw a
min/max envelope plus a rolling median, so nothing is invented and nothing
extreme is hidden.
"""

from __future__ import annotations

import logging
import traceback
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize, TwoSlopeNorm

from sleap_pipeline import palette as P
from sleap_pipeline.coord_transform import CoordTransform


try:
    import imageio
    _IMAGEIO_OK = True
except ImportError:
    _IMAGEIO_OK = False

try:
    from scipy.ndimage import gaussian_filter
    _SCIPY_OK = True
except ImportError:
    _SCIPY_OK = False


# ── PlotStyle ────────────────────────────────────────────────────────────────

@dataclass
class PlotStyle:
    # 150 dpi keeps a full-width figure legible on screen and in a notebook at
    # a fraction of the file size; 300 dpi rasters of dense trajectories ran to
    # 5 MB each. Raise it for camera-ready output.
    dpi: int = 150
    fig_width: float = 10.0
    fig_height: float = 8.0
    font_family: str = "sans-serif"
    font_size_title: int = 11
    font_size_axis_label: int = 10
    font_size_tick: int = 9
    font_size_legend: int = 9
    line_width_track: float = 1.0
    line_width_zone: float = 1.0
    line_width_object: float = 1.0
    track_alpha: float = 0.85
    zone_line_alpha: float = 0.9
    object_line_alpha: float = 0.9
    trajectory_cmap: str = "viridis"
    heatmap_smooth_px: float = 1.2
    occupancy_bin_px: int = 10
    background_frame_alpha: float = 0.35
    max_facet_cols: int = 3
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
            "axes.titlesize": self.font_size_title,
            "axes.labelsize": self.font_size_axis_label,
            "xtick.labelsize": self.font_size_tick,
            "ytick.labelsize": self.font_size_tick,
            "legend.fontsize": self.font_size_legend,
            "figure.dpi": self.dpi,
            "savefig.dpi": self.dpi,
            "lines.linewidth": self.line_width_track,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": P.INK_MUTED,
            "axes.labelcolor": P.INK,
            "text.color": P.INK,
            "xtick.color": P.INK_MUTED,
            "ytick.color": P.INK_MUTED,
            # Solid hairline grid, one shade off the surface. Dashed gridlines
            # read as "threshold" or "projection" when they are just a grid.
            "grid.color": P.GRID,
            "grid.linewidth": 0.6,
            "grid.linestyle": "-",
            "legend.frameon": False,
            "figure.facecolor": P.SURFACE,
            "axes.facecolor": P.SURFACE,
        })


# ── Small helpers ────────────────────────────────────────────────────────────

def runs(mask: np.ndarray) -> List[Tuple[int, int]]:
    """Return ``[(start, stop), ...]`` half-open index ranges of ``True`` runs."""
    mask = np.asarray(mask, dtype=bool)
    if mask.size == 0:
        return []
    padded = np.concatenate([[False], mask, [False]])
    edges = np.flatnonzero(padded[1:] != padded[:-1])
    return list(zip(edges[0::2].tolist(), edges[1::2].tolist()))


_TICK_STEPS = (0.25, 0.5, 1, 2, 5, 10, 15, 20, 30, 60, 120, 240)


def nice_tick_step(span: float, target: int = 6) -> float:
    """Pick a tick interval giving roughly *target* ticks over *span* minutes.

    The previous fixed ladder (10 / 30 / 60 min) put a single tick on any
    session under ten minutes.
    """
    if span <= 0:
        return 1.0
    for s in _TICK_STEPS:
        if span / s <= target:
            return float(s)
    return float(_TICK_STEPS[-1])


def time_axis(ax, t_min: np.ndarray, label: str = "Time (min)") -> None:
    """Set x limits, ticks and label for a time-in-minutes axis."""
    t_min = np.asarray(t_min, dtype=float)
    t_min = t_min[np.isfinite(t_min)]
    if t_min.size == 0:
        return
    lo, hi = float(t_min.min()), float(t_min.max())
    ax.set_xlim(lo, hi)
    step = nice_tick_step(hi - lo)
    first = np.floor(lo / step) * step
    ax.set_xticks(np.arange(first, hi + step * 0.5, step))
    ax.set_xlim(lo, hi)          # re-assert: set_xticks can widen the view
    ax.set_xlabel(label)


def envelope(t: np.ndarray, v: np.ndarray, n_cols: int = 800):
    """Reduce a dense series to per-column (min, max, median).

    Plain ``v[::step]`` decimation of a spiky signal deletes the peaks it was
    drawn to show.  Binning to roughly one column per horizontal pixel keeps
    the true range.
    """
    t = np.asarray(t, dtype=float)
    v = np.asarray(v, dtype=float)
    ok = np.isfinite(t)
    t, v = t[ok], v[ok]
    if t.size == 0:
        return t, v, v, v
    if t.size <= n_cols:
        return t, v, v, v
    edges = np.linspace(t.min(), t.max(), n_cols + 1)
    idx = np.clip(np.searchsorted(edges, t, side="right") - 1, 0, n_cols - 1)
    centres = (edges[:-1] + edges[1:]) / 2
    lo = np.full(n_cols, np.nan)
    hi = np.full(n_cols, np.nan)
    md = np.full(n_cols, np.nan)
    order = np.argsort(idx, kind="stable")
    idx_s, v_s = idx[order], v[order]
    bounds = np.searchsorted(idx_s, np.arange(n_cols + 1))
    for k in range(n_cols):
        chunk = v_s[bounds[k]:bounds[k + 1]]
        chunk = chunk[np.isfinite(chunk)]
        if chunk.size:
            lo[k], hi[k], md[k] = chunk.min(), chunk.max(), np.median(chunk)
    return centres, lo, hi, md


def survival(durations: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return (sorted durations, P(duration > x)) for a survival curve."""
    d = np.sort(np.asarray(durations, dtype=float))
    d = d[np.isfinite(d) & (d > 0)]
    if d.size == 0:
        return d, d
    return d, 1.0 - np.arange(d.size) / d.size


def _facet_grid(n: int, max_cols: int, panel_w: float, panel_h: float,
                sharex: bool = False, sharey: bool = False):
    """Create a grid sized to hold *n* panels; returns (fig, flat axes list).

    Uses constrained layout: shared colourbars and long axis labels overlap
    badly under ``tight_layout`` once a figure has more than one row.
    """
    ncols = min(max_cols, max(1, n))
    # A lone panel stranded on the last row reads as an error; one fewer
    # column usually fills the grid exactly. Never collapse below two
    # columns, though — a single tall column of panels is worse than a gap.
    if ncols > 2 and n % ncols == 1:
        ncols -= 1
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(panel_w * ncols, panel_h * nrows),
                             sharex=sharex, sharey=sharey, squeeze=False,
                             layout="constrained")
    flat = axes.ravel().tolist()
    for ax in flat[n:]:
        ax.set_visible(False)
    return fig, flat[:n]


def bar_with_zero_marks(ax, x, y, **kw):
    """Bar plot that still shows a mark where the value is exactly zero.

    A zero-height bar is invisible, so "this animal never entered the centre"
    and "this animal is missing from the data" render identically.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    ax.bar(x, y, **kw)
    zero = np.isfinite(y) & (y == 0)
    if zero.any():
        width = kw.get("width", 0.8)
        colour = kw.get("color", P.INK_MUTED)
        ax.scatter(x[zero], np.zeros(int(zero.sum())), marker="_",
                   s=(width * 260) ** 0.9, linewidths=2.0,
                   color=colour, zorder=4)


# ── Zone / object outline helpers ────────────────────────────────────────────

def draw_zone_outlines(ax, zones, cfg, transform, style,
                       legend_handles=None):
    """Draw zone boundaries as recessive chrome, not as data series.

    Zones are the arena, not a measurement.  They are drawn in one neutral
    grey so that no zone outline can be mistaken for an animal's colour.
    """
    zone_colours = cfg.get("colours", {}).get("zones", [])
    for i, z in enumerate(zones):
        colour = zone_colours[i % len(zone_colours)] if zone_colours else P.ZONE_LINE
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
        colour = obj_colours[i % len(obj_colours)] if obj_colours else P.OBJECT_LINE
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
    """Render the standard figure set for one tracking session."""

    def __init__(self, dirs, analysis_cfg, pipeline_cfg, node_names,
                 fps, transform, arena_frame, suffix="") -> None:
        self.dirs = dirs
        self.acfg = analysis_cfg
        self.pcfg = pipeline_cfg
        self.node_names = node_names
        self.fps = float(fps)
        self.transform = transform
        self.arena_frame = arena_frame
        self.suffix = suffix
        self.style = PlotStyle.from_config(pipeline_cfg)
        self.style.apply()
        self.zones = analysis_cfg.get("zones", [])
        self.objects = analysis_cfg.get("objects", [])
        self.track_cols = pipeline_cfg.get("colours", {}).get("tracks", [])
        self.mcfg = pipeline_cfg.get("metrics", {})
        from sleap_pipeline.body import resolve_anchor
        self._ti = resolve_anchor(node_names, pipeline_cfg)
        # Optional arena calibration. When absent everything stays in pixels
        # and every axis label says so, rather than implying a physical scale.
        ppm = self.mcfg.get("px_per_mm")
        self.px_per_mm = float(ppm) if ppm else None

    # ── units ────────────────────────────────────────────────────────────
    def _dist(self, px):
        """Convert a pixel distance to display units."""
        return px / self.px_per_mm if self.px_per_mm else px

    @property
    def _dist_unit(self) -> str:
        return "mm" if self.px_per_mm else "px"

    @property
    def _speed_unit(self) -> str:
        return "mm/s" if self.px_per_mm else "px/s"

    # ── shared primitives ────────────────────────────────────────────────
    def _tc(self, t: int) -> str:
        return P.track_colour(int(t), self.track_cols)

    def _xy(self, tracks, t):
        x, y = tracks[:, t, self._ti, 0], tracks[:, t, self._ti, 1]
        return self.transform.to_display(x, y)

    def _save(self, fig, sub_dir, name):
        target = self.dirs.get(sub_dir) or self.dirs["plots"]
        target.mkdir(parents=True, exist_ok=True)
        out = target / (name + self.suffix + ".png")
        fig.savefig(out, dpi=self.style.dpi, bbox_inches="tight",
                    facecolor=P.SURFACE)
        plt.close(fig)
        return out

    def _add_bg(self, ax):
        if self.arena_frame is None:
            return
        w = self.transform.display_width
        h = self.transform.display_height
        ax.imshow(self.arena_frame, extent=[0, w, h, 0],
                  aspect="equal", alpha=self.style.background_frame_alpha,
                  zorder=0)

    def _arena_axes(self, ax, with_bg: bool = False):
        """Configure a spatial axis: equal aspect, image y-orientation.

        Equal aspect is not cosmetic — without it a square arena renders as a
        rectangle and every visual judgement about distance or shape is wrong.
        """
        w, h = self.transform.display_width, self.transform.display_height
        ax.set_xlim(0, w)
        ax.set_ylim(h, 0)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel(f"x ({self._dist_unit if self.px_per_mm else 'px'})")
        ax.set_ylabel(f"y ({self._dist_unit if self.px_per_mm else 'px'})")
        if with_bg:
            self._add_bg(ax)

    def _annot(self, ax, handles=None):
        draw_zone_outlines(ax, self.zones, self.pcfg, self.transform,
                           self.style, handles)
        draw_object_outlines(ax, self.objects, self.pcfg, self.transform,
                             self.style, handles)

    def _track_ids(self, df) -> List[int]:
        return sorted(int(t) for t in df["track_id"].unique())

    def _track_label(self, t) -> str:
        return f"Animal {t}"

    def _sub(self, df, t):
        return df[df["track_id"] == t].sort_values("frame")

    def _detected(self, sub) -> np.ndarray:
        if "detected" in sub.columns:
            return sub["detected"].to_numpy(dtype=bool)
        return np.isfinite(sub["x_px"].to_numpy(dtype=float))

    def _arena_mask(self, nx: int, ny: int) -> Optional[np.ndarray]:
        """Boolean (nx, ny) mask of bins inside the union of all zones."""
        if not self.zones:
            return None
        try:
            import shapely
            from shapely.geometry import Polygon
            from shapely.ops import unary_union
            polys = []
            for z in self.zones:
                c = np.array(z["coordinates"])[:, ::-1]
                xd, yd = self.transform.to_display(c[:, 0], c[:, 1])
                polys.append(Polygon(np.column_stack([xd, yd])))
            union = unary_union(polys)
            w, h = self.transform.display_width, self.transform.display_height
            cx = (np.arange(nx) + 0.5) * w / nx
            cy = (np.arange(ny) + 0.5) * h / ny
            gx, gy = np.meshgrid(cx, cy, indexing="ij")
            return shapely.intersects_xy(union, gx.ravel(), gy.ravel()
                                         ).reshape(nx, ny)
        except Exception as exc:
            logging.debug(f"arena mask unavailable: {exc}")
            return None

    def _occupancy_grid(self, tracks, t):
        """Seconds-per-bin occupancy grid for one track."""
        w, h = self.transform.display_width, self.transform.display_height
        b = max(2, int(self.style.occupancy_bin_px))
        nx, ny = max(1, w // b), max(1, h // b)
        xd, yd = self._xy(tracks, t)
        ok = np.isfinite(xd) & np.isfinite(yd)
        hm, _, _ = np.histogram2d(xd[ok], yd[ok], bins=[nx, ny],
                                  range=[[0, w], [0, h]])
        secs = hm / self.fps
        if _SCIPY_OK and self.style.heatmap_smooth_px > 0:
            secs = gaussian_filter(secs, self.style.heatmap_smooth_px)
        return secs, nx, ny

    # ── 1. Tracking quality control ──────────────────────────────────────
    def _tracking_qc(self, metrics_df, tracks):
        """Is this session trustworthy?  Coverage, gaps and jump outliers.

        This figure comes first on purpose.  Every other number in the session
        is conditioned on the tracker having actually found the animal; a
        session with 60% coverage and frequent 200 px teleports produces
        confident-looking metrics that mean nothing.
        """
        if metrics_df.empty:
            return
        ids = self._track_ids(metrics_df)
        fig, axes = plt.subplots(
            1, 3, figsize=(self.style.fig_width * 1.35,
                           max(2.6, 0.42 * len(ids) + 2.0)),
            gridspec_kw={"width_ratios": [2.0, 1.0, 1.0]})
        ax_r, ax_g, ax_j = axes

        # (a) detection raster -- where the tracker lost each animal
        all_gaps: dict = {}
        for ri, t in enumerate(ids):
            sub = self._sub(metrics_df, t)
            det = self._detected(sub)
            tmin = sub["time_sec"].to_numpy(dtype=float) / 60.0
            # Tracked stretches in the animal's own colour, gaps in dark ink:
            # the gap is the finding, so it gets the strongest contrast.
            ax_r.axhspan(ri - 0.4, ri + 0.4, color=self._tc(t), alpha=0.28,
                         zorder=0)
            for s, e in runs(~det):
                ax_r.add_patch(mpatches.Rectangle(
                    (tmin[s], ri - 0.4),
                    max(tmin[min(e, len(tmin) - 1)] - tmin[s],
                        1.0 / (self.fps * 60)), 0.8,
                    color=P.INK, linewidth=0, zorder=2))
            gaps = np.array([(e - s) / self.fps for s, e in runs(~det)])
            all_gaps[t] = gaps
            cov = det.mean() if det.size else 0.0
            # Direct label: coverage is the number a reader wants, not a hue.
            ax_r.text(1.005, ri, f"{cov * 100:.1f}%",
                      transform=ax_r.get_yaxis_transform(),
                      va="center", ha="left",
                      color=P.STATUS["critical"] if cov < 0.9 else P.INK,
                      fontsize=self.style.font_size_tick)
            ax_r.plot([], [], color=self._tc(t))
        ax_r.set_yticks(range(len(ids)))
        ax_r.set_yticklabels([self._track_label(t) for t in ids])
        ax_r.set_ylim(len(ids) - 0.5, -0.5)
        tmin_all = metrics_df["time_sec"].to_numpy(dtype=float) / 60.0
        time_axis(ax_r, tmin_all)
        ax_r.set_title("Coverage — dark bands are frames with no detection",
                       loc="left")

        # (b) gap-duration distribution
        pooled = np.concatenate([g for g in all_gaps.values() if g.size]) \
            if any(g.size for g in all_gaps.values()) else np.array([])
        if pooled.size:
            bins = np.logspace(np.log10(max(pooled.min(), 1 / self.fps)),
                               np.log10(pooled.max() * 1.05), 24)
            for t in ids:
                g = all_gaps[t]
                if g.size:
                    ax_g.hist(g, bins=bins, histtype="step", linewidth=1.6,
                              color=self._tc(t), label=self._track_label(t))
            ax_g.set_xscale("log")
            ax_g.set_xlabel("Gap duration (s)")
            ax_g.set_ylabel("Count")
            ax_g.legend()
        else:
            ax_g.text(0.5, 0.5, "No tracking gaps", ha="center", va="center",
                      transform=ax_g.transAxes, color=P.INK_MUTED)
            ax_g.set_xticks([])
            ax_g.set_yticks([])
        ax_g.set_title("Gap durations", loc="left")

        # (c) frame-to-frame displacement -- flags identity swaps / teleports
        thr = self.pcfg.get("visualization", {}).get(
            "outlier_jump_threshold_px", 200)
        disp_all = []
        for t in ids:
            xd, yd = self._xy(tracks, int(t))
            d = np.hypot(np.diff(xd), np.diff(yd))
            d = d[np.isfinite(d) & (d > 0)]
            disp_all.append((t, d))
        pooled_d = np.concatenate([d for _, d in disp_all if d.size]) \
            if any(d.size for _, d in disp_all) else np.array([])
        if pooled_d.size:
            bins = np.logspace(np.log10(max(pooled_d.min(), 1e-2)),
                               np.log10(max(pooled_d.max(), thr * 1.5)), 40)
            for t, d in disp_all:
                if d.size:
                    n_out = int((d > thr).sum())
                    ax_j.hist(d, bins=bins, histtype="step", linewidth=1.6,
                              color=self._tc(t),
                              label=f"{self._track_label(t)}"
                                    + (f" — {n_out} over limit" if n_out
                                       else ""))
            ax_j.set_xscale("log")
            ax_j.set_yscale("log")
            ax_j.axvline(thr, color=P.STATUS["critical"], lw=1.2)
            ax_j.annotate(f"jump limit {thr:.0f} px",
                          xy=(thr, 1.0), xycoords=("data", "axes fraction"),
                          xytext=(4, -2), textcoords="offset points",
                          color=P.STATUS["critical"], va="top", ha="left",
                          fontsize=self.style.font_size_legend)
            ax_j.legend(loc="upper left")
        ax_j.set_xlabel("Frame-to-frame displacement (px)")
        ax_j.set_ylabel("Count")
        ax_j.set_title("Displacement outliers", loc="left")

        for ax in (ax_g, ax_j):
            ax.grid(True, alpha=0.6)
        fig.tight_layout()
        self._save(fig, "plots", "tracking_qc")

    # ── 2. Spatial overview ──────────────────────────────────────────────
    def _spatial_overview(self, tracks):
        """Where did each animal go, and when?  Faceted, shared limits."""
        n_tracks = tracks.shape[1]
        n_frames = tracks.shape[0]
        total_min = n_frames / self.fps / 60.0
        cmap = matplotlib.colormaps[self.style.trajectory_cmap]
        norm = Normalize(0, total_min)

        fig, axes = _facet_grid(
            n_tracks + 1, self.style.max_facet_cols, 4.2, 3.9)
        for i, ax in enumerate(axes):
            self._arena_axes(ax)
            self._annot(ax)
            targets = range(n_tracks) if i == n_tracks else [i]
            for t in targets:
                xd, yd = self._xy(tracks, t)
                ok = np.isfinite(xd) & np.isfinite(yd)
                if ok.sum() < 2:
                    continue
                if i == n_tracks:
                    # Combined panel: identity matters more than time here.
                    ax.plot(xd[ok], yd[ok], color=self._tc(t), lw=0.4,
                            alpha=0.45, rasterized=True,
                            label=self._track_label(t))
                else:
                    tm = np.linspace(0, total_min, len(xd))[ok]
                    pts = np.column_stack([xd[ok], yd[ok]]).reshape(-1, 1, 2)
                    segs = np.concatenate([pts[:-1], pts[1:]], axis=1)
                    lc = LineCollection(segs, cmap=cmap, norm=norm,
                                        linewidth=self.style.line_width_track,
                                        alpha=self.style.track_alpha,
                                        rasterized=True)
                    lc.set_array(tm[:-1])
                    ax.add_collection(lc)
            if i == n_tracks:
                ax.set_title("All animals", loc="left")
            else:
                ax.set_title(self._track_label(i), loc="left",
                             color=self._tc(i))

        sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array([])
        cb = fig.colorbar(sm, ax=axes, fraction=0.02, pad=0.02)
        cb.set_label("Session time (min)")
        # One figure-level key rather than a legend inside the combined panel:
        # with several animals the legend grew wide enough to sit on top of
        # that panel's title. The traces are hairline-thin and translucent so
        # they can overlap, so the swatches need their own thick handles.
        fig.legend(handles=[
            plt.Line2D([], [], color=self._tc(t), lw=3,
                       label=self._track_label(t))
            for t in range(n_tracks)],
            loc="outside lower center", ncol=min(n_tracks, 6))
        fig.suptitle("Trajectories", x=0.02, ha="left", fontweight="bold")
        self._save(fig, "traj", "spatial_overview")

    # ── 3. Occupancy ─────────────────────────────────────────────────────
    def _occupancy(self, tracks):
        """Dwell time per arena bin, on a scale shared by every panel."""
        n_tracks = tracks.shape[1]
        grids = [self._occupancy_grid(tracks, t)[0] for t in range(n_tracks)]
        # Mean, not sum: on the same scale as the per-animal panels, so one
        # colourbar serves the whole figure and the group panel can be read
        # against the individuals instead of needing its own key.
        combined = np.mean(grids, axis=0)
        # One vmax for the per-animal panels so they are comparable; the
        # combined panel gets its own scale because it sums N animals.
        pos = np.concatenate([g[g > 0].ravel() for g in grids]) \
            if any((g > 0).any() for g in grids) else np.array([1.0])
        vmax = float(np.percentile(pos, 99)) or 1.0
        w, h = self.transform.display_width, self.transform.display_height

        # Occupancy is heavy-tailed: one corner can hold ten times the dwell
        # of anywhere else, and on a linear ramp every other structure
        # collapses to the palest step. A square-root norm keeps the shared
        # scale (so panels stay comparable) while making the low end legible.
        from matplotlib.colors import PowerNorm

        fig, axes = _facet_grid(
            n_tracks + 1, self.style.max_facet_cols, 4.2, 4.1)
        img = None
        for i, ax in enumerate(axes):
            grid = combined if i == n_tracks else grids[i]
            # Mask empty bins so "never visited" reads as blank surface, not
            # as the palest step of the ramp.
            masked = np.ma.masked_where(grid <= 0, grid)
            img = ax.imshow(masked.T, origin="upper", cmap=P.SEQUENTIAL,
                            norm=PowerNorm(0.5, vmin=0, vmax=max(vmax, 1e-6)),
                            extent=[0, w, h, 0], aspect="equal", zorder=1,
                            interpolation="nearest")
            self._annot(ax)
            self._arena_axes(ax)
            # Peak dwell is the one number a shared scale cannot show, so it
            # goes in the title rather than floating over the arena.
            peak = f"peak {grid.max():.1f} s"
            if i == n_tracks:
                ax.set_title(f"Mean of all animals · {peak}", loc="left",
                             color=P.INK)
            else:
                ax.set_title(f"{self._track_label(i)} · {peak}", loc="left",
                             color=self._tc(i))
        if img is not None:
            cb = fig.colorbar(img, ax=axes, fraction=0.02, pad=0.02)
            cb.set_label(
                f"Time (s / {self.style.occupancy_bin_px}px bin), shared scale")
        fig.suptitle("Occupancy  ·  white = never visited",
                     x=0.02, ha="left", fontweight="bold")
        self._save(fig, "heatmaps", "occupancy")

    def _occupancy_enrichment(self, tracks):
        """Occupancy relative to chance.

        A raw dwell heatmap of a wall-hugging animal and of a uniform explorer
        both look "hot somewhere".  Dividing by the uniform expectation over
        the reachable arena turns the picture into the question actually being
        asked: *which places did this animal prefer, and by how much?*
        """
        n_tracks = tracks.shape[1]
        w, h = self.transform.display_width, self.transform.display_height
        grids, nx, ny = [], None, None
        for t in range(n_tracks):
            g, nx, ny = self._occupancy_grid(tracks, t)
            grids.append(g)
        mask = self._arena_mask(nx, ny)
        if mask is None:
            mask = np.ones((nx, ny), dtype=bool)
        n_bins = max(int(mask.sum()), 1)

        fig, axes = _facet_grid(n_tracks, self.style.max_facet_cols, 4.2, 3.9)
        norm = TwoSlopeNorm(vmin=-3, vcenter=0, vmax=3)
        img = None
        for i, ax in enumerate(axes):
            g = grids[i]
            total = g[mask].sum()
            expected = total / n_bins if total > 0 else np.nan
            with np.errstate(divide="ignore", invalid="ignore"):
                ratio = np.log2(g / expected)
            ratio = np.where(np.isfinite(ratio), ratio, np.nan)
            ratio[~mask] = np.nan
            img = ax.imshow(np.ma.masked_invalid(ratio).T, origin="upper",
                            cmap=P.DIVERGING, norm=norm,
                            extent=[0, w, h, 0], aspect="equal", zorder=1,
                            interpolation="nearest")
            self._annot(ax)
            self._arena_axes(ax)
            ax.set_title(self._track_label(i), loc="left", color=self._tc(i))
        if img is not None:
            cb = fig.colorbar(img, ax=axes, fraction=0.02, pad=0.02,
                              extend="both")
            cb.set_label("log2(observed / chance)")
            cb.set_ticks([-3, -2, -1, 0, 1, 2, 3])
            cb.set_ticklabels(["1/8x", "1/4x", "1/2x", "chance",
                               "2x", "4x", "8x"])
        fig.suptitle("Occupancy relative to chance  ·  white = never visited",
                     x=0.02, ha="left", fontweight="bold")
        self._save(fig, "heatmaps", "occupancy_enrichment")

    # ── 4. Speed over time ───────────────────────────────────────────────
    def _speed_timeseries(self, metrics_df):
        """Speed envelope + rolling median, with freezing and gaps marked."""
        if metrics_df.empty:
            return
        ids = self._track_ids(metrics_df)
        fvt = self._dist(float(self.mcfg.get("freeze_vel_thresh", 1.0)))
        fig, axes = plt.subplots(
            len(ids), 1, sharex=True, squeeze=False,
            figsize=(self.style.fig_width, 1.7 * len(ids) + 0.9))
        axes = axes.ravel()

        vals = self._dist(metrics_df["velocity_px_s"].to_numpy(dtype=float))
        vals = vals[np.isfinite(vals)]
        ymax = float(np.percentile(vals, 99.5)) if vals.size else 1.0

        for ax, t in zip(axes, ids):
            sub = self._sub(metrics_df, t)
            tm = sub["time_sec"].to_numpy(dtype=float) / 60.0
            v = self._dist(sub["velocity_px_s"].to_numpy(dtype=float))
            det = self._detected(sub)
            col = self._tc(t)

            # Immobility is context, so it is drawn as recessive grey; the
            # animal's colour is reserved for the animal's own trace. Tracking
            # gaps sit on top in a darker grey because they are a warning.
            if "freezing" in sub.columns:
                frz = sub["freezing"].to_numpy(dtype=bool)
                for s, e in runs(frz):
                    ax.axvspan(tm[s], tm[min(e, len(tm) - 1)],
                               color=P.GRID, linewidth=0, zorder=0)
            for s, e in runs(~det):
                ax.axvspan(tm[s], tm[min(e, len(tm) - 1)],
                           color=P.MISSING, linewidth=0, zorder=1)

            tc, lo, hi, md = envelope(tm, v)
            ax.fill_between(tc, lo, hi, color=col, alpha=0.35, linewidth=0,
                            zorder=2)
            ax.plot(tc, md, color=col, lw=0.9, zorder=3)
            ax.axhline(fvt, color=P.INK, lw=0.8, zorder=4)
            ax.set_ylim(0, ymax)
            ax.set_ylabel(f"Speed\n({self._speed_unit})")
            ax.grid(True, axis="y", alpha=0.6)
            ax.set_axisbelow(False)
            cov = det.mean() if det.size else 0.0
            frz_frac = (sub["freezing"].to_numpy(dtype=bool)[det].mean()
                        if det.any() and "freezing" in sub.columns else np.nan)
            ax.set_title(
                f"{self._track_label(t)} — immobile {frz_frac * 100:.0f}% of "
                f"tracked time, coverage {cov * 100:.1f}%",
                loc="left", color=col)

        time_axis(axes[-1], metrics_df["time_sec"].to_numpy(dtype=float) / 60.0)
        handles = [
            mpatches.Patch(color=P.GRID, label="immobile"),
            mpatches.Patch(color=P.MISSING, label="tracking gap"),
            plt.Line2D([], [], color=P.INK, lw=0.8,
                       label=f"threshold {fvt:g} {self._speed_unit}"),
        ]
        # Outside the axes: the panels are already dense, and a legend box
        # sitting on the trace hides exactly the peaks it overlaps.
        axes[0].legend(handles=handles, ncol=3, loc="lower left",
                       bbox_to_anchor=(0, 1.22))
        fig.suptitle("Speed over time", x=0.02, ha="left", fontweight="bold")
        fig.tight_layout()
        self._save(fig, "velocity", "speed_timeseries")

    def _speed_distribution(self, metrics_df):
        """Is the immobility threshold in the right place?

        Rodent speed is bimodal: a resting peak near zero and a locomotion
        peak.  The threshold belongs in the trough between them.  Plotted on a
        log axis those two modes separate; on a linear axis the resting peak
        collapses onto the origin and the threshold looks arbitrary because it
        is being chosen blind.
        """
        if metrics_df.empty:
            return
        ids = self._track_ids(metrics_df)
        fvt = self._dist(float(self.mcfg.get("freeze_vel_thresh", 1.0)))
        fig, axes = _facet_grid(len(ids), self.style.max_facet_cols,
                                3.6, 2.9, sharex=True)
        allv = self._dist(metrics_df["velocity_px_s"].to_numpy(dtype=float))
        allv = allv[np.isfinite(allv) & (allv > 0)]
        if allv.size == 0:
            plt.close(fig)
            return
        bins = np.logspace(np.log10(max(allv.min(), 1e-3)),
                           np.log10(allv.max()), 60)

        for ax, t in zip(axes, ids):
            sub = self._sub(metrics_df, t)
            v = self._dist(sub["velocity_px_s"].to_numpy(dtype=float))
            v = v[np.isfinite(v) & (v > 0)]
            if v.size == 0:
                continue
            ax.hist(v, bins=bins, color=self._tc(t), alpha=0.8, linewidth=0)
            ax.axvline(fvt, color=P.INK, lw=1.3)
            below = float((v < fvt).mean())
            ax.annotate(f"threshold\n{below * 100:.0f}% below",
                        xy=(fvt, 1.0), xycoords=("data", "axes fraction"),
                        xytext=(5, -4), textcoords="offset points",
                        ha="left", va="top", color=P.INK,
                        fontsize=self.style.font_size_legend)
            ax.set_xscale("log")
            ax.set_xlabel(f"Speed ({self._speed_unit}, log scale)")
            ax.set_ylabel("Frames")
            ax.set_title(self._track_label(t), loc="left", color=self._tc(t))
            ax.grid(True, alpha=0.6)
            ax.set_axisbelow(True)
        # Clip to the populated range; sharex over the full decade span left
        # a third of every panel empty.
        axes[0].set_xlim(bins[0] * 0.9, bins[-1] * 1.1)
        fig.suptitle(
            "Speed distribution — the threshold should sit in the trough "
            "between rest and locomotion",
            x=0.02, ha="left", fontweight="bold")
        self._save(fig, "velocity", "speed_distribution")

    def _bout_dynamics(self, metrics_df):
        """Bout-duration survival curves for immobility and locomotion.

        Bout durations are heavy-tailed, so a mean duration is close to
        meaningless on its own: two animals with the same mean can have
        completely different bout structure.  A survival curve on log-log axes
        shows the whole distribution, and a straight line on those axes is the
        signature of scale-free bout structure.
        """
        if metrics_df.empty or "freezing" not in metrics_df.columns:
            return
        ids = self._track_ids(metrics_df)
        # Immobility is already minimum-duration filtered upstream; apply the
        # same floor to locomotion so the two panels are on equal terms.
        # Without it the locomotion curve is dominated by the sub-second
        # gaps between immobility bouts, which are not locomotion.
        min_f = max(1, int(round(
            float(self.mcfg.get("freeze_min_duration_s", 1.0)) * self.fps)))
        fig, axes = plt.subplots(1, 2, figsize=(self.style.fig_width, 3.8),
                                 layout="constrained")
        any_data = False
        for state, ax, title in (
                (True, axes[0], "Immobility bouts"),
                (False, axes[1], "Locomotion bouts")):
            for t in ids:
                sub = self._sub(metrics_df, t)
                det = self._detected(sub)
                frz = sub["freezing"].to_numpy(dtype=bool)
                mask = (frz == state) & det
                durs = np.array([(e - s) / self.fps for s, e in runs(mask)
                                 if (e - s) >= min_f])
                d, s_curve = survival(durs)
                if d.size < 3:
                    continue
                any_data = True
                ax.step(d, s_curve, where="post", color=self._tc(t), lw=1.6,
                        label=f"{self._track_label(t)}  n={d.size}, "
                              f"median {np.median(d):.1f}s")
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlabel("Bout duration (s)")
            ax.set_ylabel("P(duration > x)")
            ax.set_title(title, loc="left")
            ax.grid(True, alpha=0.6)
            ax.set_axisbelow(True)
            # Survival curves run top-left to bottom-right, so the lower-left
            # corner is the one region they never occupy.
            if ax.get_legend_handles_labels()[0]:
                ax.legend(loc="lower left")
            else:
                ax.text(0.5, 0.5, "No bouts long enough to plot",
                        transform=ax.transAxes, ha="center", va="center",
                        color=P.INK_MUTED)
        if not any_data:
            plt.close(fig)
            return
        fig.suptitle(f"Bout structure  ·  bouts shorter than "
                     f"{min_f / self.fps:g}s excluded",
                     x=0.02, ha="left", fontweight="bold")
        self._save(fig, "velocity", "bout_dynamics")

    # ── 5. Time-binned blocks ────────────────────────────────────────────
    def _time_blocks(self, metrics_df):
        """Behaviour per time block — the habituation view.

        Session totals hide the shape of the session.  Locomotion normally
        decays over the first blocks as the animal habituates; a flat or
        rising profile is itself a finding, and neither is visible in a single
        summary number.
        """
        if metrics_df.empty:
            return
        bin_min = float(self.mcfg.get("time_bin_min", 5.0)) or 5.0
        df = metrics_df.copy()
        df["block"] = (df["time_sec"] / (bin_min * 60.0)).astype(int)
        ids = self._track_ids(df)
        zone_names = [z["name"] for z in self.zones]

        panels: List[Tuple[str, str]] = [
            ("distance", f"Distance ({self._dist_unit})"),
            ("immobility", "Immobile (%)"),
        ]
        panels += [(f"zone:{z}", f"In {z} (%)") for z in zone_names]

        fig, axes = _facet_grid(len(panels), 2,
                                self.style.fig_width / 2, 2.7, sharex=True)
        n_blocks = int(df["block"].max()) + 1
        session_end_min = float(df["time_sec"].max()) / 60.0
        width = 0.8 / max(len(ids), 1)

        for ax, (key, label) in zip(axes, panels):
            for k, t in enumerate(ids):
                sub = df[df["track_id"] == t]
                xs, ys = [], []
                for b, grp in sub.groupby("block"):
                    det = self._detected(grp)
                    n_det = int(det.sum())
                    if key == "distance":
                        val = self._dist(np.nansum(
                            grp["velocity_px_s"].to_numpy(dtype=float))
                            / self.fps)
                    elif key == "immobility":
                        val = (100.0 * grp["freezing"].to_numpy(
                            dtype=bool)[det].mean()) if n_det else np.nan
                    else:
                        zname = key.split(":", 1)[1]
                        val = (100.0 * (grp["zone"].to_numpy() == zname
                                        )[det].mean()) if n_det else np.nan
                    xs.append(int(b))
                    ys.append(val)
                offset = (k - (len(ids) - 1) / 2) * width
                bar_with_zero_marks(
                    ax, np.array(xs) + offset, np.array(ys),
                    width=width * 0.86, color=self._tc(t),
                    label=self._track_label(t), linewidth=0)
            ax.set_ylabel(label)
            ax.grid(True, axis="y", alpha=0.6)
            ax.set_axisbelow(True)
            if key != "distance":
                ax.set_ylim(0, 100)
            else:
                ax.yaxis.set_major_formatter(
                    lambda v, _: f"{v / 1000:.0f}k" if v >= 1000 else f"{v:.0f}")

        # Label each block with the range it actually covers: the last block
        # of an 8-minute session is 5-8 min, not 5-10.
        labels = [f"{b * bin_min:g}–"
                  f"{round(min((b + 1) * bin_min, session_end_min), 1):g}"
                  for b in range(n_blocks)]
        n_cols = min(2, len(panels))
        for i, ax in enumerate(axes):
            ax.set_xticks(range(n_blocks))
            ax.set_xticklabels(labels)
            # Only the bottom row carries the x label.
            if i >= len(axes) - n_cols:
                ax.set_xlabel("Block (min)")
        axes[0].legend(ncol=min(len(ids), 4), loc="lower left",
                       bbox_to_anchor=(0, 1.02))
        fig.suptitle(f"Behaviour in {bin_min:g}-minute blocks",
                     x=0.02, ha="left", fontweight="bold")
        self._save(fig, "plots", "time_blocks")

    # ── 6. Cumulative measures ───────────────────────────────────────────
    def _cumulative_plots(self, cumulative_df):
        """Cumulative distance / immobility / zone time, direct-labelled.

        Cumulative curves make rate differences legible as slope, and their
        endpoints are the session totals — so one figure replaces both the
        per-track cumulative plots and the summary bar charts.
        """
        if cumulative_df is None or cumulative_df.empty:
            return
        ids = self._track_ids(cumulative_df)
        series: List[Tuple[str, str, float]] = [
            ("cum_distance_px", f"Distance ({self._dist_unit})",
             1.0 / (self.px_per_mm or 1.0)),
            ("cum_freeze_time_s", "Immobile (min)", 1 / 60.0),
        ]
        series += [(c, f"In {c.replace('cum_time_', '')[:-2]} (min)", 1 / 60.0)
                   for c in cumulative_df.columns
                   if c.startswith("cum_time_") and c.endswith("_s")]
        series += [(c, f"With {c.replace('cum_interaction_', '')[:-2]} (min)",
                    1 / 60.0)
                   for c in cumulative_df.columns
                   if c.startswith("cum_interaction_") and c.endswith("_s")]
        series = [s for s in series if s[0] in cumulative_df.columns]
        if not series:
            return

        fig, axes = _facet_grid(len(series), 2,
                                self.style.fig_width / 2, 2.7)
        t_all = cumulative_df["time_sec"].to_numpy(dtype=float) / 60.0
        n_cols = min(2, len(series))
        for i, (ax, (col, label, scale)) in enumerate(zip(axes, series)):
            ends = []
            for t in ids:
                sub = self._sub(cumulative_df, t)
                tm = sub["time_sec"].to_numpy(dtype=float) / 60.0
                y = sub[col].to_numpy(dtype=float) * scale
                ax.plot(tm, y, color=self._tc(t), lw=1.4,
                        label=self._track_label(t))
                if len(tm):
                    ends.append((float(y[-1]), self._tc(t)))
            ax.set_ylabel(label)
            ax.grid(True, axis="y", alpha=0.6)
            ax.set_axisbelow(True)
            time_axis(ax, t_all)
            if i < len(axes) - n_cols:
                ax.set_xlabel("")

            # Direct end labels -- selective, never a number per point. Nudge
            # apart vertically so near-identical endpoints stay readable.
            if ends:
                span = max(ax.get_ylim()[1] - ax.get_ylim()[0], 1e-9)
                ends.sort()
                placed = -np.inf
                for val, colour in ends:
                    y = max(val, placed + span * 0.07)
                    placed = y
                    ax.annotate(f"{val:,.1f}" if abs(val) < 100
                                else f"{val:,.0f}",
                                xy=(1.005, y), xycoords=("axes fraction",
                                                         "data"),
                                color=colour, va="center", ha="left",
                                fontsize=self.style.font_size_legend,
                                annotation_clip=False)
        axes[0].legend(ncol=min(len(ids), 4), loc="lower left",
                       bbox_to_anchor=(0, 1.02))
        fig.suptitle("Cumulative measures", x=0.02, ha="left",
                     fontweight="bold")
        self._save(fig, "cumulative", "cumulative")

    # ── 7. Ethogram + zone totals ────────────────────────────────────────
    def _ethogram(self, metrics_df):
        """Zone occupancy over time, plus the totals it adds up to."""
        if metrics_df.empty or "zone" not in metrics_df.columns:
            return
        ids = self._track_ids(metrics_df)
        zone_names = [z["name"] for z in self.zones]
        # Zone *fills* deliberately do not use ``colours.zones``: that key is
        # for outlines drawn over trajectories and heatmaps, where a zone must
        # recede into neutral chrome. Here the fill carries zone identity, so
        # it needs separable steps -- and they come from the sequential ramp
        # rather than the categorical palette, because zones are usually
        # ordered (centre -> periphery, arm A -> B -> C) and because a zone
        # must never wear an animal's colour.
        zone_colour = {
            z: P.SEQUENTIAL(0.42 + 0.5 * (i / max(len(zone_names) - 1, 1)))
            for i, z in enumerate(zone_names)
        }
        # "None" conflates two very different things: the animal was tracked
        # but outside every defined zone, and the tracker lost the animal.
        # Separating them is the difference between a behavioural result and
        # a data-quality problem.
        zone_colour["outside zones"] = P.GRID
        zone_colour["not tracked"] = P.MISSING
        legend_order = zone_names + ["outside zones", "not tracked"]
        # "Not tracked" also carries a hatch, so the distinction survives
        # greyscale printing and does not rest on two similar greys.
        hatch_for = {"not tracked": "///"}

        fig, axes = plt.subplots(
            1, 2, figsize=(self.style.fig_width * 1.15,
                           max(2.6, 0.5 * len(ids) + 1.9)),
            gridspec_kw={"width_ratios": [3.2, 1.0]}, layout="constrained")
        ax_e, ax_b = axes

        present = set()
        for ri, t in enumerate(ids):
            sub = self._sub(metrics_df, t)
            tm = sub["time_sec"].to_numpy(dtype=float) / 60.0
            # Coerce defensively: a metric CSV read without read_metrics_csv
            # yields NaN floats here instead of the "None" sentinel, and a
            # mixed float/str array cannot even be sorted.
            zones = pd.Series(sub["zone"]).fillna("None").astype(str).to_numpy(
                dtype=object)
            det = self._detected(sub)
            zones[(zones == "None") & det] = "outside zones"
            zones[~det] = "not tracked"
            present.update(np.unique(zones).tolist())
            if tm.size == 0:
                continue
            change = np.flatnonzero(zones[1:] != zones[:-1]) + 1
            starts = np.concatenate([[0], change])
            ends = np.concatenate([change, [len(zones)]])
            for s, e in zip(starts, ends):
                ax_e.add_patch(mpatches.Rectangle(
                    (tm[s], ri - 0.4),
                    tm[min(e, len(tm) - 1)] - tm[s] + 1 / (self.fps * 60),
                    0.8,
                    facecolor=zone_colour.get(zones[s], P.MISSING),
                    hatch=hatch_for.get(zones[s]), edgecolor=P.INK_MUTED,
                    linewidth=0))
            # Zone shares, as a stacked bar. A small surface-coloured gap
            # separates segments instead of a border drawn around each.
            left = 0.0
            for z in legend_order:
                frac = float((zones == z).mean())
                if frac <= 0:
                    continue
                ax_b.barh(ri, frac * 100, left=left, height=0.72,
                          facecolor=zone_colour.get(z, P.MISSING),
                          hatch=hatch_for.get(z), edgecolor=P.INK_MUTED,
                          linewidth=0)
                if frac > 0.09:
                    # Light fills take dark text; a fixed white label
                    # disappears on the grey "not tracked" segment.
                    light = z in ("outside zones", "not tracked")
                    ax_b.text(left + frac * 50, ri, f"{frac * 100:.0f}",
                              ha="center", va="center",
                              color=P.INK if light else P.SURFACE,
                              fontsize=self.style.font_size_legend)
                left += frac * 100

        ax_e.set_yticks(range(len(ids)))
        ax_e.set_yticklabels([self._track_label(t) for t in ids])
        ax_e.set_ylim(len(ids) - 0.5, -0.5)
        time_axis(ax_e, metrics_df["time_sec"].to_numpy(dtype=float) / 60.0)
        ax_e.set_title("Zone occupancy over time", loc="left")

        ax_b.set_yticks(range(len(ids)))
        ax_b.set_yticklabels([])
        ax_b.set_ylim(len(ids) - 0.5, -0.5)
        ax_b.set_xlim(0, 100)
        ax_b.set_xlabel("% of session")
        ax_b.set_title("Totals", loc="left")
        ax_b.grid(True, axis="x", alpha=0.6)

        handles = [mpatches.Patch(facecolor=zone_colour[z], label=z,
                                  hatch=hatch_for.get(z),
                                  edgecolor=P.INK_MUTED)
                   for z in legend_order if z in present]
        ax_e.legend(handles=handles, ncol=min(len(handles), 5),
                    loc="lower left", bbox_to_anchor=(0, 1.10))
        self._save(fig, "ethogram", "ethogram")

    def _zone_transition_plot(self, zone_trans_df, all_ids=None):
        """Transition-count matrix per animal.

        Two animals can spend identical time in each zone while moving between
        them in completely different ways; time fractions alone cannot tell
        them apart.
        """
        if zone_trans_df is None or zone_trans_df.empty:
            return
        # Animals that never crossed a zone boundary have no rows at all.
        # Showing them as an all-zero matrix says "no transitions"; dropping
        # them says nothing, and the reader cannot tell which happened.
        ids = sorted(set(all_ids or []) | set(self._track_ids(zone_trans_df)))
        zone_names = sorted(set(zone_trans_df["from_zone"])
                            | set(zone_trans_df["to_zone"]))
        if not zone_names:
            return
        mats = []
        for t in ids:
            sub = zone_trans_df[zone_trans_df["track_id"] == t]
            m = np.zeros((len(zone_names), len(zone_names)))
            for _, r in sub.iterrows():
                i = zone_names.index(r["from_zone"])
                j = zone_names.index(r["to_zone"])
                m[i, j] = r["count"]
            mats.append(m)
        vmax = max(float(m.max()) for m in mats) or 1.0

        panel = 1.6 + 0.55 * len(zone_names)
        fig, axes = _facet_grid(len(ids), self.style.max_facet_cols,
                                panel + 0.8, panel + 0.9)
        img = None
        for ax, t, m in zip(axes, ids, mats):
            img = ax.imshow(m, cmap=P.SEQUENTIAL, vmin=0, vmax=vmax)
            ax.set_xticks(range(len(zone_names)))
            ax.set_xticklabels(zone_names, rotation=30, ha="right")
            ax.set_yticks(range(len(zone_names)))
            ax.set_yticklabels(zone_names)
            ax.set_xlabel("to")
            ax.set_ylabel("from")
            total = int(m.sum())
            ax.set_title(f"{self._track_label(t)} · {total} transitions",
                         loc="left", color=self._tc(t))
            for i in range(len(zone_names)):
                for j in range(len(zone_names)):
                    if i == j:
                        continue
                    ax.text(j, i, f"{int(m[i, j])}", ha="center", va="center",
                            color=P.SURFACE if m[i, j] > vmax * 0.55
                            else P.INK,
                            fontsize=self.style.font_size_legend)
        if img is not None:
            cb = fig.colorbar(img, ax=axes, fraction=0.02, pad=0.02)
            cb.set_label("Transitions")
        fig.suptitle("Zone transitions", x=0.02, ha="left", fontweight="bold")
        self._save(fig, "ethogram", "zone_transitions")

    # ── 8. Social ────────────────────────────────────────────────────────
    def _interanimal_plots(self, ia_df: pd.DataFrame) -> None:
        """Pairwise distance, proximity bouts, and trail following."""
        if ia_df is None or ia_df.empty:
            return
        pairs = ia_df[["track_a", "track_b"]].drop_duplicates().values.tolist()
        if not pairs:
            return
        ia = ia_df.copy()
        ia["time_min"] = ia["time_sec"] / 60.0
        tmax = float(ia["time_min"].max())
        prox = self._dist(float(self.mcfg.get("interaction_vicinity_px", 50.0)))
        labels = [f"A{int(a)}–A{int(b)}" for a, b in pairs]
        # Pair colours come from the same categorical order; a pair is an
        # entity too, and keeps its hue across all three panels.
        pair_col = [P.track_colour(i, self.track_cols) for i in range(len(pairs))]

        has_trail = ("trail_overlap_ab" in ia.columns
                     and ia["trail_overlap_ab"].notna().any())
        n_panels = 4 if has_trail else 3
        fig, axes = plt.subplots(
            n_panels, 1,
            figsize=(self.style.fig_width,
                     2.6 + 2.2 * (n_panels - 1) + 0.3 * len(pairs)),
            gridspec_kw={"height_ratios":
                         ([2.2, 0.35 * len(pairs) + 0.9, 1.8]
                          + ([1.8] if has_trail else []))},
            layout="constrained")

        # (a) distance over time
        ax = axes[0]
        for (a, b), col, lab in zip(pairs, pair_col, labels):
            sub = ia[(ia["track_a"] == a) & (ia["track_b"] == b)
                     ].sort_values("time_min")
            tc, lo, hi, md = envelope(
                sub["time_min"].to_numpy(dtype=float),
                self._dist(sub["distance_px"].to_numpy(dtype=float)))
            ax.fill_between(tc, lo, hi, color=col, alpha=0.22, linewidth=0)
            ax.plot(tc, md, color=col, lw=1.2, label=lab)
        ax.axhline(prox, color=P.INK, lw=0.9)
        ax.annotate(f"proximity {prox:g} {self._dist_unit}",
                    xy=(1.004, prox), xycoords=("axes fraction", "data"),
                    ha="left", va="center", color=P.INK,
                    fontsize=self.style.font_size_legend,
                    annotation_clip=False)
        ax.set_ylim(bottom=0)
        ax.set_ylabel(f"Distance ({self._dist_unit})")
        # Title left, legend right, on the same band above the axes.
        ax.set_title("Pairwise distance", loc="left", pad=18)
        ax.legend(ncol=min(len(pairs), 5), loc="lower right",
                  bbox_to_anchor=(1.0, 1.01))
        ax.grid(True, axis="y", alpha=0.6)
        ax.set_axisbelow(True)
        time_axis(ax, ia["time_min"].to_numpy(dtype=float))
        ax.set_xlabel("")

        # (b) proximity raster -- ink marks the events, not their absence
        ax = axes[1]
        prox_frac = []
        for ri, ((a, b), col) in enumerate(zip(pairs, pair_col)):
            sub = ia[(ia["track_a"] == a) & (ia["track_b"] == b)
                     ].sort_values("time_min")
            tm = sub["time_min"].to_numpy(dtype=float)
            close = self._dist(
                sub["distance_px"].to_numpy(dtype=float)) < prox
            prox_frac.append(float(close.mean()) if close.size else 0.0)
            ax.axhspan(ri - 0.38, ri + 0.38, color=P.GRID, zorder=0)
            for s, e in runs(close):
                ax.add_patch(mpatches.Rectangle(
                    (tm[s], ri - 0.38),
                    max(tm[min(e, len(tm) - 1)] - tm[s], 1 / (self.fps * 60)),
                    0.76, color=col, linewidth=0, zorder=2))
        ax.set_yticks(range(len(pairs)))
        ax.set_yticklabels(labels)
        ax.set_ylim(len(pairs) - 0.5, -0.5)
        time_axis(ax, ia["time_min"].to_numpy(dtype=float))
        ax.set_xlabel("")
        ax.set_title(f"Proximity bouts (< {prox:g} {self._dist_unit})",
                     loc="left")

        # (c) proximity time per pair
        ax = axes[2]
        for i, (f, col) in enumerate(zip(prox_frac, pair_col)):
            bar_with_zero_marks(ax, [i], [f * 100], color=col, width=0.6,
                                linewidth=0)
            ax.text(i, f * 100, f" {f * 100:.1f}%", ha="center", va="bottom",
                    color=P.INK, fontsize=self.style.font_size_legend)
        ax.set_xticks(range(len(pairs)))
        ax.set_xticklabels(labels)
        ax.set_ylabel("% of session")
        ax.set_title("Time spent in proximity", loc="left")
        ax.grid(True, axis="y", alpha=0.6)
        ax.set_axisbelow(True)
        ax.margins(y=0.18)

        # (d) trail overlap -- does one animal retrace the other's path?
        if has_trail:
            ax = axes[3]
            thr = self.pcfg.get("trajectory_similarity", {}).get(
                "trail_min_overlap_frac", 0.3)
            for (a, b), col, lab in zip(pairs, pair_col, labels):
                sub = ia[(ia["track_a"] == a) & (ia["track_b"] == b)
                         ].sort_values("time_min")
                ov = sub[["trail_overlap_ab", "trail_overlap_ba"]].max(axis=1)
                ax.plot(sub["time_min"].to_numpy(dtype=float),
                        ov.to_numpy(dtype=float), color=col, lw=1.2, label=lab)
            ax.axhline(thr, color=P.INK, lw=0.9)
            ax.annotate(f"following threshold {thr:g}",
                        xy=(1.004, thr), xycoords=("axes fraction", "data"),
                        ha="left", va="center", color=P.INK,
                        fontsize=self.style.font_size_legend,
                        annotation_clip=False)
            ax.set_ylim(0, 1)
            ax.set_ylabel("Trail overlap")
            title = "Trail following"
            # A flat line here is an artefact, not a result: the sliding
            # window is longer than the session, so there is only one
            # window's worth of data to plot.
            win_min = self.pcfg.get("trajectory_similarity", {}).get(
                "sliding_window_min", 20)
            if win_min >= tmax:
                title += (f"  ·  window ({win_min:g} min) exceeds the "
                          f"{tmax:.1f} min session — single value per pair")
                ax.set_title(title, loc="left",
                             color=P.STATUS["serious"])
            else:
                ax.set_title(title, loc="left")
            ax.grid(True, axis="y", alpha=0.6)
            ax.set_axisbelow(True)
            time_axis(ax, ia["time_min"].to_numpy(dtype=float))

        fig.suptitle("Social interaction", x=0.02, ha="left",
                     fontweight="bold")
        self._save(fig, "interanimal", "social_overview")

    # ── Orchestration ────────────────────────────────────────────────────
    def generate_all(self, tracks, metrics_df, interanimal_df=None,
                     rolling_df=None, cumulative_df=None,
                     zone_trans_df=None):
        """Render the full figure set, logging (not raising) per-figure errors."""
        jobs = [
            ("tracking QC", lambda: self._tracking_qc(metrics_df, tracks)),
            ("spatial overview", lambda: self._spatial_overview(tracks)),
            ("occupancy", lambda: self._occupancy(tracks)),
            ("occupancy enrichment",
             lambda: self._occupancy_enrichment(tracks)),
            ("speed time series",
             lambda: self._speed_timeseries(metrics_df)),
            ("speed distribution",
             lambda: self._speed_distribution(metrics_df)),
            ("bout dynamics", lambda: self._bout_dynamics(metrics_df)),
            ("time blocks", lambda: self._time_blocks(metrics_df)),
            ("ethogram", lambda: self._ethogram(metrics_df)),
        ]
        if cumulative_df is not None and not cumulative_df.empty:
            jobs.append(("cumulative",
                         lambda: self._cumulative_plots(cumulative_df)))
        if zone_trans_df is not None and not zone_trans_df.empty:
            all_ids = (self._track_ids(metrics_df)
                       if metrics_df is not None and not metrics_df.empty
                       else None)
            jobs.append(("zone transitions",
                         lambda: self._zone_transition_plot(
                             zone_trans_df, all_ids)))
        if interanimal_df is not None and not interanimal_df.empty:
            jobs.append(("social overview",
                         lambda: self._interanimal_plots(interanimal_df)))

        failures = []
        for nm, fn in jobs:
            try:
                fn()
                logging.info(f"  Plot done: {nm}")
            except Exception as e:
                failures.append(nm)
                logging.error(
                    f"  Plot FAILED ({nm}): {e}\n{traceback.format_exc()}")
        if failures:
            logging.warning(f"{len(failures)} figure(s) failed: "
                            f"{', '.join(failures)}")
        return failures

    def generate_gif(self, tracks):
        if not _IMAGEIO_OK:
            logging.warning("imageio not available -- skipping animated GIF.")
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
        bin_sz = max(2, int(self.style.occupancy_bin_px))
        out = self.dirs["heatmaps"] / f"animated_heatmap{self.suffix}.gif"
        if w <= 0 or h <= 0:
            logging.warning("GIF skipped: display dimensions are zero.")
            return

        xs = [self._xy(tracks, t) for t in range(tracks.shape[1])]
        windows = []
        for f_end in range(step, nf + step, step):
            f_end = min(f_end, nf)
            f_start = max(0, f_end - win_f)
            cx = np.concatenate([x[f_start:f_end] for x, _ in xs])
            cy = np.concatenate([y[f_start:f_end] for _, y in xs])
            ok = np.isfinite(cx) & np.isfinite(cy)
            if ok.sum() < 5:
                continue
            hm, _, _ = np.histogram2d(
                cx[ok], cy[ok],
                bins=[max(1, w // bin_sz), max(1, h // bin_sz)],
                range=[[0, w], [0, h]])
            windows.append((f_end, hm / self.fps))
            if f_end >= nf:
                break
        if not windows:
            return
        # One scale for the whole animation: a per-frame rescale makes every
        # window look equally busy and hides the actual change over time.
        vmax = max(float(np.percentile(g[g > 0], 98)) if (g > 0).any() else 0.0
                   for _, g in windows) or 1e-6

        frames_gif = []
        for f_end, grid in windows:
            fig, ax = plt.subplots(figsize=(6, 5))
            ax.imshow(np.ma.masked_where(grid <= 0, grid).T, origin="upper",
                      cmap=P.SEQUENTIAL, vmin=0, vmax=vmax,
                      extent=[0, w, h, 0], aspect="equal")
            self._annot(ax)
            self._arena_axes(ax)
            ax.text(0.02, 0.97, f"{f_end / (self.fps * 60.0):.1f} min",
                    transform=ax.transAxes, fontsize=9, fontweight="bold",
                    va="top", ha="left",
                    bbox=dict(boxstyle="round,pad=0.25", fc=P.SURFACE,
                              ec=P.GRID, alpha=0.9))
            fig.canvas.draw()
            rgba = np.asarray(fig.canvas.buffer_rgba())
            frames_gif.append(rgba[:, :, :3].copy())
            plt.close(fig)

        imageio.mimsave(str(out), frames_gif, fps=self.style.gif_fps, loop=0)
        logging.info(f"Saved animated GIF -> {out.name} "
                     f"({len(frames_gif)} frames)")


# ── Session entry point ─────────────────────────────────────────────────────

_CSV_FOR = {
    "perframe": "metrics_perframe.csv",
    "rolling": "metrics_rolling.csv",
    "cumulative": "metrics_cumulative.csv",
    "interanimal": "interanimal_metrics.csv",
    "zone_trans": "zone_transitions.csv",
}


def render_session_figures(output_dir, cfg: dict, suffix: str = "",
                           make_gif: bool = False):
    """Render the standard figure set for one already-analysed video session.

    Reads everything from *output_dir*: ``data/full_length_tracks.slp``,
    ``analysis_config.json`` and the metric CSVs written by step 5.  Returns
    the list of figure paths written (empty if the session has not been
    analysed yet).
    """
    from pathlib import Path

    from sleap_pipeline.io_utils import load_slp_to_array, read_metrics_csv
    from sleap_pipeline.utils import make_output_dirs

    output_dir = Path(output_dir)
    data_dir = output_dir / "data"
    slp = data_dir / "full_length_tracks.slp"
    acfg_path = output_dir / "analysis_config.json"
    if not slp.exists() or not acfg_path.exists():
        logging.warning(
            f"Figures skipped for {output_dir.name}: need "
            f"data/full_length_tracks.slp and analysis_config.json "
            f"(run steps 1-5 first).")
        return []

    import json
    acfg = json.loads(acfg_path.read_text())
    fps = (acfg.get("fps")
           or cfg.get("tracking", {}).get("fps_fallback", 25.0))
    acfg.setdefault("fps", fps)

    max_animals = int(cfg.get("tracking", {}).get("max_real_animals", 6))
    tracks, node_names, _labels = load_slp_to_array(
        slp, max_animals=max_animals)
    # load_slp_to_array pads the track axis to max_animals with NaN. An
    # all-NaN slot is not an animal, and leaving it in would add an empty
    # panel to every faceted figure.
    present = ~np.isnan(tracks[..., 0]).all(axis=(0, 2))
    if present.any():
        tracks = tracks[:, present]

    img = acfg.get("image_size", {})
    img_w = int(img.get("width", 0))
    img_h = int(img.get("height", 0))
    crop = acfg.get("crop_region")
    if crop:
        transform = CoordTransform.from_crop_region(crop, img_w, img_h)
    else:
        # No crop region: fall back to the extent of the data so the arena
        # axes still have sensible limits.
        finite = np.isfinite(tracks[..., 0])
        w = int(np.nanmax(tracks[..., 0])) + 20 if finite.any() else img_w
        h = int(np.nanmax(tracks[..., 1])) + 20 if finite.any() else img_h
        transform = CoordTransform(no_crop=True, img_w=max(w, img_w),
                                   img_h=max(h, img_h))

    frames = {}
    for key, name in _CSV_FOR.items():
        p = data_dir / name
        frames[key] = read_metrics_csv(p) if p.exists() else pd.DataFrame()
    if frames["perframe"].empty:
        logging.warning(
            f"Figures skipped for {output_dir.name}: "
            f"{_CSV_FOR['perframe']} missing or empty.")
        return []

    dirs = make_output_dirs(output_dir)
    gen = PlotGenerator(dirs, acfg, cfg, node_names, fps, transform,
                        arena_frame=None, suffix=suffix)
    gen.generate_all(tracks, frames["perframe"],
                     interanimal_df=frames["interanimal"],
                     rolling_df=frames["rolling"],
                     cumulative_df=frames["cumulative"],
                     zone_trans_df=frames["zone_trans"])
    if make_gif:
        gen.generate_gif(tracks)

    written = sorted((output_dir / "plots").glob("**/*.png"))
    logging.info(f"Figures written: {len(written)} -> {output_dir / 'plots'}")
    return written


# ── Experiment-level aggregate plots ────────────────────────────────────────

def plot_condition_comparison(
    metric: str,
    cond_stats: "ConditionStats",
    comparisons: "ComparisonResults | None" = None,
    title: str | None = None,
    figsize: tuple = (6, 5),
    seed: int = 0,
) -> "plt.Figure":
    """Condition means with SEM, every replicate shown, significance brackets.

    The individual points are not decoration: a bar plus an error bar is
    compatible with far too many underlying distributions, and with small n
    the replicates *are* the evidence.  ``n`` is printed under each bar so the
    error bar can be interpreted.
    """
    fig, ax = plt.subplots(figsize=figsize)
    conditions = list(cond_stats.conditions)
    rng = np.random.default_rng(seed)

    for xi, cond in enumerate(conditions):
        mean_val = cond_stats.mean[cond].get(metric, float("nan"))
        sem_val = cond_stats.sem[cond].get(metric, float("nan"))
        ind_vals = list(cond_stats.individual_values[cond].get(metric, []))
        colour = P.track_colour(xi)
        ax.bar(xi, mean_val, yerr=sem_val, capsize=4, width=0.62,
               color=colour, alpha=0.35, linewidth=0,
               error_kw={"ecolor": P.INK_MUTED, "elinewidth": 1.2})
        if ind_vals:
            # Independent jitter per condition; a shared seeded RandomState
            # gave every condition the same offsets, so points lined up in
            # columns and read as structure that is not in the data.
            jitter = (rng.random(len(ind_vals)) - 0.5) * 0.34
            ax.scatter(xi + jitter, ind_vals, s=26, zorder=3,
                       facecolor=colour, edgecolor=P.SURFACE, linewidth=1.2)
        ax.annotate(f"n={cond_stats.n.get(cond, len(ind_vals))}",
                    (xi, 0), xytext=(0, -18), textcoords="offset points",
                    ha="center", va="top", color=P.INK_MUTED, fontsize=9,
                    annotation_clip=False)

    # Significance brackets, stacked so multiple pairs never overlap.
    if comparisons is not None:
        y_lo, y_top = ax.get_ylim()
        step = (y_top - y_lo) * 0.09
        level = 0
        for a, b in comparisons.pairs:
            if a not in conditions or b not in conditions:
                continue
            sig = comparisons.significance.get(
                f"{a}_vs_{b}", {}).get(metric, "n/a")
            if sig == "n/a":
                continue
            xa, xb = conditions.index(a), conditions.index(b)
            y = y_top + step * (level + 0.6)
            ax.plot([xa, xa, xb, xb],
                    [y - step * 0.25, y, y, y - step * 0.25],
                    color=P.INK_MUTED, lw=1.1, clip_on=False)
            ax.text((xa + xb) / 2, y + step * 0.06, sig, ha="center",
                    va="bottom", fontsize=10, color=P.INK)
            level += 1
        if level:
            ax.set_ylim(y_lo, y_top + step * (level + 1.0))

    ax.set_xticks(range(len(conditions)))
    ax.set_xticklabels(conditions)
    ax.set_ylabel(metric.replace("_", " "))
    ax.set_title(title or metric.replace("_", " "), loc="left")
    ax.grid(True, axis="y", alpha=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout()
    return fig


def plot_aggregate_heatmap(
    wide_df: "pd.DataFrame",
    id_col: str = "video_id",
    group_col: str = "condition",
    figsize: tuple | None = None,
    z_score: bool = True,
) -> "plt.Figure":
    """Metric matrix: rows = videos grouped by condition, columns = metrics.

    Z-scored values are signed and centred on zero, so this uses the diverging
    ramp with a neutral midpoint; raw values are unsigned magnitude and use the
    sequential ramp.  Using one colourmap for both would make "average" look
    like a category.
    """
    skip_cols = {id_col, group_col, "replicate"}
    metrics = [c for c in wide_df.columns if c not in skip_cols]
    if not metrics:
        raise ValueError("No metric columns found in wide_df")

    sorted_df = wide_df.sort_values([group_col, id_col])
    matrix = sorted_df[metrics].to_numpy(dtype=float)

    if z_score:
        col_mean = np.nanmean(matrix, axis=0)
        col_std = np.nanstd(matrix, axis=0)
        col_std[col_std == 0] = 1.0
        matrix = (matrix - col_mean) / col_std
        cmap, kw, label = P.DIVERGING, dict(vmin=-2.5, vmax=2.5), "z-score"
    else:
        cmap, kw, label = P.SEQUENTIAL, {}, "value"

    figsize = figsize or (max(6, len(metrics) * 0.7),
                          max(4, len(sorted_df) * 0.4))
    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(matrix, aspect="auto", cmap=cmap, **kw)
    ax.set_xticks(range(len(metrics)))
    ax.set_xticklabels(metrics, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(sorted_df)))
    ax.set_yticklabels(
        [f"{r[id_col]} ({r[group_col]})"
         for _, r in sorted_df[[id_col, group_col]].iterrows()],
        fontsize=7)
    # Hairline separators between condition blocks so the grouping is visible
    # without adding a second colour channel.
    groups = sorted_df[group_col].to_numpy()
    for i in np.flatnonzero(groups[1:] != groups[:-1]) + 1:
        ax.axhline(i - 0.5, color=P.SURFACE, lw=2.5)
    fig.colorbar(im, ax=ax, label=label, shrink=0.6)
    fig.tight_layout()
    return fig
