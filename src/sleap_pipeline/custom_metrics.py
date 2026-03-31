"""Custom metrics: user-defined formulas and plots from pipeline config."""

import logging
import re
import traceback
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sleap_pipeline.plots import PlotStyle

# Patterns blocked from formulas to prevent arbitrary code execution.
_BLOCKED_PATTERNS = [
    re.compile(p, re.IGNORECASE) for p in [
        r"\bimport\b", r"\bexec\b", r"\beval\b", r"__\w+__",
        r"\bopen\s*\(", r"\bos\b\.\b", r"\bsys\b\.\b",
        r"\bsubprocess\b", r"\bglobals\b", r"\blocals\b",
        r"\bgetattr\b", r"\bsetattr\b", r"\bdelattr\b",
        r"\bcompile\b", r"\bbreakpoint\b",
    ]
]

SUPPORTED_PLOT_TYPES = {"timeseries", "histogram", "bar", "scatter", "heatmap_1d"}


# ── Formula validation & evaluation ────────────────────────────────────────


def _validate_formula(formula: str, metric_name: str) -> None:
    """Raise ValueError if *formula* contains blocked patterns."""
    for pat in _BLOCKED_PATTERNS:
        if pat.search(formula):
            raise ValueError(
                f"Custom metric '{metric_name}': formula contains "
                f"blocked pattern ({pat.pattern}): {formula!r}")


def _safe_eval(df: pd.DataFrame, formula: str,
               metric_name: str) -> pd.Series:
    """Evaluate *formula* against *df* using pandas eval (numexpr engine).

    Falls back to the Python engine when numexpr is unavailable or when the
    formula uses features not supported by numexpr (e.g. boolean column refs).
    """
    _validate_formula(formula, metric_name)
    try:
        result = df.eval(formula, engine="numexpr")
    except Exception:
        # numexpr doesn't support all expressions; fall back to python engine
        try:
            result = df.eval(formula, engine="python")
        except Exception as exc:
            available = ", ".join(sorted(df.columns))
            raise ValueError(
                f"Custom metric '{metric_name}': failed to evaluate "
                f"formula {formula!r}.\n"
                f"  Error: {exc}\n"
                f"  Available columns: {available}"
            ) from exc
    return result


# ── CustomMetricsEngine ────────────────────────────────────────────────────


class CustomMetricsEngine:
    """Evaluate user-defined formulas on metrics DataFrames."""

    def __init__(self, config: dict) -> None:
        self.perframe_defs: list = config.get("perframe", []) or []
        self.summary_defs: list = config.get("summary", []) or []
        self.interanimal_defs: list = config.get("interanimal", []) or []
        self.plot_defs: list = config.get("plots", []) or []

    @property
    def has_definitions(self) -> bool:
        return bool(self.perframe_defs or self.summary_defs
                    or self.interanimal_defs)

    @property
    def has_plots(self) -> bool:
        return bool(self.plot_defs)

    # ── validation ──────────────────────────────────────────────────────

    def validate_config(self) -> List[str]:
        """Check all formulas for blocked patterns. Returns list of errors."""
        errors: List[str] = []
        for scope, defs in [("perframe", self.perframe_defs),
                            ("summary", self.summary_defs),
                            ("interanimal", self.interanimal_defs)]:
            for d in defs:
                name = d.get("name", "<unnamed>")
                formula = d.get("formula", "")
                if not name or not formula:
                    errors.append(
                        f"{scope}: metric missing 'name' or 'formula'")
                    continue
                try:
                    _validate_formula(formula, name)
                except ValueError as exc:
                    errors.append(str(exc))
        for p in self.plot_defs:
            pt = p.get("type", "")
            if pt not in SUPPORTED_PLOT_TYPES:
                errors.append(
                    f"Plot '{p.get('name', '?')}': unsupported type "
                    f"'{pt}'. Supported: {SUPPORTED_PLOT_TYPES}")
        return errors

    # ── list available columns ──────────────────────────────────────────

    @staticmethod
    def list_available_columns(
        perframe_df: Optional[pd.DataFrame] = None,
        summary_df: Optional[pd.DataFrame] = None,
        interanimal_df: Optional[pd.DataFrame] = None,
    ) -> Dict[str, List[str]]:
        """Return available column names grouped by scope."""
        result: Dict[str, List[str]] = {}
        for label, df in [("perframe", perframe_df),
                          ("summary", summary_df),
                          ("interanimal", interanimal_df)]:
            if df is not None and not df.empty:
                result[label] = sorted(df.columns.tolist())
            else:
                result[label] = []
        return result

    # ── compute helpers ─────────────────────────────────────────────────

    def _compute_scope(self, df: pd.DataFrame,
                       defs: list, scope_name: str) -> pd.DataFrame:
        """Evaluate a list of metric definitions on *df* in order."""
        if df.empty or not defs:
            return df
        for d in defs:
            name = d.get("name", "")
            formula = d.get("formula", "")
            if not name or not formula:
                continue
            if name in df.columns:
                logging.warning(
                    f"Custom metric '{name}' ({scope_name}): "
                    f"name conflicts with existing column — skipping.")
                continue
            try:
                df[name] = _safe_eval(df, formula, name)
                nan_frac = float(df[name].isna().mean())
                if nan_frac > 0.5:
                    logging.warning(
                        f"Custom metric '{name}': {nan_frac:.0%} NaN values.")
                logging.info(
                    f"  Custom metric computed: {name} "
                    f"({scope_name}, {d.get('description', '')})")
            except Exception as exc:
                logging.error(
                    f"  Custom metric FAILED ({name}): {exc}")
        return df

    def compute_perframe(self, df: pd.DataFrame) -> pd.DataFrame:
        return self._compute_scope(df, self.perframe_defs, "perframe")

    def compute_summary(self, df: pd.DataFrame) -> pd.DataFrame:
        return self._compute_scope(df, self.summary_defs, "summary")

    def compute_interanimal(self, df: pd.DataFrame) -> pd.DataFrame:
        return self._compute_scope(df, self.interanimal_defs, "interanimal")


# ── CustomPlotGenerator ────────────────────────────────────────────────────


class CustomPlotGenerator:
    """Generate user-configured plots for custom metrics."""

    def __init__(self, plot_configs: list, style: PlotStyle,
                 output_dir: Path, track_colours: list,
                 suffix: str = "") -> None:
        self.plot_configs = plot_configs or []
        self.style = style
        self.output_dir = output_dir
        self.track_colours = track_colours or []
        self.suffix = suffix

    def _tc(self, t: int) -> str:
        if self.track_colours:
            return self.track_colours[t % len(self.track_colours)]
        return f"C{t}"

    def _save(self, fig, name: str) -> None:
        out = self.output_dir / (name + self.suffix + ".png")
        fig.savefig(out, dpi=self.style.dpi, bbox_inches="tight",
                    facecolor="white")
        plt.close(fig)

    # ── dispatch ────────────────────────────────────────────────────────

    def generate_all(self, dataframes: Dict[str, pd.DataFrame]) -> None:
        if not self.plot_configs:
            return
        dispatchers = {
            "timeseries": self._plot_timeseries,
            "histogram": self._plot_histogram,
            "bar": self._plot_bar,
            "scatter": self._plot_scatter,
            "heatmap_1d": self._plot_heatmap_1d,
        }
        for pcfg in self.plot_configs:
            ptype = pcfg.get("type", "")
            pname = pcfg.get("name", "custom_plot")
            scope = pcfg.get("scope", "perframe")
            df = dataframes.get(scope)
            if df is None or df.empty:
                logging.warning(
                    f"Custom plot '{pname}': scope '{scope}' has no data.")
                continue
            fn = dispatchers.get(ptype)
            if fn is None:
                logging.warning(
                    f"Custom plot '{pname}': unknown type '{ptype}'.")
                continue
            try:
                fn(df, pcfg)
                logging.info(f"  Custom plot done: {pname}")
            except Exception as exc:
                logging.error(
                    f"  Custom plot FAILED ({pname}): {exc}\n"
                    f"{traceback.format_exc()}")

    # ── plot types ──────────────────────────────────────────────────────

    def _plot_timeseries(self, df: pd.DataFrame, pcfg: dict) -> None:
        x_col = pcfg.get("x_column", "time_sec")
        y_col = pcfg.get("y_column", "")
        per_track = pcfg.get("per_track", False)
        title = pcfg.get("title", y_col)
        ylabel = pcfg.get("ylabel", y_col)
        xlabel = pcfg.get("xlabel", "Time (s)")
        name = pcfg.get("name", "timeseries")

        if y_col not in df.columns:
            logging.warning(
                f"Custom plot '{name}': column '{y_col}' not found.")
            return

        fig, ax = plt.subplots(
            figsize=(self.style.fig_width, self.style.fig_height))

        if per_track and "track_id" in df.columns:
            for t in sorted(df["track_id"].unique()):
                sub = df[df["track_id"] == t].sort_values(x_col)
                ax.plot(sub[x_col], sub[y_col], color=self._tc(int(t)),
                        lw=self.style.line_width_track,
                        alpha=self.style.track_alpha,
                        label=f"Track {t}")
            ax.legend(fontsize=self.style.font_size_legend)
        else:
            ax.plot(df[x_col], df[y_col], color="black",
                    lw=self.style.line_width_track)

        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        self._save(fig, name)

    def _plot_histogram(self, df: pd.DataFrame, pcfg: dict) -> None:
        col = pcfg.get("column", pcfg.get("y_column", ""))
        per_track = pcfg.get("per_track", False)
        bins = pcfg.get("bins", 50)
        title = pcfg.get("title", col)
        xlabel = pcfg.get("xlabel", col)
        name = pcfg.get("name", "histogram")

        if col not in df.columns:
            logging.warning(
                f"Custom plot '{name}': column '{col}' not found.")
            return

        fig, ax = plt.subplots(
            figsize=(self.style.fig_width, self.style.fig_height))

        if per_track and "track_id" in df.columns:
            for t in sorted(df["track_id"].unique()):
                sub = df[df["track_id"] == t]
                vals = sub[col].dropna()
                if len(vals) > 0:
                    ax.hist(vals, bins=bins, color=self._tc(int(t)),
                            alpha=0.5, label=f"Track {t}")
            ax.legend(fontsize=self.style.font_size_legend)
        else:
            vals = df[col].dropna()
            if len(vals) > 0:
                ax.hist(vals, bins=bins, color="#1f77b4", alpha=0.8)

        ax.set_xlabel(xlabel)
        ax.set_ylabel("Count")
        ax.set_title(title)
        self._save(fig, name)

    def _plot_bar(self, df: pd.DataFrame, pcfg: dict) -> None:
        col = pcfg.get("column", pcfg.get("y_column", ""))
        group_by = pcfg.get("group_by", "track_id")
        title = pcfg.get("title", col)
        ylabel = pcfg.get("ylabel", col)
        name = pcfg.get("name", "bar")

        if col not in df.columns:
            logging.warning(
                f"Custom plot '{name}': column '{col}' not found.")
            return
        if group_by not in df.columns:
            logging.warning(
                f"Custom plot '{name}': group_by '{group_by}' not found.")
            return

        grouped = df.groupby(group_by)[col].mean().dropna()
        if grouped.empty:
            return

        fig, ax = plt.subplots(
            figsize=(self.style.fig_width, self.style.fig_height))
        x_labels = [str(v) for v in grouped.index]
        x_pos = np.arange(len(x_labels))
        colours = [self._tc(i) for i in range(len(x_labels))]
        ax.bar(x_pos, grouped.values, color=colours, alpha=0.85)
        ax.set_xticks(x_pos)
        ax.set_xticklabels([f"Track {l}" if group_by == "track_id" else l
                            for l in x_labels])
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        self._save(fig, name)

    def _plot_scatter(self, df: pd.DataFrame, pcfg: dict) -> None:
        x_col = pcfg.get("x_column", "")
        y_col = pcfg.get("y_column", "")
        per_track = pcfg.get("per_track", False)
        title = pcfg.get("title", f"{y_col} vs {x_col}")
        xlabel = pcfg.get("xlabel", x_col)
        ylabel = pcfg.get("ylabel", y_col)
        name = pcfg.get("name", "scatter")

        for c in (x_col, y_col):
            if c not in df.columns:
                logging.warning(
                    f"Custom plot '{name}': column '{c}' not found.")
                return

        fig, ax = plt.subplots(
            figsize=(self.style.fig_width, self.style.fig_height))

        if per_track and "track_id" in df.columns:
            for t in sorted(df["track_id"].unique()):
                sub = df[df["track_id"] == t]
                mask = sub[x_col].notna() & sub[y_col].notna()
                ax.scatter(sub.loc[mask, x_col], sub.loc[mask, y_col],
                           color=self._tc(int(t)),
                           s=self.style.scatter_point_size,
                           alpha=max(self.style.scatter_alpha, 0.1),
                           label=f"Track {t}", linewidths=0,
                           rasterized=True)
            ax.legend(fontsize=self.style.font_size_legend)
        else:
            mask = df[x_col].notna() & df[y_col].notna()
            ax.scatter(df.loc[mask, x_col], df.loc[mask, y_col],
                       color="#1f77b4",
                       s=self.style.scatter_point_size,
                       alpha=max(self.style.scatter_alpha, 0.1),
                       linewidths=0, rasterized=True)

        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        self._save(fig, name)

    def _plot_heatmap_1d(self, df: pd.DataFrame, pcfg: dict) -> None:
        col = pcfg.get("column", pcfg.get("y_column", ""))
        time_col = pcfg.get("x_column", "time_sec")
        per_track = pcfg.get("per_track", True)
        title = pcfg.get("title", col)
        name = pcfg.get("name", "heatmap_1d")
        cmap = pcfg.get("cmap", "YlOrRd")

        if col not in df.columns or time_col not in df.columns:
            logging.warning(
                f"Custom plot '{name}': required column not found.")
            return

        if per_track and "track_id" in df.columns:
            track_ids = sorted(df["track_id"].unique())
        else:
            track_ids = [None]

        n_tracks = len(track_ids)
        max_time = df[time_col].max()
        n_bins = min(300, max(10, int(max_time)))
        bin_edges = np.linspace(0, max_time, n_bins + 1)

        matrix = np.full((n_tracks, n_bins), np.nan)
        for ri, t in enumerate(track_ids):
            sub = df if t is None else df[df["track_id"] == t]
            for bi in range(n_bins):
                mask = ((sub[time_col] >= bin_edges[bi])
                        & (sub[time_col] < bin_edges[bi + 1]))
                vals = sub.loc[mask, col].dropna()
                if len(vals) > 0:
                    matrix[ri, bi] = vals.mean()

        fig, ax = plt.subplots(
            figsize=(self.style.fig_width,
                     max(2, n_tracks * 0.5 + 1)))
        vmin = np.nanmin(matrix) if not np.all(np.isnan(matrix)) else 0
        vmax = np.nanmax(matrix) if not np.all(np.isnan(matrix)) else 1
        im = ax.imshow(matrix, aspect="auto", origin="upper",
                       cmap=cmap, vmin=vmin, vmax=vmax,
                       extent=[0, max_time, n_tracks, 0])
        fig.colorbar(im, ax=ax, fraction=0.03, pad=0.04, label=col)
        if track_ids[0] is not None:
            ax.set_yticks(np.arange(n_tracks) + 0.5)
            ax.set_yticklabels([f"Track {t}" for t in track_ids],
                               fontsize=self.style.font_size_tick)
        ax.set_xlabel("Time (s)")
        ax.set_title(title)
        self._save(fig, name)
