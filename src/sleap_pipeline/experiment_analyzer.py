"""Experiment-level statistical analysis across conditions and replicates."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from sleap_pipeline.experiment import Experiment
from sleap_pipeline.io_utils import read_metrics_csv

logger = logging.getLogger(__name__)

_SUMMARY_ALL = "session_summary_all.csv"


def _min_attainable_p(n_a: int, n_b: int) -> float:
    """Smallest two-sided p a rank test can return for these group sizes.

    A rank test has only ``C(n_a+n_b, n_a)`` possible orderings, so its
    p-value has a hard floor. At three versus three that floor is 0.1 — no
    arrangement of the data can reach the conventional 0.05.
    """
    from math import comb
    total = comb(n_a + n_b, n_a)
    return 2.0 / total if total else 1.0


def _warn_if_underpowered(a: str, b: str, n_a: int, n_b: int,
                          alpha: float) -> None:
    """Warn when a rank test cannot reach *alpha* at these group sizes.

    Reporting "ns" for a comparison that was arithmetically incapable of
    being significant is worse than reporting nothing: it reads as evidence
    of no effect when it is only evidence of too few replicates.
    """
    if n_a < 2 or n_b < 2:
        return
    floor = _min_attainable_p(n_a, n_b)
    if floor > alpha:
        logger.warning(
            f"{a} vs {b}: n={n_a} vs {n_b} — the smallest p a rank test can "
            f"return here is {floor:.3f}, above alpha={alpha}. No result can "
            f"be significant; report the effect size and n, or use more "
            f"replicates.")


@dataclass
class ConditionStats:
    conditions: list[str]
    metrics: list[str]
    mean: dict[str, dict[str, float]]
    sem: dict[str, dict[str, float]]
    median: dict[str, dict[str, float]]
    iqr: dict[str, dict[str, float]]
    n: dict[str, int]
    individual_values: dict[str, dict[str, list[float]]]


@dataclass
class ComparisonResults:
    pairs: list[tuple[str, str]]
    test: str
    p_values: dict[str, dict[str, float]]        # [pair_key][metric]
    effect_sizes: dict[str, dict[str, float]]
    corrected_p: dict[str, dict[str, float]]
    significance: dict[str, dict[str, str]]       # "ns"|"*"|"**"|"***"


@dataclass
class AssayAggregateResult:
    assay_name: str
    per_video: dict[str, Any]           # vid_id -> assay result dict
    condition_summary: dict[str, Any]   # condition -> aggregated assay result


class ExperimentAnalyzer:
    """Condition-aware statistics and comparisons across all experiment videos."""

    def __init__(self, exp: Experiment) -> None:
        self.exp = exp
        self.agg_dir = exp.aggregate_dir

    def load_condition_table(self) -> pd.DataFrame:
        """Load session_summary_all.csv — one row per video x track."""
        p = self.agg_dir / _SUMMARY_ALL
        if not p.exists():
            raise FileNotFoundError(
                f"{_SUMMARY_ALL} not found at {p}. Run --aggregate first.")
        return read_metrics_csv(p)

    def build_condition_table(
        self,
        metric_cols: list[str] | None = None,
    ) -> pd.DataFrame:
        """Return wide table: one row per video, columns = condition/rep/metrics.

        Averages across tracks within a video to produce one row per video.
        """
        df = self.load_condition_table()
        required = {"video_id", "condition", "replicate"}
        if not required.issubset(df.columns):
            raise ValueError(f"session_summary_all.csv missing columns: "
                             f"{required - set(df.columns)}")
        numeric = df.select_dtypes(include="number").columns.tolist()
        non_meta = [c for c in numeric if c not in ("replicate",)]
        cols = metric_cols if metric_cols is not None else non_meta
        cols = [c for c in cols if c in df.columns]
        group_cols = ["video_id", "condition", "replicate"]
        return df.groupby(group_cols, as_index=False)[cols].mean()

    def compute_condition_stats(
        self,
        metric_cols: list[str] | None = None,
    ) -> ConditionStats:
        """Compute mean, SEM, median, IQR per condition per metric."""
        wide = self.build_condition_table(metric_cols)
        metrics = [c for c in wide.columns
                   if c not in ("video_id", "condition", "replicate")]
        conditions = list(wide["condition"].unique())

        mean: dict = {}
        sem: dict = {}
        median: dict = {}
        iqr: dict = {}
        n: dict = {}
        individual: dict = {}

        for cond in conditions:
            sub = wide[wide["condition"] == cond]
            n[cond] = len(sub)
            mean[cond] = {}
            sem[cond] = {}
            median[cond] = {}
            iqr[cond] = {}
            individual[cond] = {}
            for m in metrics:
                vals = sub[m].dropna().tolist()
                arr = np.array(vals, dtype=float)
                mean[cond][m] = float(np.mean(arr)) if len(arr) else float("nan")
                sem[cond][m] = (float(np.std(arr, ddof=1) / np.sqrt(len(arr)))
                                if len(arr) > 1 else float("nan"))
                median[cond][m] = float(np.median(arr)) if len(arr) else float("nan")
                q75, q25 = (np.percentile(arr, [75, 25])
                            if len(arr) > 1 else (float("nan"), float("nan")))
                iqr[cond][m] = float(q75 - q25)
                individual[cond][m] = vals

        return ConditionStats(
            conditions=conditions,
            metrics=metrics,
            mean=mean, sem=sem, median=median, iqr=iqr,
            n=n, individual_values=individual,
        )

    # ── Zone and object use (ported from workflow_scripts/04_cross_session.py) ──

    def _zone_use_session(self, entry: dict):
        """One video as a cross_session session, or None when it is not expanded yet."""
        import json

        from sleap_pipeline.body import body_positions, expected_distances, resolve_anchor
        from sleap_pipeline.config import load_with_override
        from sleap_pipeline.cross_session import make_session
        from sleap_pipeline.expansion import TRACKED, load_position_source
        from sleap_pipeline.io_utils import load_slp_to_array

        vid_id = entry["id"]
        vid_dir = self.exp.get_video_dir(vid_id)
        slp = vid_dir / "data" / "full_length_tracks.slp" if vid_dir else None
        acfg_path = vid_dir / "analysis_config.json" if vid_dir else None
        if not slp or not slp.exists() or not acfg_path.exists():
            logger.info(f"{vid_id}: no full-length tracks or analysis_config yet; skipped")
            return None, None
        cfg = load_with_override(self.exp.shared_config_path(),
                                 self.exp.video_override_path(vid_id))
        acfg = json.loads(acfg_path.read_text())
        n_animals = (cfg.get("tracking", {}) or {}).get("max_real_animals", 6)
        tracks, nodes, labels = load_slp_to_array(slp, max_animals=n_animals)
        if labels.tracks and len(labels.tracks) < tracks.shape[1]:
            tracks = tracks[:, :len(labels.tracks)]
        names = [t.name for t in labels.tracks][:tracks.shape[1]] or \
            [f"A{t + 1}" for t in range(tracks.shape[1])]
        expected, _ = expected_distances(nodes, cfg, tracks)
        pos, _ = body_positions(tracks, nodes, cfg, resolve_anchor(nodes, cfg), expected)
        source = load_position_source(vid_dir)
        tracked = (source == TRACKED) if source is not None and \
            source.shape == pos.shape[:2] else None
        fps = float(acfg.get("fps") or entry.get("detected_fps")
                    or cfg.get("tracking", {}).get("fps_fallback", 25.0))
        session = make_session(vid_id, pos, fps, acfg.get("zones", []), acfg.get("objects", []),
                               names, tracked, float(expected[0, -1]),
                               entry.get("condition", ""))
        return session, cfg

    def run_zone_use(self, pairs: list[tuple[str, str]] | None = None,
                     output_dir: Path | None = None) -> dict:
        """Zone and object use per animal, compared across conditions.

        Writes to ``aggregate/zone_use/``: per_animal_measures.csv,
        rolling_windows.csv, group_stats.csv, learning_slopes.csv,
        cutoff_sensitivity.csv and methods.md. See
        :mod:`sleap_pipeline.cross_session` for the definitions. Returns the
        paths written.
        """
        from itertools import combinations

        from sleap_pipeline import cross_session as cs

        out = Path(output_dir) if output_dir else self.agg_dir / "zone_use"
        out.mkdir(parents=True, exist_ok=True)
        sessions, opts = [], None
        for entry in self.exp.list_videos():
            session, cfg = self._zone_use_session(entry)
            if session is not None:
                sessions.append(session)
                opts = opts or {**cs.DEFAULTS, **(cfg.get("cross_session", {}) or {})}
        if not sessions:
            raise FileNotFoundError(
                "No video has full_length_tracks.slp and analysis_config.json yet. "
                "Run the pipeline through Step 7 first.")

        measures = pd.concat([cs.session_measures(s, opts) for s in sessions], ignore_index=True)
        rolling = pd.concat([cs.rolling_windows(s, opts) for s in sessions], ignore_index=True)
        cutoffs = [cs.cutoff_sensitivity(s, opts) for s in sessions]
        cutoffs = pd.concat(cutoffs, ignore_index=True) if cutoffs else pd.DataFrame()
        present = [c for c in (self.exp.conditions or sorted(measures["condition"].unique()))
                   if c in set(measures["condition"])]
        chosen = [tuple(p) for p in (pairs or self.exp.analysis_comparison_pairs)] \
            or list(combinations(present, 2))
        stats = cs.compare_groups(measures, rolling, chosen)
        slopes = cs.learning_slopes(rolling)

        written = {}
        for name, df in (("per_animal_measures", measures), ("rolling_windows", rolling),
                         ("group_stats", stats), ("learning_slopes", slopes),
                         ("cutoff_sensitivity", cutoffs)):
            path = out / f"{name}.csv"
            df.to_csv(path, index=False)
            written[name] = path
        written["methods"] = cs.write_methods(sessions, out, opts, chosen)
        logger.info(f"Zone use: {len(sessions)} video(s), {len(measures)} rows -> {out}")
        return written

    def run_coupling(self, selection: str = "all", pyspi_config: str | None = None,
                     output_dir: Path | None = None) -> dict:
        """Leader/follower measures per pair of animals, per video.

        Writes ``data/coupling_pairs.csv`` in each video (and
        ``data/coupling_pyspi.csv`` when a pyspi config is given and pyspi is
        installed), plus ``aggregate/coupling/coupling_pairs.csv`` with every
        video's rows and its condition. See :mod:`sleap_pipeline.coupling`.
        """
        from sleap_pipeline import coupling as cp

        out = Path(output_dir) if output_dir else self.agg_dir / "coupling"
        out.mkdir(parents=True, exist_ok=True)
        tables, written = [], {}
        for entry in self.exp.resolve_selection(selection):
            session, cfg = self._zone_use_session(entry)
            if session is None:
                continue
            opts = {**cp.DEFAULTS, **(cfg.get("coupling", {}) or {})}
            config = pyspi_config if pyspi_config is not None else opts.get("pyspi_config")
            result = cp.session_coupling(session["positions"], session["fps"],
                                         session["track_names"], session["tracked"],
                                         opts, use_pyspi=bool(config),
                                         pyspi_config=config or "fast")
            data_dir = self.exp.get_video_dir(entry["id"]) / "data"
            for name, df in result.items():
                path = data_dir / f"coupling_{name}.csv"
                df.to_csv(path, index=False)
                written[f"{entry['id']}:{name}"] = path
            tables.append(result["pairs"].assign(video=entry["id"],
                                                 condition=entry.get("condition", "")))
        if not tables:
            raise FileNotFoundError(
                "No selected video has full_length_tracks.slp and analysis_config.json "
                "yet. Run the pipeline through Step 7 first.")
        combined = pd.concat(tables, ignore_index=True)
        path = out / "coupling_pairs.csv"
        combined.to_csv(path, index=False)
        written["all"] = path
        return written

    def run_comparisons(
        self,
        pairs: list[tuple[str, str]] | None = None,
        test: str | None = None,
        metric_cols: list[str] | None = None,
    ) -> ComparisonResults:
        """Pairwise statistical comparisons between conditions."""
        from scipy import stats as sp_stats

        effective_test = test or self.exp.analysis_stat_test
        effective_pairs = pairs or [tuple(p) for p in self.exp.analysis_comparison_pairs]
        alpha = self.exp.analysis_alpha
        mc = self.exp.analysis_mc_correction
        effect_method = self.exp.analysis_effect_size

        wide = self.build_condition_table(metric_cols)
        metrics = [c for c in wide.columns
                   if c not in ("video_id", "condition", "replicate")]

        p_values: dict = {}
        effect_sizes: dict = {}
        raw_p_flat: list = []
        pair_metric_index: list = []  # for FDR correction ordering

        for a, b in effective_pairs:
            pk = f"{a}_vs_{b}"
            p_values[pk] = {}
            effect_sizes[pk] = {}
            vals_a = wide[wide["condition"] == a]
            vals_b = wide[wide["condition"] == b]
            if effective_test in ("mann_whitney", "kruskal"):
                _warn_if_underpowered(a, b, len(vals_a), len(vals_b), alpha)
            for m in metrics:
                x = vals_a[m].dropna().values.astype(float)
                y = vals_b[m].dropna().values.astype(float)
                if len(x) < 2 or len(y) < 2:
                    p_values[pk][m] = float("nan")
                    effect_sizes[pk][m] = float("nan")
                    raw_p_flat.append(float("nan"))
                    pair_metric_index.append((pk, m))
                    continue

                if effective_test == "mann_whitney":
                    _, p = sp_stats.mannwhitneyu(x, y, alternative="two-sided")
                elif effective_test == "ttest":
                    _, p = sp_stats.ttest_ind(x, y)
                elif effective_test == "kruskal":
                    _, p = sp_stats.kruskal(x, y)
                else:
                    _, p = sp_stats.mannwhitneyu(x, y, alternative="two-sided")

                p_values[pk][m] = float(p)
                raw_p_flat.append(float(p))
                pair_metric_index.append((pk, m))

                # Effect size
                if effect_method == "cohens_d":
                    pooled_std = np.sqrt(
                        ((len(x) - 1) * np.var(x, ddof=1)
                         + (len(y) - 1) * np.var(y, ddof=1))
                        / (len(x) + len(y) - 2)
                    )
                    d = (np.mean(x) - np.mean(y)) / pooled_std if pooled_std > 0 else 0.0
                    effect_sizes[pk][m] = float(abs(d))
                elif effect_method == "hedges_g":
                    pooled = np.sqrt(
                        ((len(x) - 1) * np.var(x, ddof=1)
                         + (len(y) - 1) * np.var(y, ddof=1))
                        / (len(x) + len(y) - 2)
                    )
                    j = 1 - (3 / (4 * (len(x) + len(y) - 2) - 1))
                    g = j * (np.mean(x) - np.mean(y)) / pooled if pooled > 0 else 0.0
                    effect_sizes[pk][m] = float(abs(g))
                else:
                    effect_sizes[pk][m] = float("nan")

        # Multiple-comparison correction
        corrected_p: dict = {pk: dict(p_values[pk]) for pk in p_values}
        valid_mask = [not np.isnan(v) for v in raw_p_flat]
        valid_ps = [v for v, ok in zip(raw_p_flat, valid_mask) if ok]
        if valid_ps and mc != "none":
            try:
                from statsmodels.stats.multitest import multipletests
                _, corrected, _, _ = multipletests(valid_ps, method=mc)
                vi = 0
                for (pk, m), ok in zip(pair_metric_index, valid_mask):
                    if ok:
                        corrected_p[pk][m] = float(corrected[vi])
                        vi += 1
            except ImportError:
                logger.warning(
                    "statsmodels not installed — skipping multiple-comparison "
                    "correction. Install with: pip install statsmodels")

        # Significance stars
        significance: dict = {}
        for pk in corrected_p:
            significance[pk] = {}
            for m, p in corrected_p[pk].items():
                if np.isnan(p):
                    significance[pk][m] = "n/a"
                elif p < 0.001:
                    significance[pk][m] = "***"
                elif p < 0.01:
                    significance[pk][m] = "**"
                elif p < alpha:
                    significance[pk][m] = "*"
                else:
                    significance[pk][m] = "ns"

        return ComparisonResults(
            pairs=list(effective_pairs),
            test=effective_test,
            p_values=p_values,
            effect_sizes=effect_sizes,
            corrected_p=corrected_p,
            significance=significance,
        )

    def export_stats_report(
        self,
        output_dir: Path | None = None,
        metric_cols: list[str] | None = None,
        pairs: list[tuple[str, str]] | None = None,
    ) -> tuple[Path, Path]:
        """Write aggregate/stats_report.json and stats_report.csv.

        Returns (json_path, csv_path).
        """
        out = output_dir or self.agg_dir
        out.mkdir(exist_ok=True)

        cond_stats = self.compute_condition_stats(metric_cols)
        comparisons = self.run_comparisons(pairs=pairs, metric_cols=metric_cols)

        # JSON report
        report = {
            "experiment": self.exp.name,
            "condition_stats": {
                "conditions": cond_stats.conditions,
                "metrics": cond_stats.metrics,
                "n": cond_stats.n,
                "mean": cond_stats.mean,
                "sem": cond_stats.sem,
                "median": cond_stats.median,
                "iqr": cond_stats.iqr,
            },
            "comparisons": {
                "test": comparisons.test,
                "pairs": [f"{a}_vs_{b}" for a, b in comparisons.pairs],
                "p_values": comparisons.p_values,
                "corrected_p": comparisons.corrected_p,
                "effect_sizes": comparisons.effect_sizes,
                "significance": comparisons.significance,
            },
        }
        import json
        json_path = out / "stats_report.json"
        json_path.write_text(json.dumps(report, indent=2))

        # CSV report — one row per condition x metric
        rows = []
        for cond in cond_stats.conditions:
            for m in cond_stats.metrics:
                row = {
                    "condition": cond,
                    "metric": m,
                    "n": cond_stats.n[cond],
                    "mean": cond_stats.mean[cond].get(m),
                    "sem": cond_stats.sem[cond].get(m),
                    "median": cond_stats.median[cond].get(m),
                    "iqr": cond_stats.iqr[cond].get(m),
                }
                for a, b in comparisons.pairs:
                    pk = f"{a}_vs_{b}"
                    if cond in (a, b):
                        row[f"p_{pk}"] = comparisons.corrected_p.get(pk, {}).get(m)
                        row[f"sig_{pk}"] = comparisons.significance.get(pk, {}).get(m)
                        row[f"d_{pk}"] = comparisons.effect_sizes.get(pk, {}).get(m)
                rows.append(row)

        csv_path = out / "stats_report.csv"
        pd.DataFrame(rows).to_csv(csv_path, index=False)
        logger.info(f"Stats report written: {json_path}, {csv_path}")
        return json_path, csv_path

    def run_assay_aggregate(
        self,
        assay_fn: Callable,
        assay_name: str,
        assay_kwargs: dict | None = None,
    ) -> AssayAggregateResult:
        """Run an assay callable on every video's perframe CSV.

        assay_fn signature: fn(perframe_df=df, fps=fps, **assay_kwargs) -> dict
        """
        kwargs = assay_kwargs or {}
        per_video: dict = {}
        condition_raw: dict[str, list] = {}

        for v in self.exp.list_videos():
            vid_id = v["id"]
            vid_dir = self.exp.get_video_dir(vid_id)
            if vid_dir is None:
                continue
            perframe_path = vid_dir / "data" / "metrics_perframe.csv"
            if not perframe_path.exists():
                logger.warning(f"No perframe CSV for {vid_id}; skipping assay.")
                continue
            df = read_metrics_csv(perframe_path)
            fps = (v.get("detected_fps")
                   or self.exp.expected_fps or 25.0)
            try:
                result = assay_fn(perframe_df=df, fps=fps, **kwargs)
                per_video[vid_id] = result
                cond = v["condition"]
                condition_raw.setdefault(cond, []).append(result)
            except Exception as exc:
                logger.warning(f"Assay {assay_name} failed for {vid_id}: {exc}")

        # Condition summary: mean numeric values across videos
        condition_summary: dict = {}
        for cond, results in condition_raw.items():
            summary: dict = {}
            if results:
                all_keys = results[0].keys() if hasattr(results[0], "keys") else []
                for k in all_keys:
                    vals = [r[k] for r in results
                            if isinstance(r.get(k), (int, float))
                            and not np.isnan(float(r[k]))]
                    summary[k] = float(np.mean(vals)) if vals else float("nan")
            condition_summary[cond] = summary

        return AssayAggregateResult(
            assay_name=assay_name,
            per_video=per_video,
            condition_summary=condition_summary,
        )
