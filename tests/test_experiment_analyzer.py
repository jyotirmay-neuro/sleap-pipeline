"""Tests for ExperimentAnalyzer — Phase E."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import pytest

from sleap_pipeline.experiment import Experiment
from sleap_pipeline.experiment_analyzer import (
    AssayAggregateResult,
    ComparisonResults,
    ConditionStats,
    ExperimentAnalyzer,
)


# ── Fixtures ─────────────────────────────────────────────────────────────────

@pytest.fixture
def exp(tmp_path):
    return Experiment.create(
        tmp_path / "myexp", name="test",
        conditions=["ctrl", "drug"],
    )


def _make_analyzer_with_data(tmp_path):
    """Helper: analyzer backed by a synthetic session_summary_all.csv."""
    exp = Experiment.create(tmp_path / "exp2", name="t", conditions=["ctrl", "drug"])
    agg_dir = exp.aggregate_dir
    agg_dir.mkdir(exist_ok=True)
    rows = []
    for i, (cond, vals) in enumerate([
        ("ctrl", [10.0, 11.0, 9.5]),
        ("drug", [6.0, 7.0, 6.5]),
    ]):
        for j, v in enumerate(vals):
            rows.append({"video_id": f"vid{i}{j}", "condition": cond,
                         "replicate": j + 1, "total_distance_m": v})
    pd.DataFrame(rows).to_csv(agg_dir / "session_summary_all.csv", index=False)
    return ExperimentAnalyzer(exp)


# ── Task 1: Experiment analysis schema ───────────────────────────────────────

def test_analysis_defaults(exp):
    assert exp.analysis_comparison_pairs == []
    assert exp.analysis_stat_test == "mann_whitney"
    assert exp.analysis_alpha == 0.05
    assert exp.analysis_effect_size == "cohens_d"
    assert exp.analysis_mc_correction == "bonferroni"
    assert exp.expected_n_animals == {}


def test_set_analysis_config(exp):
    exp.set_analysis_config(
        comparison_pairs=[["ctrl", "drug"]],
        stat_test="ttest",
        alpha=0.01,
    )
    assert exp.analysis_comparison_pairs == [["ctrl", "drug"]]
    assert exp.analysis_stat_test == "ttest"
    assert exp.analysis_alpha == 0.01


# ── Task 2: ExperimentAnalyzer skeleton ──────────────────────────────────────

def test_analyzer_instantiates(exp):
    analyzer = ExperimentAnalyzer(exp)
    assert analyzer.exp is exp


def test_condition_stats_fields():
    cs = ConditionStats(
        conditions=["ctrl", "drug"],
        metrics=["total_distance_m"],
        mean={"ctrl": {"total_distance_m": 10.0}, "drug": {"total_distance_m": 8.0}},
        sem={"ctrl": {"total_distance_m": 0.5}, "drug": {"total_distance_m": 0.4}},
        median={"ctrl": {"total_distance_m": 10.1}, "drug": {"total_distance_m": 7.9}},
        iqr={"ctrl": {"total_distance_m": 1.2}, "drug": {"total_distance_m": 0.9}},
        n={"ctrl": 3, "drug": 3},
        individual_values={"ctrl": {"total_distance_m": [9.5, 10.0, 10.5]},
                           "drug": {"total_distance_m": [7.5, 8.0, 8.5]}},
    )
    assert cs.conditions == ["ctrl", "drug"]
    assert cs.mean["ctrl"]["total_distance_m"] == 10.0


def test_compute_condition_stats(tmp_path):
    analyzer = _make_analyzer_with_data(tmp_path)
    stats = analyzer.compute_condition_stats()
    assert "ctrl" in stats.conditions
    assert "drug" in stats.conditions
    assert "total_distance_m" in stats.metrics
    assert stats.mean["ctrl"]["total_distance_m"] == pytest.approx(10.167, abs=0.01)
    assert stats.n["ctrl"] == 3
    assert stats.n["drug"] == 3


# ── Task 3: run_comparisons ───────────────────────────────────────────────────

def test_run_comparisons_mann_whitney(tmp_path):
    analyzer = _make_analyzer_with_data(tmp_path)
    result = analyzer.run_comparisons(
        pairs=[("ctrl", "drug")], test="mann_whitney",
    )
    assert ("ctrl", "drug") in result.pairs
    pk = "ctrl_vs_drug"
    assert pk in result.p_values
    # With n=3 per group the smallest two-sided Mann-Whitney p attainable is
    # 2 / C(6,3) = 0.1, reached only when the groups are perfectly separated
    # (as they are here). Asserting < 0.1 could never pass.
    assert result.p_values[pk]["total_distance_m"] == pytest.approx(0.1)
    assert result.effect_sizes[pk]["total_distance_m"] > 0
    assert result.significance[pk]["total_distance_m"] in ("ns", "*", "**", "***")


def test_run_comparisons_ttest(tmp_path):
    analyzer = _make_analyzer_with_data(tmp_path)
    result = analyzer.run_comparisons(pairs=[("ctrl", "drug")], test="ttest")
    assert result.test == "ttest"


# ── Task 4: export_stats_report and run_assay_aggregate ──────────────────────

def test_export_stats_report(tmp_path):
    analyzer = _make_analyzer_with_data(tmp_path)
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    json_path, csv_path = analyzer.export_stats_report(out_dir)
    assert json_path.exists()
    assert csv_path.exists()
    data = json.loads(json_path.read_text())
    assert "condition_stats" in data
    assert "comparisons" in data


def test_run_assay_aggregate_returns_result(tmp_path):
    analyzer = _make_analyzer_with_data(tmp_path)

    def dummy_assay(perframe_df=None, fps=25.0, **kwargs):
        return {"score": 42.0}

    result = analyzer.run_assay_aggregate(
        assay_fn=dummy_assay,
        assay_name="dummy",
    )
    assert result.assay_name == "dummy"
    assert isinstance(result.per_video, dict)
    assert isinstance(result.condition_summary, dict)


# ── Task 5: plot functions ────────────────────────────────────────────────────

from sleap_pipeline.plots import (
    plot_aggregate_heatmap,
    plot_condition_comparison,
)


def test_plot_condition_comparison_returns_figure(tmp_path):
    analyzer = _make_analyzer_with_data(tmp_path)
    cond_stats = analyzer.compute_condition_stats()
    comparisons = analyzer.run_comparisons(pairs=[("ctrl", "drug")])
    fig = plot_condition_comparison(
        metric="total_distance_m",
        cond_stats=cond_stats,
        comparisons=comparisons,
    )
    assert isinstance(fig, plt.Figure)
    plt.close("all")


def test_plot_aggregate_heatmap_returns_figure(tmp_path):
    analyzer = _make_analyzer_with_data(tmp_path)
    wide = analyzer.build_condition_table()
    fig = plot_aggregate_heatmap(wide, id_col="video_id", group_col="condition")
    assert isinstance(fig, plt.Figure)
    plt.close("all")


# ── Task 6: CLI flag ──────────────────────────────────────────────────────────

import subprocess
import sys

# The interpreter running the tests, not a hardcoded absolute path: the old
# value pointed at a miniconda prefix that does not exist on this machine, so
# the subprocess failed with WinError 2 rather than exercising the CLI.
PYTHON = sys.executable


def test_export_stats_cli(tmp_path):
    """CLI --export-stats writes stats_report.json after --aggregate."""
    analyzer = _make_analyzer_with_data(tmp_path)
    exp_path = str(analyzer.exp.root)
    result = subprocess.run(
        [PYTHON, "-m", "sleap_pipeline", exp_path, "--export-stats"],
        capture_output=True, text=True,
    )
    assert "unrecognized arguments" not in result.stderr


# ── Task 7: aggregator integration ───────────────────────────────────────────

from sleap_pipeline.aggregator import Aggregator


def test_aggregator_build_calls_analyzer_no_crash(tmp_path):
    """Aggregator.build() with no videos should not raise."""
    exp = Experiment.create(tmp_path / "agg_exp", name="t", conditions=["ctrl"])
    agg = Aggregator(exp)
    agg.build()   # no videos -> logs warning, does not raise
