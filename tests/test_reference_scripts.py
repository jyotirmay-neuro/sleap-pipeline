"""Tests for callable reference script API.

Uses a synthetic perframe DataFrame that mimics metrics_perframe.csv output.
All assay functions must accept (perframe_df=df, fps=fps) and return a dict
with at least a 'summary' key.
"""
import numpy as np
import pandas as pd
import pytest
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


@pytest.fixture
def fps():
    return 25.0


@pytest.fixture
def n_frames():
    return 500


@pytest.fixture
def synthetic_zones():
    """Two zones: center (200x200 px) and periphery (500x500 px ring)."""
    return [
        {"name": "center", "coordinates": [[150, 150], [350, 150], [350, 350], [150, 350]]},
        {"name": "periphery", "coordinates": [[0, 0], [500, 0], [500, 500], [0, 500]]},
    ]


@pytest.fixture
def perframe_single(fps, n_frames):
    """Single-animal perframe dataframe with realistic columns."""
    rng = np.random.RandomState(42)
    t = np.arange(n_frames) / fps
    # Simple random walk
    x = np.cumsum(rng.randn(n_frames) * 3) + 250
    y = np.cumsum(rng.randn(n_frames) * 3) + 250
    x = np.clip(x, 0, 500)
    y = np.clip(y, 0, 500)
    velocity = np.sqrt(np.diff(x, prepend=x[0])**2 + np.diff(y, prepend=y[0])**2) * fps
    return pd.DataFrame({
        "frame": np.arange(n_frames),
        "time_sec": t,
        "track_id": 0,
        "video_id": "vid01",
        "condition": "ctrl",
        "replicate": 1,
        "x": x,
        "y": y,
        "velocity_px_s": velocity,
        "zone": np.where((x > 150) & (x < 350) & (y > 150) & (y < 350),
                         "center", "periphery"),
        "is_immobile": (velocity < 2.0).astype(int),
    })


@pytest.fixture
def perframe_multi(fps, n_frames):
    """Two-animal perframe dataframe."""
    rng = np.random.RandomState(99)
    dfs = []
    for tid in range(2):
        x = np.cumsum(rng.randn(n_frames) * 3) + 200 + tid * 100
        y = np.cumsum(rng.randn(n_frames) * 3) + 250
        x = np.clip(x, 0, 500)
        y = np.clip(y, 0, 500)
        velocity = np.sqrt(np.diff(x, prepend=x[0])**2 + np.diff(y, prepend=y[0])**2) * fps
        dfs.append(pd.DataFrame({
            "frame": np.arange(n_frames),
            "time_sec": np.arange(n_frames) / fps,
            "track_id": tid,
            "video_id": "vid01",
            "condition": "ctrl",
            "replicate": 1,
            "x": x, "y": y,
            "velocity_px_s": velocity,
            "zone": "periphery",
            "is_immobile": (velocity < 2.0).astype(int),
            "inter_animal_dist_px": rng.rand(n_frames) * 200,
        }))
    return pd.concat(dfs, ignore_index=True)


# ── OFT tests ─────────────────────────────────────────────────────────────────

def test_compute_oft_returns_dict(perframe_single, synthetic_zones, fps):
    from sleap_pipeline.reference.open_field_test import compute_oft
    result = compute_oft(
        perframe_df=perframe_single,
        zones=synthetic_zones,
        fps=fps,
        center_zone="center",
        periphery_zone="periphery",
    )
    assert isinstance(result, dict)
    assert "summary" in result
    assert "center_time_pct" in result["summary"] or any(
        "center_time_pct" in v for v in result.values() if isinstance(v, dict)
    )


def test_plot_oft_returns_figure(perframe_single, synthetic_zones, fps):
    from sleap_pipeline.reference.open_field_test import compute_oft, plot_oft
    result = compute_oft(perframe_df=perframe_single, zones=synthetic_zones, fps=fps)
    fig = plot_oft(result)
    assert isinstance(fig, plt.Figure)
    plt.close("all")


def test_compute_oft_movement_ds_param(perframe_single, fps):
    """movement_ds=None should not crash (backwards compat)."""
    from sleap_pipeline.reference.open_field_test import compute_oft
    result = compute_oft(perframe_df=perframe_single, fps=fps, movement_ds=None)
    assert isinstance(result, dict)


# ── Parametrized tests for all 11 remaining existing scripts ──────────────────

@pytest.mark.parametrize("module,fn", [
    ("elevated_plus_maze", "compute_epm"),
    ("social_proximity_bouts", "compute_social_proximity"),
    ("locomotion_advanced", "compute_locomotion"),
    ("novel_object_recognition", "compute_nor"),
    ("morris_water_maze", "compute_mwm"),
    ("dyadic_synchrony", "compute_dyadic_synchrony"),
    ("following_leadership", "compute_following"),
    ("msd_diffusion", "compute_msd"),
    ("turning_angles", "compute_turning_angles"),
    ("velocity_autocorrelation", "compute_velocity_autocorrelation"),
    ("ymaze_alternation", "compute_ymaze"),
])
def test_compute_fn_returns_dict(module, fn, perframe_single, fps):
    import importlib
    mod = importlib.import_module(f"sleap_pipeline.reference.{module}")
    compute_fn = getattr(mod, fn)
    result = compute_fn(perframe_df=perframe_single, fps=fps, movement_ds=None)
    assert isinstance(result, dict), f"{fn} must return dict"
    assert "summary" in result, f"{fn} must include 'summary' key"


@pytest.mark.parametrize("module,compute_fn,plot_fn", [
    ("elevated_plus_maze", "compute_epm", "plot_epm"),
    ("locomotion_advanced", "compute_locomotion", "plot_locomotion"),
    ("social_proximity_bouts", "compute_social_proximity", "plot_social_proximity"),
])
def test_plot_fn_returns_figure(module, compute_fn, plot_fn,
                                perframe_single, perframe_multi, fps):
    import importlib
    mod = importlib.import_module(f"sleap_pipeline.reference.{module}")
    df = perframe_multi if "social" in module else perframe_single
    result = getattr(mod, compute_fn)(perframe_df=df, fps=fps)
    fig = getattr(mod, plot_fn)(result)
    assert isinstance(fig, plt.Figure)
    plt.close("all")


# ── Tests for 8 new scripts ───────────────────────────────────────────────────

@pytest.mark.parametrize("module,fn", [
    ("three_chamber_sociability", "compute_three_chamber"),
    ("light_dark_box", "compute_ldb"),
    ("forced_swim_test", "compute_fst"),
    ("fear_conditioning", "compute_fear_conditioning"),
    ("resident_intruder", "compute_resident_intruder"),
    ("circadian_locomotion", "compute_circadian"),
    ("rotarod", "compute_rotarod"),
    ("anxiety_composite", "compute_anxiety_composite"),
])
def test_new_script_returns_dict(module, fn, perframe_single, fps):
    import importlib
    mod = importlib.import_module(f"sleap_pipeline.reference.{module}")
    fn_callable = getattr(mod, fn)
    result = fn_callable(perframe_df=perframe_single, fps=fps)
    assert isinstance(result, dict)
    assert "summary" in result


# ── notebook_blocks test ──────────────────────────────────────────────────────

def test_block_registry_has_callable_fields():
    from sleap_pipeline.notebook_blocks import list_reference_scripts
    scripts = list_reference_scripts()
    assert len(scripts) > 0
    # Verify the reference scripts list is non-empty (callable_import tested
    # by verifying imports work in the parametrized tests above)
    names = [stem for stem, _ in scripts]
    assert "open_field_test" in names
