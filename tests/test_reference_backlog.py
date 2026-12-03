"""Known-answer checks for the three backlog analyses."""
import numpy as np
import pandas as pd
import pytest
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sleap_pipeline.reference.circadian_locomotion import compute_circadian, plot_circadian
from sleap_pipeline.reference.rotarod import compute_rotarod, plot_rotarod
from sleap_pipeline.reference.anxiety_composite import compute_anxiety_composite, plot_anxiety_composite


def recording(n=40):
    return pd.DataFrame({"frame": np.arange(n), "track_id": 0,
                         "time_sec": np.arange(n) / 10,
                         "velocity_px_s": 10., "x": 20., "y": 30.,
                         "zone": "center"})


def test_distance_and_rest_bouts():
    df = recording()
    df.loc[10:19, "velocity_px_s"] = 0
    result = compute_circadian(df, fps=10, bin_size_sec=2)
    assert result[0]["distance_per_bin"] == {0: 10., 1: 20.}
    assert result[0]["rest_bout_count"] == 1
    assert np.isnan(result[0]["activity_rhythm_index"])


def test_fit_known_rhythm():
    df = recording(120)
    df["velocity_px_s"] = 10 + 4 * np.cos(2*np.pi*(df.frame + .5)/40)
    result = compute_circadian(df, fps=1, bin_size_sec=1, period_sec=40)
    assert result[0]["activity_rhythm_index"] == pytest.approx(.4)


def test_fall_candidate_and_no_fall():
    df = recording()
    assert not compute_rotarod(df, fps=10)[0]["fall_candidate"]
    df.loc[20:, ["x", "y"]] = np.nan
    row = compute_rotarod(df, fps=10)[0]
    assert row["fall_candidate"]
    assert row["latency_to_fall_s"] == 1.6
    assert row["coherence_score"] == 1.


def test_held_positions_count_as_detection_loss():
    df = recording()
    df["position_source"] = 1
    df.loc[20:, "position_source"] = 3
    assert compute_rotarod(df, fps=10)[0]["fall_candidate"]


def test_anxiety_requires_reference_for_single_animal():
    df = recording()
    result = compute_anxiety_composite(df, fps=10, weights={"center_time_pct": -1})
    assert np.isnan(result[0]["composite_z_score"])
    result = compute_anxiety_composite(df, fps=10, weights={"center_time_pct": -1},
                                       reference_stats={"center_time_pct": (50, 25)})
    assert result[0]["composite_z_score"] == -2.


@pytest.mark.parametrize("compute,plot", [(compute_circadian, plot_circadian),
                                         (compute_rotarod, plot_rotarod),
                                         (compute_anxiety_composite, plot_anxiety_composite)])
def test_plots_accept_empty_results(compute, plot):
    df = recording().iloc[:0]
    fig = plot(compute(df, fps=10))
    assert isinstance(fig, plt.Figure)
    plt.close(fig)


def test_registry_exposes_callable():
    from sleap_pipeline.notebook_blocks import list_reference_scripts
    meta = dict(list_reference_scripts())["circadian_locomotion"]
    assert "compute_circadian" in meta["callable_import"]
    assert "fps=FPS" in meta["callable_example"]


def test_windows_pid_probe_never_sends_a_signal(monkeypatch):
    import os
    from sleap_pipeline import dipui_store
    if os.name != "nt":
        pytest.skip("Windows process probe")
    def forbidden(*args):
        raise AssertionError("Liveness check sent a signal")
    monkeypatch.setattr(dipui_store.os, "kill", forbidden)
    assert dipui_store._pid_alive(os.getpid())
    assert not dipui_store._pid_alive(-1)
