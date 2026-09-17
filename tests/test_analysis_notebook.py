"""The analysis notebook must run, and its angles must mean what they say.

The notebook followed `thorax`, which does not exist on the 5-node model, so it
silently fell back to part 0 and reported the head as each animal's position.
It now places animals from the parts that agree and measures which way they
face, so these build a session whose answers are known in advance — one animal
facing the object, one facing away, one facing up the screen — and run every
cell against it.
"""
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK = ROOT / "workflow_scripts" / "analysis_notebook.ipynb"
NODES = ["c1", "c2", "c3", "c4", "c5"]
CHAIN = [16.2, 14.8, 15.5, 14.7]
CUMULATIVE = np.concatenate([[0.0], np.cumsum(CHAIN)])
ANCHOR = 2
FPS = 20.0

h5py = pytest.importorskip("h5py")
pytest.importorskip("cv2")
pytest.importorskip("matplotlib")
pytest.importorskip("yaml")


def _body(anchor_xy, facing_deg):
    """One animal's five parts, anchored at anchor_xy and facing facing_deg.

    Angles are as they look on screen: 0 points right, 90 points up, and image
    rows grow downwards, hence the negated y.
    """
    rad = np.radians(facing_deg)
    facing = np.array([np.cos(rad), -np.sin(rad)])
    head = np.asarray(anchor_xy, dtype=float) + CUMULATIVE[ANCHOR] * facing
    return np.stack([head - CUMULATIVE[i] * facing for i in range(len(NODES))])


@pytest.fixture(scope="module")
def session(tmp_path_factory):
    """A session with three animals whose headings are known."""
    root = tmp_path_factory.mktemp("run")
    (root / "workflow_scripts").mkdir()
    (root / "workflow_scripts" / "workflow_config.yaml").write_text(
        "anchor_node: c3\n"
        "diplomat:\n"
        "  predictor_settings:\n"
        "    full_passes:\n"
        "      - - CreateSkeleton\n"
        "        - part_weights: [[c1, c2, 16.2], [c2, c3, 14.8], [c3, c4, 15.5],\n"
        "                         [c4, c5, 14.7]]\n"
    )
    session = root / "session_analysed"
    session.mkdir()

    n_frames = 120
    tracks = np.full((n_frames, 3, 5, 2), np.nan, dtype=np.float32)
    for f in range(n_frames):
        tracks[f, 0] = _body((400.0, 300.0), 0.0)        # faces right, at the object
        tracks[f, 1] = _body((400.0, 600.0), 180.0)      # faces left, away from it
        tracks[f, 2] = _body((300.0 + f, 800.0), 90.0)   # faces up the screen, walking
    # One animal loses its anchor for a stretch: the others must carry it.
    tracks[40:60, 0, ANCHOR, :] = np.nan

    with h5py.File(session / "full_length_tracks.h5", "w") as fh:
        fh.create_dataset("tracks", data=tracks)
        fh.create_dataset("node_names", data=np.array(NODES, dtype="S"))
        fh.create_dataset("track_names", data=np.array(["a0", "a1", "a2"], dtype="S"))

    (session / "analysis_config.json").write_text(json.dumps({
        "fps": FPS,
        "crop_rect": [0, 0, 1200, 1000],
        "ocr_region": None,
        # Stored [y, x], as 01_prep_data writes them. The object sits to the
        # right of every animal, so "facing right" means facing it.
        "zones": [{"name": "arena", "coordinates": [[200, 200], [200, 1100],
                                                    [900, 1100], [900, 200]]}],
        "objects": [{"name": "shelter", "coordinates": [[250, 900], [250, 1000],
                                                        [350, 1000], [350, 900]]}],
    }))
    (session / "track_quality.csv").write_text(
        "track,frames_placed,coverage,duplicate_frames,jumps_over_2_bodies\n"
        "a0,120,1.0,0,0\na1,120,1.0,0,0\na2,120,1.0,0,0\n")
    return session


@pytest.fixture(scope="module")
def run(session):
    """Execute every code cell of the notebook in the session directory."""
    import matplotlib
    matplotlib.use("Agg")

    cells = [c for c in json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
             if c["cell_type"] == "code"]
    namespace = {"display": lambda *a, **k: None, "__name__": "__notebook__"}
    here = Path.cwd()
    try:
        import os
        os.chdir(session)
        for i, cell in enumerate(cells):
            source = "".join(line for line in cell["source"]
                             if not line.strip().startswith("%"))
            try:
                exec(compile(source, f"<cell {i}>", "exec"), namespace)
            except Exception as exc:       # pragma: no cover - failure detail
                pytest.fail(f"cell {i} raised {type(exc).__name__}: {exc}\n{source[:400]}")
    finally:
        os.chdir(here)
    return namespace


# ── what the notebook decided about the session ──────────────────────────────

def test_it_follows_the_anchor_part_not_part_zero(run):
    assert run["ANCHOR"] == ANCHOR
    assert run["node_names"][run["ANCHOR"]] == "c3"


def test_geometry_comes_from_the_config(run):
    assert "workflow_config" in run["GEOMETRY_SOURCE"]
    assert run["BODY_PX"] == pytest.approx(sum(CHAIN), abs=0.01)


def test_position_holds_when_the_anchor_is_lost(run):
    """Frames 40-59 have no c3; the animal must still be placed there."""
    pos = run["POS"]
    assert np.isfinite(pos[40:60, 0, 0]).all()
    assert pos[45, 0, 0] == pytest.approx(400.0, abs=1.0)
    assert pos[45, 0, 1] == pytest.approx(300.0, abs=1.0)


# ── headings ─────────────────────────────────────────────────────────────────

def test_headings_match_how_the_animals_were_built(run):
    summary = run["heading_summary"]
    assert summary.loc[0, "mean_heading_deg"] == pytest.approx(0.0, abs=1.0)
    assert abs(summary.loc[1, "mean_heading_deg"]) == pytest.approx(180.0, abs=1.0)
    assert summary.loc[2, "mean_heading_deg"] == pytest.approx(90.0, abs=1.0)


def test_a_steady_animal_has_no_spread(run):
    assert run["heading_summary"].loc[0, "spread_0_to_1"] == pytest.approx(0.0, abs=1e-3)


# ── orientation to a target ──────────────────────────────────────────────────

def _row(table, target_contains, track):
    hit = table[table["target"].str.contains(target_contains) & (table["track"] == track)]
    assert len(hit) == 1
    return hit.iloc[0]


def test_facing_the_object_reads_as_zero_degrees(run):
    row = _row(run["orientation"], "shelter", "a0")
    assert abs(row["mean_angle_deg"]) < 15         # the object is to its right
    assert row["facing_%_of_headed_frames"] == pytest.approx(100.0)


def test_facing_away_reads_as_180_degrees(run):
    row = _row(run["orientation"], "shelter", "a1")
    assert abs(row["mean_angle_deg"]) > 150
    assert row["facing_%_of_headed_frames"] == pytest.approx(0.0)


def test_relative_angle_is_signed_by_which_side_the_target_is_on(run):
    """a2 faces up the screen; the object is to its right, so the target is
    clockwise of its heading, which is the negative direction."""
    rel = run["RELATIVE"]["shelter (object)"][:, 2]
    assert np.nanmedian(rel) > 0     # heading is anticlockwise of the target


def test_every_animal_and_target_is_in_the_tables(run):
    n_targets = len(run["TARGETS"])
    assert len(run["orientation"]) == n_targets * 3
    assert len(run["occupancy"]) == n_targets * 3


def test_zone_occupancy_is_measured(run):
    """Every animal sits inside the arena zone the whole time."""
    row = _row(run["occupancy"], "arena", "a0")
    assert row["time_inside_%"] == pytest.approx(100.0)


# ── figures ──────────────────────────────────────────────────────────────────

def test_the_requested_summary_plot_exists_per_target(run):
    names = list(run["FIGURES"])
    per_target = [n for n in names if n.startswith("mean_heading_vs_")]
    assert len(per_target) == len(run["TARGETS"])


def test_the_usual_figures_are_all_there(run):
    expected = {"trajectories_all", "trajectories_per_animal", "occupancy_heatmaps",
                "speed_over_time", "speed_distribution", "distance_between_animals",
                "distance_to_targets", "orientation_roses", "facing_share",
                "mean_heading_compass", "support_over_time"}
    assert expected <= set(run["FIGURES"])


def test_figures_and_tables_are_written_out(run, session):
    out = session / "notebook_plots"
    assert (out / "trajectories_all.png").exists()
    assert (out / "heading_summary.csv").exists()
    assert (out / "target_orientation.csv").exists()


def test_notebook_is_valid_json_and_has_no_stored_output(run):
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert all(not c.get("outputs") for c in nb["cells"] if c["cell_type"] == "code")


# ── the notebook and post-processing must agree ──────────────────────────────

def test_notebook_places_animals_exactly_as_post_processing(run):
    """The notebook carries its own copy of the placement, so it can be run on
    its own; this keeps the two copies from drifting apart. The frames are
    deliberately messy: hidden parts, parts knocked off the body, and parts
    swapped in from another animal."""
    spec = importlib.util.spec_from_file_location("wf_post_for_drift",
                                                  ROOT / "workflow_scripts" / "03_post_processing.py")
    post = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(post)

    rng = np.random.default_rng(7)
    n_frames = 400
    tracks = np.empty((n_frames, 3, 5, 2), dtype=np.float32)
    for f in range(n_frames):
        for a in range(3):
            tracks[f, a] = _body((200.0 + 3 * f % 500, 150.0 + 250 * a), float(rng.uniform(-180, 180)))
    hidden = rng.random((n_frames, 3, 5)) < 0.25
    tracks[hidden] = np.nan
    knocked = rng.random((n_frames, 3, 5)) < 0.10
    tracks[knocked] += rng.uniform(15, 60, size=(int(knocked.sum()), 2)).astype(np.float32)
    swapped = rng.random(n_frames) < 0.15
    tracks[swapped, 0, 3:, :] = tracks[swapped, 1, 3:, :]

    weights = [["c1", "c2", 16.2], ["c2", "c3", 14.8], ["c3", "c4", 15.5], ["c4", "c5", 14.7]]
    expected_nb, cumulative_nb, _ = run["expected_distances"](NODES, weights, None)
    pos_nb, _, support_nb = run["body_pose"](tracks, expected_nb, cumulative_nb, ANCHOR)

    cfg = {"diplomat": {"predictor_settings": {"full_passes": [["CreateSkeleton", {"part_weights": weights}]]}}}
    expected_03, _ = post.expected_link_distances(NODES, cfg)
    pos_03, support_03 = post.body_positions(tracks, NODES, cfg, ANCHOR, expected=expected_03)

    assert np.array_equal(support_nb, support_03)
    np.testing.assert_allclose(pos_nb, pos_03, atol=1e-3, equal_nan=True)


def test_the_heading_fan_measures_each_animal_against_the_target(run):
    """The plot drawn to the sketch: one origin, the target along 0 degrees,
    and each animal's arrow turned by how far its heading was from facing it."""
    table = run["heading_vs_target"]

    def deviation(target, track):
        row = table[table["target"].str.contains(target) & (table["track"] == track)]
        assert len(row) == 1
        return float(row["mean_heading_vs_target_deg"].iloc[0])

    assert deviation("shelter", "a0") == pytest.approx(0.0, abs=1.0)
    # a1 faces left from (400, 600); the shelter lies 28.6 degrees above the
    # horizontal to its right, so it faces 151.4 degrees away from it.
    assert deviation("shelter", "a1") == pytest.approx(151.4, abs=0.5)
    # a2 faces up the screen from its average position (359.5, 800); the
    # shelter's centre (950, 300) lies 40.3 degrees above the horizontal from
    # there, so the heading is 49.7 degrees anticlockwise of the target.
    assert deviation("shelter", "a2") == pytest.approx(49.7, abs=0.5)

    figure = run["FIGURES"]["mean_heading_vs_shelter_object"]
    legend = [text.get_text() for text in figure.axes[0].get_legend().get_texts()]
    assert any(label.startswith("a2: +50°") for label in legend)


# ── where each position came from (03 writes position_source) ────────────────

@pytest.fixture(scope="module")
def session_with_sources(session, tmp_path_factory):
    """The same session, plus the record 03 now writes beside the tracks."""
    import shutil

    copy = tmp_path_factory.mktemp("sourced") / "session_analysed"
    shutil.copytree(session, copy)
    with h5py.File(copy / "full_length_tracks.h5", "r+") as fh:
        n_frames, n_animals = fh["tracks"].shape[:2]
        source = np.full((n_frames, n_animals), 1, dtype=np.uint8)   # tracked
        source[40:60, 0] = 2                                         # interpolated
        source[80:100, 1] = 3                                        # held
        source[:10, 2] = 0                                           # missing
        fh.create_dataset("position_source", data=source)
    return copy


@pytest.fixture(scope="module")
def run_with_sources(session_with_sources):
    import matplotlib
    matplotlib.use("Agg")

    cells = [c for c in json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
             if c["cell_type"] == "code"]
    namespace = {"display": lambda *a, **k: None, "__name__": "__notebook__"}
    here = Path.cwd()
    try:
        import os
        os.chdir(session_with_sources)
        for i, cell in enumerate(cells):
            source = "".join(line for line in cell["source"]
                             if not line.strip().startswith("%"))
            try:
                exec(compile(source, f"<cell {i}>", "exec"), namespace)
            except Exception as exc:       # pragma: no cover - failure detail
                pytest.fail(f"cell {i} raised {type(exc).__name__}: {exc}\n{source[:400]}")
    finally:
        os.chdir(here)
    return namespace


def test_tracked_frames_are_known_when_the_record_is_there(run_with_sources):
    tracked = run_with_sources["tracked_mask"]
    assert not tracked(0)[40:60].any()          # interpolated
    assert not tracked(1)[80:100].any()         # held
    assert not tracked(2)[:10].any()            # missing
    assert tracked(0)[:40].all() and tracked(1)[:80].all()


def test_the_breakdown_figure_is_produced(run_with_sources):
    assert "position_sources" in run_with_sources["FIGURES"]


def test_without_the_record_everything_counts_as_tracked(run):
    assert run["SOURCE"] is None
    assert run["tracked_mask"](0).all()
    assert "position_sources" not in run["FIGURES"]
