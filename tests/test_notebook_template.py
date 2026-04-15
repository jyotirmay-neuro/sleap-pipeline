"""Smoke tests for notebook_template managed/user cell protocol."""
import pytest

nbformat = pytest.importorskip("nbformat")

from sleap_pipeline.experiment import Experiment
from sleap_pipeline.notebook_template import (
    build_experiment_notebook,
    build_per_video_notebook,
    _extract_user_cells,
    _merge_cells,
    _managed_code,
    _user_code,
    _anchor_cell,
)


@pytest.fixture
def simple_exp(tmp_path):
    exp = Experiment.create(
        root=tmp_path / "nb_exp",
        name="nb-test",
        conditions=["ctrl"],
    )
    return exp


@pytest.fixture
def exp_with_video(simple_exp, tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    vid_id = simple_exp.add_video(
        source_dir=src, condition="ctrl", replicate=1)
    return simple_exp, vid_id


def test_experiment_notebook_created(simple_exp):
    path = build_experiment_notebook(simple_exp)
    assert path.exists()
    assert path.suffix == ".ipynb"


def test_per_video_notebook_created(exp_with_video):
    exp, vid_id = exp_with_video
    path = build_per_video_notebook(exp, vid_id)
    assert path.exists()


def test_managed_cells_tagged(simple_exp):
    path = build_experiment_notebook(simple_exp)
    nb = nbformat.read(str(path), as_version=4)
    managed = [c for c in nb.cells
               if c.get("metadata", {}).get("pipeline_managed")]
    assert len(managed) > 0


def test_user_cells_not_tagged(simple_exp):
    path = build_experiment_notebook(simple_exp)
    nb = nbformat.read(str(path), as_version=4)
    user = [c for c in nb.cells
            if not c.get("metadata", {}).get("pipeline_managed")]
    # Template generates some one-time user cells
    assert len(user) > 0


def test_rebuild_preserves_user_cells(simple_exp):
    """User edits survive a rebuild."""
    path = build_experiment_notebook(simple_exp)
    nb = nbformat.read(str(path), as_version=4)

    # Inject a user cell
    user_cell = nbformat.v4.new_code_cell(source="# my custom analysis")
    nb.cells.append(user_cell)
    nbformat.write(nb, str(path))

    # Rebuild
    build_experiment_notebook(simple_exp)
    nb2 = nbformat.read(str(path), as_version=4)
    sources = [c.source for c in nb2.cells]
    assert any("my custom analysis" in s for s in sources)


def test_managed_cells_replaced_on_rebuild(simple_exp):
    """Rebuild does not grow managed cell count (no duplication)."""
    path = build_experiment_notebook(simple_exp)
    nb1 = nbformat.read(str(path), as_version=4)
    count1 = sum(1 for c in nb1.cells
                 if c.get("metadata", {}).get("pipeline_managed"))

    build_experiment_notebook(simple_exp)
    nb2 = nbformat.read(str(path), as_version=4)
    count2 = sum(1 for c in nb2.cells
                 if c.get("metadata", {}).get("pipeline_managed"))

    assert count2 == count1, (
        f"Rebuild grew managed cell count: {count1} → {count2}"
    )


def test_merge_cells_basic():
    """_merge_cells interleaves managed and user cells correctly."""
    anchor = _anchor_cell("setup")
    managed = _managed_code("x = 1", anchor="setup")
    user_existing = _user_code("# old user")

    fresh = [anchor, managed]
    user_by_section = {"setup": [user_existing]}
    result = _merge_cells(fresh, user_by_section)

    sources = [c["source"] for c in result]
    assert any("x = 1" in s for s in sources)
    assert any("old user" in s for s in sources)
