"""Hand-marked regions must survive every later run of 01_prep_data.py.

Regions are marked once, at a machine with a display. Motion detection then
runs for an hour or more, usually headless. --skip-gui used to take regions from
workflow_config.yaml and write them over analysis_config.json, replacing the
marking with the config's placeholders.
"""
import importlib.util
import json
from pathlib import Path

import pytest

WF = Path(__file__).resolve().parent.parent / "workflow_scripts"

MARKED = {
    "fps": 20.0,
    "crop_rect": [100, 50, 2000, 1300],
    "ocr_region": None,
    "zones": [{"name": "target", "coordinates": [[0, 0], [0, 10], [10, 10]]}],
    "objects": [{"name": "dish", "coordinates": [[5, 5], [5, 9], [9, 9]]}],
}
CFG = {"crop": None, "ocr_region": None,
       "zones": [{"name": "target"}], "objects": [{"name": "target"}]}


@pytest.fixture(scope="module")
def prep():
    pytest.importorskip("cv2")
    spec = importlib.util.spec_from_file_location("wf_prep", WF / "01_prep_data.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _never_open_gui(*_args, **_kwargs):
    raise AssertionError("the GUI must not open when regions are already saved")


@pytest.mark.parametrize("launch_gui", [False, True])
def test_saved_marking_is_reused_with_or_without_gui(prep, tmp_path, monkeypatch, launch_gui):
    (tmp_path / "analysis_config.json").write_text(json.dumps(MARKED))
    monkeypatch.setattr(prep, "select_all_regions", _never_open_gui)

    crop, ocr, zones, objects, from_file = prep._resolve_regions(
        tmp_path, tmp_path / "merged.mp4", CFG, launch_gui, True, False)

    assert from_file
    assert crop == MARKED["crop_rect"]
    assert zones == [{"name": "target", "points": [[0, 0], [0, 10], [10, 10]]}]
    assert objects[0]["points"] == [[5, 5], [5, 9], [9, 9]]


def test_headless_without_a_marking_uses_config(prep, tmp_path, monkeypatch):
    monkeypatch.setattr(prep, "select_all_regions", _never_open_gui)
    crop, _, zones, _, from_file = prep._resolve_regions(
        tmp_path, tmp_path / "merged.mp4", CFG, False, True, False)
    assert not from_file
    assert crop is None and zones == CFG["zones"]


def test_gui_marks_when_nothing_saved(prep, tmp_path, monkeypatch):
    marked = ([1, 2, 3, 4], None, [{"name": "z", "points": [[0, 0]]}], [])
    monkeypatch.setattr(prep, "select_all_regions", lambda *a, **k: marked)
    result = prep._resolve_regions(tmp_path, tmp_path / "merged.mp4", CFG, True, True, False)
    assert result == (*marked, False)
