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


# ── frame rate ───────────────────────────────────────────────────────────────

class _Probe:
    returncode = 0
    stderr = ""

    def __init__(self, stdout):
        self.stdout = stdout


def _fake_ffprobe(monkeypatch, prep, r_rate, avg_rate):
    payload = json.dumps({"streams": [{"r_frame_rate": r_rate, "avg_frame_rate": avg_rate}]})
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/ffprobe")
    monkeypatch.setattr(prep.subprocess, "run", lambda *a, **k: _Probe(payload))


def test_fps_uses_the_nominal_rate_when_it_agrees(prep, monkeypatch, tmp_path):
    _fake_ffprobe(monkeypatch, prep, "20/1", "180000000/8999939")
    assert prep._probe_fps(tmp_path / "v.mp4") == 20.0


def test_fps_ignores_a_concat_timebase_artefact(prep, monkeypatch, tmp_path):
    """full_open's stream-copy merge: r_frame_rate 59.94 from 20 fps chunks."""
    _fake_ffprobe(monkeypatch, prep, "60000/1001", "590364493/29570513")
    assert prep._probe_fps(tmp_path / "v.mp4") == pytest.approx(19.965, abs=0.01)
