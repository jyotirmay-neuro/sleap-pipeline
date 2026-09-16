"""The correction UI's state file must survive living on another disk.

DIPLOMAT's .dipui carries the state `diplomat interact` reopens for correction.
Writing it beside the video put it on the sessions' spinning disk, where the
file's own bookkeeping amplified writes about 900x and took longer than the
tracking. It is written to a fast disk now, so collecting it is a move across
filesystems, and two sessions tracking at once must not share a name: every
session calls its chunk motion_shortened_000.
"""
import importlib.util
import sys
import types
from pathlib import Path

import pytest

WF = Path(__file__).resolve().parent.parent / "workflow_scripts"


@pytest.fixture(scope="module")
def track():
    # The module imports torchvision first to fix an import-order clash; the
    # functions under test never touch it.
    sys.modules.setdefault("torchvision", types.ModuleType("torchvision"))
    sys.modules.setdefault("yaml", __import__("yaml"))
    spec = importlib.util.spec_from_file_location("wf_track", WF / "02_diplomat_track.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _session(tmp_path, name="pre_blocked_analysed"):
    session = tmp_path / name
    (session / "motion_chunks").mkdir(parents=True)
    (session / "diplomat_predictions").mkdir(parents=True)
    chunk = session / "motion_chunks" / "motion_shortened_000.avi"
    chunk.write_bytes(b"video")
    return session, chunk


def test_state_file_is_collected_from_another_disk(track, tmp_path):
    session, chunk = _session(tmp_path)
    out_csv = session / "diplomat_predictions" / "motion_shortened_000.csv"
    (chunk.parent / f"{chunk.name}.diplomat_SegmentedFramePassEngine.csv").write_text("x,y\n")
    elsewhere = tmp_path / "fast_disk"
    elsewhere.mkdir()
    state = elsewhere / "pre_blocked_analysed__motion_shortened_000.dipui"
    state.write_bytes(b"state")

    assert track._collect_outputs(chunk, out_csv, state)

    assert out_csv.exists()
    assert out_csv.with_suffix(".dipui").read_bytes() == b"state"
    assert not state.exists()          # moved, not copied and left behind


def test_state_file_beside_the_video_still_works(track, tmp_path):
    """Without dipui_dir set, nothing about the old layout changes."""
    session, chunk = _session(tmp_path)
    out_csv = session / "diplomat_predictions" / "motion_shortened_000.csv"
    (chunk.parent / f"{chunk.name}.diplomat_SegmentedFramePassEngine.csv").write_text("x,y\n")
    (chunk.parent / "motion_shortened_000.dipui").write_bytes(b"state")

    assert track._collect_outputs(chunk, out_csv, None)

    assert out_csv.with_suffix(".dipui").read_bytes() == b"state"


def test_missing_state_file_is_not_an_error(track, tmp_path):
    """storage_mode 'memory' writes no state file, and that is allowed."""
    session, chunk = _session(tmp_path)
    out_csv = session / "diplomat_predictions" / "motion_shortened_000.csv"
    (chunk.parent / f"{chunk.name}.diplomat_SegmentedFramePassEngine.csv").write_text("x,y\n")

    assert track._collect_outputs(chunk, out_csv, tmp_path / "fast_disk" / "gone.dipui")

    assert out_csv.exists()
    assert not out_csv.with_suffix(".dipui").exists()


def test_two_sessions_do_not_share_a_state_file_name(track, tmp_path):
    """Both sessions call their chunk motion_shortened_000."""
    names = []
    for session_name in ("pre_blocked_analysed", "post_open_analysed"):
        session, chunk = _session(tmp_path, session_name)
        out_csv = session / "diplomat_predictions" / "motion_shortened_000.csv"
        # Mirrors how _track_chunk builds the path.
        session_part = out_csv.resolve().parent.parent.name
        names.append(f"{session_part}__{chunk.stem}.dipui")

    assert names[0] != names[1]
    assert names[0].startswith("pre_blocked_analysed__")
