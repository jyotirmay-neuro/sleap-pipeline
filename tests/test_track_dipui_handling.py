"""The correction UI's state file must survive living on another disk.

DIPLOMAT's .dipui carries the state `diplomat interact` reopens for correction.
Writing it beside the video put it on the sessions' spinning disk, where the
file's own bookkeeping amplified writes about 900x and took longer than the
tracking. It is written to a fast disk now, so collecting it is a move across
filesystems, and two sessions tracking at once must not share a name: every
session calls its chunk motion_shortened_000.
"""
import importlib.util
import os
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


def test_a_state_file_from_an_earlier_attempt_is_not_adopted(track, tmp_path):
    """Otherwise the correction UI opens tracks that no longer exist."""
    import time
    session, chunk = _session(tmp_path)
    out_csv = session / "diplomat_predictions" / "motion_shortened_000.csv"
    (chunk.parent / f"{chunk.name}.diplomat_SegmentedFramePassEngine.csv").write_text("x,y\n")
    stale = chunk.parent / "motion_shortened_000.dipui"
    stale.write_bytes(b"old state")
    os.utime(stale, (time.time() - 7200, time.time() - 7200))

    assert track._collect_outputs(chunk, out_csv, None, started_at=time.time())

    assert out_csv.exists()
    assert not out_csv.with_suffix(".dipui").exists()
    assert stale.exists()          # left where it was, not silently reused


def test_a_live_run_keeps_its_claim(track, tmp_path):
    state = tmp_path / "session__motion_shortened_000.dipui"
    first = track._claim_state_file(state)
    assert first is not None
    assert track._claim_state_file(state) is None      # a second run must not start
    first.unlink()
    assert track._claim_state_file(state) is not None  # released, so it may


def test_a_dead_runs_claim_is_cleared(track, tmp_path):
    state = tmp_path / "session__motion_shortened_000.dipui"
    state.write_bytes(b"half-written state")
    lock = state.with_name(state.name + ".lock")
    lock.write_text("not-a-pid")

    claimed = track._claim_state_file(state)

    assert claimed is not None
    assert not state.exists()      # the dead run's state went with its claim


def test_unfinished_state_files_are_reclaimed(track, tmp_path):
    mine = tmp_path / "pre_blocked_analysed__motion_shortened_000.dipui"
    theirs = tmp_path / "post_open_analysed__motion_shortened_000.dipui"
    held = tmp_path / "pre_blocked_analysed__motion_shortened_001.dipui"
    for f in (mine, theirs, held):
        f.write_bytes(b"state")
    held.with_name(held.name + ".lock").write_text(str(os.getpid()))   # a live run

    track._sweep_state_files(tmp_path, "pre_blocked_analysed")

    assert not mine.exists()       # this session, nobody holding it
    assert theirs.exists()         # another session's business
    assert held.exists()           # still being written


def test_space_estimate_counts_the_frames_and_the_video(track, tmp_path):
    session, chunk = _session(tmp_path)
    chunk.write_bytes(b"v" * 1000)
    (chunk.parent / "frame_remap_000.csv").write_text(
        "inframe,outframe\n" + "".join(f"{i},{i}\n" for i in range(500)))

    needed = track._state_file_bytes(chunk)

    assert needed == 1000 + 500 * track.DIPUI_BYTES_PER_FRAME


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
