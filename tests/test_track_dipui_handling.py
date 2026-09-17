"""The correction UI's state file must survive a long, unattended run.

DIPLOMAT's .dipui carries the state `diplomat interact` reopens for correction.
Writing it beside the video put it on the sessions' spinning disk, where the
file's own bookkeeping amplified writes about 900x and took longer than the
tracking. It is written to a fast disk now, which makes collecting it a move
across filesystems, and makes one directory shared by every session. These
cover what that must survive: moves that fail, runs that crash, a second run of
the same session, reused PIDs, and sessions competing for space.
"""
import importlib.util
import os
import shutil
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
    spec = importlib.util.spec_from_file_location("wf_track", WF / "02_diplomat_track.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def fake_diplomat(monkeypatch):
    """Stands in for DIPLOMAT: writes a CSV beside the video and the state file."""
    calls = []

    def track_with(videos, predictor_settings, **kwargs):
        calls.append(predictor_settings["dipui_file"])
        video = Path(videos[0])
        (video.parent / f"{video.name}.diplomat_SegmentedFramePassEngine.csv").write_text("x,y\n")
        Path(predictor_settings["dipui_file"]).write_bytes(b"fresh state")

    module = types.ModuleType("diplomat")
    module.track_with = track_with
    monkeypatch.setitem(sys.modules, "diplomat", module)
    return calls


def _session(tmp_path, name="pre_blocked_analysed"):
    session = tmp_path / name
    (session / "motion_chunks").mkdir(parents=True)
    (session / "diplomat_predictions").mkdir(parents=True)
    chunk = session / "motion_chunks" / "motion_shortened_000.avi"
    chunk.write_bytes(b"video")
    return session, chunk, session / "diplomat_predictions" / "motion_shortened_000.csv"


def _run(track, chunk, out_csv, dipui_dir):
    return track._track_chunk(chunk=chunk, out_csv=out_csv, centroid_dir=Path("c"),
                              instance_dir=Path("i"), num_animals=5, batch_size=4,
                              predictor_name="SegmentedFramePassEngine",
                              predictor_settings={"storage_mode": "hybrid"},
                              extra_model_args={}, dipui_dir=dipui_dir)


def _live_claim(track, lock, **extra):
    """A claim held by a process that is alive: this one."""
    import json
    lock.write_text(json.dumps({"pid": os.getpid(),
                                "started": track._process_start(os.getpid()), **extra}))


# ── collecting the state file ────────────────────────────────────────────────

def test_state_file_is_collected_from_another_disk(track, tmp_path):
    session, chunk, out_csv = _session(tmp_path)
    (chunk.parent / f"{chunk.name}.diplomat_SegmentedFramePassEngine.csv").write_text("x,y\n")
    fast = tmp_path / "fast_disk"
    fast.mkdir()
    state = fast / "pre_blocked_analysed__motion_shortened_000.dipui"
    state.write_bytes(b"state")

    assert track._collect_outputs(chunk, out_csv, state)

    assert out_csv.exists()
    assert out_csv.with_suffix(".dipui").read_bytes() == b"state"
    assert not state.exists()          # moved, not copied and left behind


def test_state_file_beside_the_video_still_works(track, tmp_path):
    """Without dipui_dir set, nothing about the old layout changes."""
    session, chunk, out_csv = _session(tmp_path)
    (chunk.parent / f"{chunk.name}.diplomat_SegmentedFramePassEngine.csv").write_text("x,y\n")
    (chunk.parent / "motion_shortened_000.dipui").write_bytes(b"state")

    assert track._collect_outputs(chunk, out_csv, None)

    assert out_csv.with_suffix(".dipui").read_bytes() == b"state"


def test_missing_state_file_is_not_an_error(track, tmp_path):
    """storage_mode 'memory' writes no state file, and that is allowed."""
    session, chunk, out_csv = _session(tmp_path)
    (chunk.parent / f"{chunk.name}.diplomat_SegmentedFramePassEngine.csv").write_text("x,y\n")

    assert track._collect_outputs(chunk, out_csv, tmp_path / "fast_disk" / "gone.dipui")

    assert out_csv.exists()
    assert not out_csv.with_suffix(".dipui").exists()


def test_a_state_file_from_an_earlier_attempt_is_not_adopted(track, tmp_path):
    """Otherwise the correction UI opens tracks that no longer exist."""
    import time
    session, chunk, out_csv = _session(tmp_path)
    (chunk.parent / f"{chunk.name}.diplomat_SegmentedFramePassEngine.csv").write_text("x,y\n")
    stale = chunk.parent / "motion_shortened_000.dipui"
    stale.write_bytes(b"old state")
    os.utime(stale, (time.time() - 7200, time.time() - 7200))

    assert track._collect_outputs(chunk, out_csv, None, started_at=time.time())

    assert not out_csv.with_suffix(".dipui").exists()
    assert stale.exists()          # left where it was, not silently reused


def test_two_sessions_do_not_share_a_state_file_name(track, tmp_path):
    """Both sessions call their chunk motion_shortened_000."""
    fast = tmp_path / "fast_disk"
    paths = []
    for name in ("pre_blocked_analysed", "post_open_analysed"):
        _, chunk, out_csv = _session(tmp_path, name)
        paths.append(track._state_file_path(chunk, out_csv, fast))
    assert paths[0] != paths[1]
    assert paths[0].name.startswith("pre_blocked_analysed__")


# ── claims ───────────────────────────────────────────────────────────────────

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
    track._lock_path(state).write_text("not-a-pid")

    assert track._claim_state_file(state) is not None
    assert not state.exists()      # the dead run's state went with its claim


def test_a_reused_pid_does_not_keep_a_claim(track, tmp_path, monkeypatch):
    """The PID is alive, but it started at another time: a different process."""
    import json
    monkeypatch.setattr(track, "_process_start", lambda pid: 99999)
    state = tmp_path / "session__motion_shortened_000.dipui"
    state.write_bytes(b"orphaned state")
    track._lock_path(state).write_text(json.dumps({"pid": os.getpid(), "started": 12345}))

    assert track._claim_state_file(state) is not None
    assert not state.exists()


def test_the_claim_comes_before_the_old_state_is_removed(track, tmp_path, fake_diplomat):
    """The confirmed race: a second run deleted the first run's state file and
    only then found the claim, so the first run wrote into an unlinked file and
    ended with nothing to correct."""
    fast = tmp_path / "fast_disk"
    fast.mkdir()
    _, chunk, out_csv = _session(tmp_path)
    state = track._state_file_path(chunk, out_csv, fast)
    state.write_bytes(b"being written by the first run")
    _live_claim(track, track._lock_path(state), state="tracking")

    assert _run(track, chunk, out_csv, fast) is False

    assert state.read_bytes() == b"being written by the first run"
    assert fake_diplomat == []                          # never started tracking


def test_a_claim_is_taken_without_a_fast_disk_too(track, tmp_path, fake_diplomat):
    """Writing beside the video used to take no claim at all."""
    _, chunk, out_csv = _session(tmp_path)
    state = track._state_file_path(chunk, out_csv, None)
    _live_claim(track, track._lock_path(state), state="tracking")

    assert _run(track, chunk, out_csv, None) is False


def test_a_finished_run_releases_its_claim(track, tmp_path, fake_diplomat):
    fast = tmp_path / "fast_disk"
    fast.mkdir()
    _, chunk, out_csv = _session(tmp_path)

    assert _run(track, chunk, out_csv, fast) is True

    state = track._state_file_path(chunk, out_csv, fast)
    assert out_csv.with_suffix(".dipui").read_bytes() == b"fresh state"
    assert not state.exists()
    assert not track._lock_path(state).exists()


# ── when the move fails ──────────────────────────────────────────────────────

def test_a_failed_move_is_kept_and_retried(track, tmp_path, fake_diplomat, monkeypatch):
    """It used to report success and leave the state to be swept away."""
    fast = tmp_path / "fast_disk"
    fast.mkdir()
    _, chunk, out_csv = _session(tmp_path)
    state = track._state_file_path(chunk, out_csv, fast)

    real_move = shutil.move

    def disk_full(src, dst, *args, **kwargs):
        if str(src).endswith(".dipui"):
            raise OSError("No space left on device")
        return real_move(src, dst, *args, **kwargs)

    monkeypatch.setattr(shutil, "move", disk_full)
    assert _run(track, chunk, out_csv, fast) is True      # the predictions are fine
    assert state.exists()
    assert track._read_claim(track._lock_path(state))["state"] == track.AWAITING

    track._sweep_state_files(fast)
    assert state.exists()                                 # not swept while it waits

    monkeypatch.setattr(shutil, "move", real_move)
    track._retry_state_move(chunk, out_csv, fast)
    assert out_csv.with_suffix(".dipui").read_bytes() == b"fresh state"
    assert not state.exists()
    assert not track._lock_path(state).exists()


# ── space ────────────────────────────────────────────────────────────────────

def test_unheld_state_files_of_every_session_are_reclaimed(track, tmp_path):
    """Sweeping only the current session let one crashed session starve the rest."""
    mine = tmp_path / "pre_blocked_analysed__motion_shortened_000.dipui"
    theirs = tmp_path / "post_open_analysed__motion_shortened_000.dipui"
    held = tmp_path / "full_block_analysed__motion_shortened_000.dipui"
    for f in (mine, theirs, held):
        f.write_bytes(b"state")
    track._lock_path(held).write_text(str(os.getpid()))    # an older-style live claim

    track._sweep_state_files(tmp_path)

    assert not mine.exists()
    assert not theirs.exists()
    assert held.exists()


def test_running_sessions_reserve_their_space(track, tmp_path):
    """Two sessions starting together each saw room for one."""
    state = tmp_path / "full_block_analysed__motion_shortened_000.dipui"
    state.write_bytes(b"x" * 200)
    _live_claim(track, track._lock_path(state), state="tracking", bytes=1000)
    waiting = tmp_path / "post_open_analysed__motion_shortened_000.dipui"
    waiting.write_bytes(b"x" * 50)
    track._lock_path(waiting).write_text('{"state": "awaiting-collection", "bytes": 5000}')

    assert track._reserved_bytes(tmp_path) == 800        # still to write, running runs only


def test_space_estimate_counts_the_frames_and_the_video(track, tmp_path):
    _, chunk, _ = _session(tmp_path)
    chunk.write_bytes(b"v" * 1000)
    (chunk.parent / "frame_remap_000.csv").write_text(
        "inframe,outframe\n" + "".join(f"{i},{i}\n" for i in range(500)))

    assert track._state_file_bytes(chunk) == 1000 + 500 * track.DIPUI_BYTES_PER_FRAME
