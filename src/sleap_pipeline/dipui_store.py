"""Where DIPLOMAT's ``.dipui`` correction state lives while a chunk tracks.

Ported from ``workflow_scripts/02_diplomat_track.py``.

Disk-backed storage rewrites the state file's own bookkeeping on every chunk
write, so a 4.5 GB state cost 1.5 TB of writes: on a spinning session disk
(34 MB/s) that took longer than the tracking itself, against 4 GB/s on NVMe.
``diplomat.dipui_dir`` puts the file on a fast disk while tracking runs; it is
moved beside the predictions afterwards, where ``diplomat interact`` and
``diplomat tweak`` look for it.

A shared fast disk brings its own problems, handled here:

- **Claims.** Two runs of the same session would share one state file and
  truncate each other's. A run claims the file first, recording its PID and
  start time (a PID alone can be reused once a run dies) and the space the
  file will need.
- **Reservations.** Each run checks free space before starting, so runs
  starting together count each other's claimed space as taken; otherwise both
  see room for one and both fail hours later when hybrid storage writes.
- **Sweep.** State files nothing holds, left by crashed or killed runs, run to
  tens of GB and are reclaimed at start.
- **Retry.** A state file whose move failed is marked as awaiting collection,
  left alone by the sweep, and moved on the next run of its session.
"""

import json
import logging
import os
import shutil
from pathlib import Path
from typing import List, Optional

log = logging.getLogger(__name__)

# Measured on a five-animal, five-part session: a 4.5 GB state file for 14,367
# frames, on top of a copy of the video that DIPLOMAT puts at the front of it.
DIPUI_BYTES_PER_FRAME = 330_000
SPACE_MARGIN = 1.15
AWAITING = "awaiting-collection"   # tracked, but the state file is still to be moved


# ── Process identity ─────────────────────────────────────────────────────────

def _pid_alive(pid: int) -> bool:
    if os.name == "nt":
        # Windows interprets kill(pid, 0) as termination, unlike POSIX.
        import psutil
        return pid > 0 and psutil.pid_exists(pid)
    try:
        os.kill(pid, 0)
    except (ProcessLookupError, ValueError, OverflowError):
        return False
    except PermissionError:
        return True
    except OSError:          # Windows raises a plain OSError for a dead PID
        return False
    return True


def _process_start(pid: int) -> Optional[int]:
    """When a process started, in clock ticks since boot; None where unknown (non-Linux)."""
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
        return int(stat[stat.rindex(")") + 2:].split()[19])
    except (OSError, ValueError, IndexError):
        return None


# ── Claims ───────────────────────────────────────────────────────────────────

def lock_path(dipui_path: Path) -> Path:
    return dipui_path.with_name(dipui_path.name + ".lock")


def state_file_path(video: Path, session_name: str, dipui_dir: Optional[Path]) -> Path:
    """Where a chunk's state is written while it tracks.

    Every session names its chunks alike, so a shared directory needs the
    session in the file name.
    """
    if not dipui_dir:
        return video.with_suffix(".dipui")
    return Path(dipui_dir) / f"{session_name}__{video.stem}.dipui"


def read_claim(lock: Path) -> dict:
    try:
        text = lock.read_text().strip()
    except OSError:
        return {}
    if text.isdigit():
        return {"pid": int(text)}
    try:
        claim = json.loads(text)
    except ValueError:
        return {}
    return claim if isinstance(claim, dict) else {}


def claim_is_held(claim: dict) -> bool:
    """A live run writing, or a state file awaiting its move."""
    if claim.get("state") == AWAITING:
        return True
    pid = claim.get("pid")
    if not isinstance(pid, int) or not _pid_alive(pid):
        return False
    started = claim.get("started")
    return started is None or _process_start(pid) in (None, started)


def write_claim(lock: Path, claim: dict, exclusive: bool) -> bool:
    data = json.dumps(claim).encode()
    if not exclusive:
        staging = lock.with_name(f"{lock.name}.{os.getpid()}")
        staging.write_bytes(data)
        staging.replace(lock)
        return True
    try:
        fd = os.open(str(lock), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    try:
        os.write(fd, data)
    finally:
        os.close(fd)
    return True


def claim_state_file(dipui_path: Path, expected_bytes: int = 0) -> Optional[Path]:
    """Take a state file, or None when a live run or a pending move holds it."""
    lock = lock_path(dipui_path)
    claim = {"pid": os.getpid(), "started": _process_start(os.getpid()),
             "bytes": int(expected_bytes), "state": "tracking"}
    for attempt in (1, 2):
        if write_claim(lock, claim, exclusive=True):
            return lock
        held = read_claim(lock)
        if attempt == 2 or claim_is_held(held):
            return None
        log.warning(f"  clearing the claim of a run that is gone "
                    f"(pid {held.get('pid', '?')}) on {dipui_path.name}")
        lock.unlink(missing_ok=True)
        dipui_path.unlink(missing_ok=True)
    return None


def release(lock: Path, dipui_path: Path, collected: bool, target: Path) -> None:
    """Drop the claim, or mark it awaiting collection when the move failed."""
    if not collected and dipui_path.exists():
        write_claim(lock, {**read_claim(lock), "state": AWAITING, "target": str(target)},
                    exclusive=False)
    else:
        lock.unlink(missing_ok=True)


# ── Space ────────────────────────────────────────────────────────────────────

def state_file_bytes(video: Path) -> int:
    """Roughly how much room a chunk's state file will need."""
    frames = 0
    try:
        from sleap_pipeline.argos.video_utils import get_video_frame_count
        frames = int(get_video_frame_count(str(video)) or 0)
    except Exception:
        frames = 0
    size = video.stat().st_size if video.exists() else 0
    return size + frames * DIPUI_BYTES_PER_FRAME


def reserved_bytes(directory: Path) -> int:
    """Space that runs still tracking have claimed here but not yet written."""
    reserved = 0
    for lock in Path(directory).glob("*.dipui.lock"):
        claim = read_claim(lock)
        if claim.get("state") != "tracking" or not claim_is_held(claim):
            continue
        state = lock.with_name(lock.name[: -len(".lock")])
        written = state.stat().st_size if state.exists() else 0
        reserved += max(int(claim.get("bytes", 0)) - written, 0)
    return reserved


def space_shortfalls(needed: int, places: dict) -> List[str]:
    """Messages for each ``{what: directory}`` without room for ``needed`` bytes."""
    short = []
    for what, place in places.items():
        spare = shutil.disk_usage(place).free - reserved_bytes(place)
        if spare < needed * SPACE_MARGIN:
            short.append(f"needs about {needed / 1e9:.1f} GB for the {what} on {place}, "
                         f"which has {spare / 1e9:.1f} GB to spare")
    return short


# ── Directory ────────────────────────────────────────────────────────────────

def prepare_dir(dipui_dir, session_dir: Path) -> Optional[Path]:
    """The usable fast-disk directory, or None to write beside the video.

    A path that cannot be made or written (an SSD that did not mount, a typo, a
    read-only mount) must not take the run down. Unheld state files there are
    reclaimed.
    """
    if not dipui_dir:
        return None
    path = Path(dipui_dir).expanduser()
    try:
        path.mkdir(parents=True, exist_ok=True)
        probe = path / f".writable_{os.getpid()}"
        probe.touch()
        probe.unlink()
    except OSError as exc:
        log.warning(f"Cannot use diplomat.dipui_dir {path} ({exc}); keeping the "
                    f"state file beside the video instead")
        return None
    free = shutil.disk_usage(path).free
    try:
        same_disk = path.stat().st_dev == Path(session_dir).stat().st_dev
    except OSError:
        same_disk = False
    log.info(f"Dipui dir: {path}  ({free / 1e9:.0f} GB free)"
             + ("  — same disk as the session, so nothing is gained" if same_disk else ""))
    sweep(path)
    return path


def sweep(dipui_dir: Path) -> None:
    """Reclaim state files nothing holds, left by runs that crashed or were killed."""
    for state in sorted(Path(dipui_dir).glob("*.dipui")):
        lock = lock_path(state)
        claim = read_claim(lock) if lock.exists() else {}
        if claim and claim_is_held(claim):
            if claim.get("state") == AWAITING:
                log.warning(f"  {state.name} is still waiting to be moved beside its "
                            f"predictions; re-run its session to retry the move")
            continue
        size = state.stat().st_size
        state.unlink(missing_ok=True)
        lock.unlink(missing_ok=True)
        log.info(f"  reclaimed {size / 1e9:.1f} GB left by a run that did not finish: "
                 f"{state.name}")


# ── Collection ───────────────────────────────────────────────────────────────

def video_dirs(video: Path) -> List[Path]:
    """DIPLOMAT resolves symlinks before writing, so look by the link and the real file."""
    dirs = [video.parent]
    real_parent = video.resolve().parent
    if real_parent != video.parent:
        dirs.append(real_parent)
    return dirs


def collect_state_file(video: Path, target: Path, dipui_path: Optional[Path],
                       started_at: Optional[float] = None) -> bool:
    """Move the state beside the predictions; True if it is there now.

    It may live on another disk, so this copies, and a copy that dies part-way
    would leave a truncated file that looks complete: it lands under a working
    name and is swapped in once the size matches. A state file older than this
    run is not its own and is left alone.
    """
    candidates = [dipui_path] if dipui_path else []
    for d in video_dirs(video):
        candidates += sorted(d.glob(f"{video.stem}*.dipui"))
    for found in candidates:
        if found is None or not found.exists() or found.resolve() == target.resolve():
            continue
        if started_at is not None and found.stat().st_mtime < started_at - 60:
            log.warning(f"  ignoring {found}: older than this run, so not its state file")
            continue
        size = found.stat().st_size
        staging = target.with_name(target.name + ".partial")
        try:
            staging.unlink(missing_ok=True)
            shutil.move(str(found), str(staging))
            if staging.stat().st_size != size:
                raise OSError(f"only {staging.stat().st_size} of {size} bytes arrived")
            staging.replace(target)
            log.info(f"  kept dipui: {target.name} ({size / 1e9:.1f} GB)")
            return True
        except OSError as exc:
            staging.unlink(missing_ok=True)
            log.error(f"  could not move the correction state from {found}: {exc}. "
                      f"The tracking output is unaffected; re-running retries the move.")
            return False
    return target.exists()


def retry_collection(video: Path, target: Path, dipui_path: Path) -> None:
    """Finish a move that failed on an earlier run."""
    lock = lock_path(dipui_path)
    if read_claim(lock).get("state") != AWAITING or not dipui_path.exists():
        return
    log.info(f"  retrying the move of its correction state from {dipui_path}")
    if collect_state_file(video, target, dipui_path):
        lock.unlink(missing_ok=True)
