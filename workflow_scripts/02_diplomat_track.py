#!/usr/bin/env python3
"""
02_diplomat_track.py
====================
Run DIPLOMAT tracking over the motion-shortened video produced by Step 1.

This is a thin wrapper around DIPLOMAT's own tracking entry point. DIPLOMAT
loads the SLEAP-NN (PyTorch) checkpoints natively through its `sleap` frontend,
so there is no model-conversion step and no ONNX anywhere in the pipeline.

Why call the API instead of the `diplomat track` CLI:
  * the CLI expects literal-list syntax for two model directories
    (`-c "[/path/centroid, /path/instance]"`); space-separated paths are
    silently joined into a single path and every frontend then fails to verify.
  * predictor settings are a nested dict, which would have to be spelled out as
    a literal on the command line.
  Passing real Python objects to `diplomat.track_with` avoids both.

Inputs
------
  <session_dir>/motion_chunks/motion_shortened_*.avi   (normally a single file)
  <centroid_model>/   best.ckpt + training_config.yaml
  <instance_model>/   best.ckpt + training_config.yaml

Output
------
  <session_dir>/diplomat_predictions/motion_shortened_NNN.csv
  <session_dir>/diplomat_predictions/motion_shortened_NNN.dipui

DIPLOMAT names its own output `<video>.diplomat_<Predictor><suffix>.csv` and
writes it next to the video; we move it to the shorter, chunk-ordered name that
Step 3 expects.

Usage
-----
  python 02_diplomat_track.py /path/to/session_dir \
      --centroid-model /path/to/centroid/trial4 \
      --instance-model /path/to/centered_instance/trial4 \
      --num-animals 6 --batch-size 4
"""

# ══════════════════════════════════════════════════════════════════════════════
# Import order matters
# ══════════════════════════════════════════════════════════════════════════════
# Importing tensorflow before torchvision segfaults the interpreter (exit 139)
# in this environment. DIPLOMAT loads every installed frontend at import time
# and the order varies between runs, so if a TF-backed frontend (deeplabcut,
# sleap_legacy) is present it can win the race and take the process down.
# Importing torchvision first makes the safe order unconditional.
import torchvision  # noqa: F401  (must precede any tensorflow import)

import argparse
import logging
import os
import shutil
import sys
import time
from pathlib import Path
from typing import List, Optional

import yaml

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

DEFAULT_PREDICTOR = "SegmentedFramePassEngine"


# ══════════════════════════════════════════════════════════════════════════════
# Config / discovery
# ══════════════════════════════════════════════════════════════════════════════

def _load_config(config_path: Optional[Path] = None) -> dict:
    for p in [config_path, Path("workflow_config.yaml"),
              Path(__file__).parent / "workflow_config.yaml"]:
        if p and p.exists():
            with open(p) as f:
                return yaml.safe_load(f) or {}
    return {}


def _discover_chunks(session_dir: Path) -> List[Path]:
    for subdir in ("motion_chunks", "videos", "."):
        d = session_dir / subdir if subdir != "." else session_dir
        chunks = sorted(d.glob("motion_shortened_*.avi"))
        if chunks:
            log.info(f"Chunks dir: {d}")
            return chunks
    log.error(f"No motion_shortened_*.avi under {session_dir}")
    return []


def _validate_model_dir(name: str, model_dir: Path) -> None:
    """Check a SLEAP-NN model directory has what DIPLOMAT needs."""
    if not model_dir.is_dir():
        log.error(f"{name} model directory does not exist: {model_dir}")
        sys.exit(1)

    missing = [
        f for f in ("training_config.yaml", "best.ckpt")
        if not (model_dir / f).is_file()
    ]
    if missing:
        log.error(f"{name} model directory {model_dir} is missing: {missing}")
        sys.exit(1)

    log.info(f"  {name}: {model_dir}")


# ══════════════════════════════════════════════════════════════════════════════
# Tracking
# ══════════════════════════════════════════════════════════════════════════════

# Measured on a five-animal, five-part session: a 4.5 GB state file for 14,367
# frames, on top of a copy of the video that DIPLOMAT puts at the front of it.
DIPUI_BYTES_PER_FRAME = 330_000


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except (ProcessLookupError, ValueError):
        return False
    except PermissionError:
        return True
    return True


def _claim_state_file(dipui_path: Path) -> Optional[Path]:
    """Take this chunk's state file, or None when another live run holds it.

    Two runs of the same session would otherwise write one file: the second
    deletes the first's, the first keeps writing to an unlinked inode, and both
    end with nothing to correct.
    """
    lock = dipui_path.with_name(dipui_path.name + ".lock")
    for attempt in (1, 2):
        try:
            fd = os.open(str(lock), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, str(os.getpid()).encode())
            os.close(fd)
            return lock
        except FileExistsError:
            if attempt == 2:
                return None
            holder = ""
            try:
                holder = lock.read_text().strip()
            except OSError:
                pass
            if holder.isdigit() and _pid_alive(int(holder)):
                return None
            log.warning(f"  clearing a lock left by run {holder or '?'} on {dipui_path.name}")
            lock.unlink(missing_ok=True)
            dipui_path.unlink(missing_ok=True)
    return None


def _state_file_bytes(chunk: Path) -> int:
    """Roughly how much room this chunk's state file will need."""
    frames = 0
    remap = chunk.with_name(f"frame_remap_{chunk.stem.split('_')[-1]}.csv")
    if remap.exists():
        try:
            frames = max(sum(1 for _ in remap.open()) - 1, 0)
        except OSError:
            frames = 0
    video = chunk.stat().st_size if chunk.exists() else 0
    return video + frames * DIPUI_BYTES_PER_FRAME


def _sweep_state_files(dipui_dir: Path, session_name: str) -> None:
    """Drop this session's state files that no live run is holding.

    A chunk that crashed or was killed leaves its state behind — tens of GB for
    a long session — and nothing else ever reclaims it.
    """
    for stranded in sorted(dipui_dir.glob(f"{session_name}__*.dipui")):
        lock = stranded.with_name(stranded.name + ".lock")
        if lock.exists():
            holder = ""
            try:
                holder = lock.read_text().strip()
            except OSError:
                pass
            if holder.isdigit() and _pid_alive(int(holder)):
                continue
            lock.unlink(missing_ok=True)
        size = stranded.stat().st_size
        stranded.unlink(missing_ok=True)
        log.info(f"  reclaimed {size / 1e9:.1f} GB from an unfinished run: {stranded.name}")


def _collect_outputs(chunk: Path, out_csv: Path,
                     dipui_path: Optional[Path] = None,
                     started_at: Optional[float] = None) -> bool:
    """Move DIPLOMAT's output next to the other predictions, under our name.

    DIPLOMAT writes `<video>.diplomat_<Predictor><suffix>.csv` beside the video.
    Returns True if a CSV was found and moved.
    """
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    # DIPLOMAT resolves the video path before deciding where to write, so when
    # the chunk is a symlink its output lands next to the *real* file, not next
    # to the link. Look in both places.
    search_dirs = [chunk.parent]
    real_parent = chunk.resolve().parent
    if real_parent != chunk.parent:
        search_dirs.append(real_parent)

    produced = []
    for d in search_dirs:
        produced += sorted(d.glob(f"{chunk.name}.diplomat_*.csv"))
        produced += sorted(d.glob(f"{chunk.resolve().name}.diplomat_*.csv"))
    # A directory can appear twice via different globs; keep unique paths.
    produced = sorted({p.resolve(): p for p in produced}.values())

    if not produced:
        log.error(f"  DIPLOMAT produced no CSV for {chunk.name}; looked in "
                  f"{[str(d) for d in search_dirs]}")
        return False
    if len(produced) > 1:
        log.warning(f"  several CSVs for {chunk.name}, taking newest: "
                    f"{[p.name for p in produced]}")
        produced.sort(key=lambda p: p.stat().st_mtime)

    shutil.move(str(produced[-1]), str(out_csv))
    log.info(f"  wrote: {out_csv}")

    # Keep the .dipui alongside it so `diplomat interact` can reopen the run.
    # SegmentedFramePassEngine only writes one when it is backed by disk, so
    # with `storage_mode: memory` there is nothing to move and this is a no-op.
    target = out_csv.with_suffix(".dipui")
    candidates = [dipui_path] if dipui_path else []
    for d in search_dirs:
        candidates += sorted(d.glob(f"{chunk.stem}*.dipui"))

    for found in candidates:
        if found is None or not found.exists():
            continue
        # An abandoned state file from an earlier attempt is not this run's:
        # moving it next to the fresh predictions would put the correction UI
        # on tracks that no longer exist.
        if started_at is not None and found.stat().st_mtime < started_at - 60:
            log.warning(f"  ignoring {found}: older than this run, so not its state file")
            continue
        size = found.stat().st_size
        # It now lives on another disk, so this copies rather than renames, and
        # a copy that dies part-way would otherwise leave a truncated file that
        # looks complete. Land it under a working name and swap it in.
        staging = target.with_name(target.name + ".partial")
        try:
            staging.unlink(missing_ok=True)
            shutil.move(str(found), str(staging))
            if staging.stat().st_size != size:
                raise OSError(f"only {staging.stat().st_size} of {size} bytes arrived")
            staging.replace(target)
            log.info(f"  kept dipui: {target.name} ({size / 1e9:.1f} GB)")
        except OSError as e:
            staging.unlink(missing_ok=True)
            log.error(f"  could not keep the correction state from {found}: {e}")
            log.error("  the tracking output above is unaffected, but `diplomat interact` "
                      "will not open this chunk")
        break

    return True


def _track_chunk(
    chunk: Path,
    out_csv: Path,
    centroid_dir: Path,
    instance_dir: Path,
    num_animals: int,
    batch_size: int,
    predictor_name: str,
    predictor_settings: Optional[dict],
    extra_model_args: dict,
    dipui_dir: Optional[Path] = None,
) -> bool:
    import diplomat

    settings = dict(predictor_settings or {})
    # Pin the .dipui next to the video so we can find and rename it
    # deterministically; left unset, SFPE appends a timestamp to the stem.
    # This path is ours to manage, so it overrides any value from the config.
    if settings.get("dipui_file"):
        log.warning("  ignoring dipui_file from the config — this script sets it")
    # Disk-backed storage writes every frame's state into this file, and its
    # own bookkeeping amplifies that enormously: a 4.5 GB state cost 1.5 TB of
    # writes, which on a spinning disk took longer than the tracking itself.
    # `dipui_dir` puts it on a fast disk; it is moved next to the predictions
    # afterwards, where `diplomat interact` looks for it.
    # Every session names its chunks the same way, so a shared directory needs
    # the session in the file name: two sessions tracking at once would
    # otherwise write their state into one file and corrupt each other.
    session_name = out_csv.resolve().parent.parent.name
    dipui_path = (Path(dipui_dir) / f"{session_name}__{chunk.stem}.dipui" if dipui_dir
                  else chunk.with_suffix(".dipui"))
    if dipui_path.exists():
        # SFPE timestamps a new file rather than overwriting, so the abandoned
        # state of a failed run would sit there filling the disk.
        log.info(f"  removing the .dipui of an earlier run: {dipui_path}")
        dipui_path.unlink()
    settings["dipui_file"] = str(dipui_path)

    if str(settings.get("storage_mode", "hybrid")).lower() == "memory":
        log.warning(
            "  storage_mode is 'memory': no .dipui will be written, so this run "
            "cannot be opened later with `diplomat interact`. Use 'hybrid' or "
            "'disk' if you want to correct these tracks.")

    lock = _claim_state_file(dipui_path) if dipui_dir else None
    if dipui_dir and lock is None:
        log.error(f"  another run is already writing {dipui_path.name}; skipping {chunk.name}")
        return False

    t_start, started_at = time.monotonic(), time.time()
    try:
        try:
            diplomat.track_with(
                config=[str(centroid_dir), str(instance_dir)],
                videos=[str(chunk)],
                num_outputs=num_animals,
                batch_size=batch_size,
                predictor=predictor_name,
                predictor_settings=settings,
                **extra_model_args,
            )
        except SystemExit as e:
            # DIPLOMAT calls sys.exit(1) when no frontend matches the config.
            log.error(f"  DIPLOMAT exited during {chunk.name} (code {e.code})")
            return False
        except Exception as e:
            log.error(f"  DIPLOMAT failed on {chunk.name}: {type(e).__name__}: {e}")
            return False

        log.info(f"  {chunk.name} tracked in {time.monotonic() - t_start:.0f}s")
        return _collect_outputs(chunk, out_csv, dipui_path, started_at)
    finally:
        # Held until the state file has been collected, so nothing else can
        # delete it in between.
        if lock is not None:
            lock.unlink(missing_ok=True)


# ══════════════════════════════════════════════════════════════════════════════
# Driver
# ══════════════════════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("session_dir", type=Path)
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--centroid-model", type=Path, default=None)
    ap.add_argument("--instance-model", type=Path, default=None)
    ap.add_argument("--num-animals", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--predictor", default=None,
                    help=f"DIPLOMAT predictor plugin (default {DEFAULT_PREDICTOR})")
    ap.add_argument("--peak-threshold", type=float, default=None,
                    help="Centroid confidence threshold for peak detection")
    ap.add_argument("--refinement-kernel-size", type=int, default=None,
                    help="Integral-refinement window, in heatmap cells. "
                         "0 or 1 disables sub-cell refinement.")
    ap.add_argument("--gpu-index", type=int, default=None)
    ap.add_argument("--use-cpu", action="store_true")
    ap.add_argument("--chunk", type=str, default=None,
                    help="Only process this chunk stem, e.g. motion_shortened_000")
    ap.add_argument("--force", action="store_true",
                    help="Re-track chunks whose output CSV already exists")
    args = ap.parse_args()

    cfg = _load_config(args.config)
    dip_cfg = cfg.get("diplomat", {}) or {}

    centroid_dir = args.centroid_model or Path(cfg.get("centroid_model", ""))
    instance_dir = args.instance_model or Path(cfg.get("instance_model", ""))
    num_animals = (args.num_animals or cfg.get("n_animals")
                   or dip_cfg.get("num_outputs", 6))
    batch_size = args.batch_size or cfg.get("batch_size", 4)
    predictor_name = (args.predictor or dip_cfg.get("predictor")
                      or DEFAULT_PREDICTOR)
    predictor_settings = dip_cfg.get("predictor_settings") or None

    # Normalise the legacy lower-case predictor name.
    if predictor_name.lower() == "segmented_frame_passes":
        predictor_name = DEFAULT_PREDICTOR

    # Routed through to the frontend's load_models by DIPLOMAT. CLI beats
    # config; anything left unset keeps DIPLOMAT's own default. `is not None`
    # rather than `or`, since 0 is meaningful for both numeric settings.
    def _pick(cli_value, key):
        return cli_value if cli_value is not None else dip_cfg.get(key)

    extra_model_args = {}
    for key, value in (
        ("peak_threshold", _pick(args.peak_threshold, "peak_threshold")),
        ("refinement_kernel_size",
         _pick(args.refinement_kernel_size, "refinement_kernel_size")),
    ):
        if value is not None:
            extra_model_args[key] = value

    # Device: `--use-cpu` / `--gpu-index` win, else the config's `device`
    # string ("cuda:0", "cuda", "cpu").
    device = str(dip_cfg.get("device", "") or "").strip().lower()
    if args.use_cpu or device == "cpu":
        extra_model_args["use_cpu"] = True
    elif args.gpu_index is not None:
        extra_model_args["gpu_index"] = args.gpu_index
    elif device.startswith("cuda:"):
        try:
            extra_model_args["gpu_index"] = int(device.split(":", 1)[1])
        except ValueError:
            log.warning(f"Could not parse device {device!r} — letting DIPLOMAT choose.")

    log.info("Validating model directories...")
    _validate_model_dir("centroid", centroid_dir)
    _validate_model_dir("instance", instance_dir)

    chunks = _discover_chunks(args.session_dir)
    if not chunks:
        sys.exit(1)
    if args.chunk:
        chunks = [c for c in chunks if c.stem == args.chunk]
        if not chunks:
            log.error(f"No chunk {args.chunk!r}")
            sys.exit(1)

    out_dir = args.session_dir / "diplomat_predictions"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Where the .dipui is written while tracking runs. Left on the session's
    # own disk it can dominate the run: the state file's bookkeeping amplifies
    # writes by orders of magnitude (a 4.5 GB state cost 1.5 TB of writes), so
    # a spinning disk spends longer on it than on the tracking. Point
    # `dipui_dir` at an SSD; the file is moved back beside the predictions when
    # the chunk finishes, which is where `diplomat interact` looks for it.
    dipui_dir = cfg.get("dipui_dir")
    if dipui_dir:
        dipui_dir = Path(dipui_dir).expanduser()
        try:
            dipui_dir.mkdir(parents=True, exist_ok=True)
            probe = dipui_dir / f".writable_{os.getpid()}"
            probe.touch()
            probe.unlink()
        except OSError as e:
            # A path that cannot be made or written — an SSD that did not mount,
            # a typo, a read-only mount — must not take the whole run down.
            log.warning(f"Cannot use dipui_dir {dipui_dir} ({e}); keeping the state "
                        f"file beside the video instead")
            dipui_dir = None
    else:
        dipui_dir = None

    if dipui_dir:
        free = shutil.disk_usage(dipui_dir).free
        same_disk = dipui_dir.stat().st_dev == args.session_dir.stat().st_dev
        log.info(f"Dipui dir: {dipui_dir}  ({free / 1e9:.0f} GB free)"
                 + ("  — same disk as the session, so nothing is gained" if same_disk else ""))
        _sweep_state_files(dipui_dir, args.session_dir.resolve().name)

    log.info(f"\nSession:   {args.session_dir}")
    log.info(f"Chunks:    {len(chunks)}")
    log.info(f"Animals:   {num_animals}")
    log.info(f"Batch:     {batch_size}")
    log.info(f"Predictor: {predictor_name}")

    failed = []
    for chunk in chunks:
        out_csv = out_dir / f"{chunk.stem}.csv"
        if out_csv.exists() and not args.force:
            log.info(f"  SKIP {chunk.name} (output exists, use --force to redo)")
            continue
        log.info(f"\n{'=' * 60}\nProcessing: {chunk.name}")

        # Hybrid storage writes the state file only once every frame has been
        # tracked, so running out of room there throws away the whole chunk
        # after all of its GPU time.
        needed = _state_file_bytes(chunk)
        short = [(what, place, shutil.disk_usage(place).free)
                 for what, place in (("state file", dipui_dir or chunk.parent),
                                     ("predictions", out_dir))
                 if shutil.disk_usage(place).free < needed * 1.15]
        if short:
            for what, place, free in short:
                log.error(f"  SKIP {chunk.name}: needs about {needed / 1e9:.0f} GB for the "
                          f"{what} on {place}, which has {free / 1e9:.0f} GB free")
            failed.append(chunk.name)
            continue

        ok = _track_chunk(
            chunk=chunk,
            out_csv=out_csv,
            centroid_dir=centroid_dir,
            instance_dir=instance_dir,
            num_animals=num_animals,
            batch_size=batch_size,
            predictor_name=predictor_name,
            predictor_settings=predictor_settings,
            extra_model_args=extra_model_args,
            dipui_dir=dipui_dir,
        )
        if not ok:
            failed.append(chunk.name)

    print()
    if failed:
        log.error(f"{len(failed)}/{len(chunks)} FAILED: {failed}")
        sys.exit(1)
    log.info(f"All {len(chunks)} chunk(s) done → {out_dir}")
    log.info("Next step — post-processing:")
    log.info(f"    python 03_post_processing.py {args.session_dir}")


if __name__ == "__main__":
    main()
