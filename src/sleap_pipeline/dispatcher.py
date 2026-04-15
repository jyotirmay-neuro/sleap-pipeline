"""Parallel pipeline dispatcher — orchestrates multi-video step execution.

Each video progresses through its pipeline steps independently.  The
dispatcher manages a ``ProcessPoolExecutor`` worker pool and a global
``multiprocessing.Semaphore`` that serialises SLEAP inference (step 4)
across all videos to avoid GPU contention.

Key entry points
----------------
:func:`dispatch`
    Run pipeline steps for a selection of videos.

:class:`DispatchReport`
    Result object returned by :func:`dispatch`.

Example::

    from sleap_pipeline.experiment import Experiment
    from sleap_pipeline.dispatcher import dispatch

    exp = Experiment.load(Path("/data/my_exp"))
    report = dispatch(exp, selection="all", max_parallel=2)
    print(report.summary())
"""

import logging
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from sleap_pipeline.experiment import Experiment
from sleap_pipeline.pipeline_state import PipelineState, STEP_NAMES, STATE_FILENAME

logger = logging.getLogger(__name__)

# Step number for SLEAP inference — must hold global GPU semaphore
SLEAP_STEP_NUM = 4
SLEAP_STEP_NAME = "step04_sleap_inference"

# How often the dispatcher writes a heartbeat line (seconds)
HEARTBEAT_INTERVAL = 10

# Steps that require interactive napari GUI — skipped by dispatcher
INTERACTIVE_STEPS = {"step01_roi_selection", "step07_visualization"}


@dataclass
class VideoResult:
    vid_id: str
    step_name: str
    success: bool
    error: str = ""
    duration_sec: float = 0.0


@dataclass
class DispatchReport:
    succeeded: List[str] = field(default_factory=list)
    failed: List[str] = field(default_factory=list)
    skipped: List[str] = field(default_factory=list)
    errors: Dict[str, str] = field(default_factory=dict)

    def summary(self) -> str:
        lines = [
            f"Dispatch complete: "
            f"{len(self.succeeded)} OK, "
            f"{len(self.failed)} failed, "
            f"{len(self.skipped)} skipped",
        ]
        for vid_id, err in self.errors.items():
            lines.append(f"  {vid_id}: {err}")
        return "\n".join(lines)

    @property
    def all_ok(self) -> bool:
        return len(self.failed) == 0


def dispatch(
    exp: Experiment,
    selection: str = "all",
    max_parallel: int = 2,
    serial: bool = False,
    from_step: Optional[int] = None,
    to_step: Optional[int] = None,
    force: bool = False,
) -> DispatchReport:
    """Run pipeline steps for the selected videos.

    Parameters
    ----------
    exp:
        Loaded Experiment.
    selection:
        Video selection string (see :meth:`Experiment.resolve_selection`).
    max_parallel:
        Max worker processes (ignored when *serial=True*).
    serial:
        Run videos one at a time (no parallelism).
    from_step:
        Start from this step number (default: resume).
    to_step:
        Stop after this step number (default: run all).
    force:
        Re-run steps even if already complete.
    """
    videos = exp.resolve_selection(selection)
    if not videos:
        logger.warning("No videos match selection '%s'.", selection)
        return DispatchReport()

    report = DispatchReport()
    workers = 1 if serial else max(1, min(max_parallel, len(videos)))

    # Global GPU semaphore (shared across processes via Manager)
    mp_manager = multiprocessing.Manager()
    sleap_sem = mp_manager.Semaphore(1)

    log_path = exp.logs_dir / "dispatcher.log"
    exp.logs_dir.mkdir(exist_ok=True)

    _write_log(log_path, f"Dispatch start: {len(videos)} videos, "
               f"workers={workers}, serial={serial}")

    # Build work items: (vid_id, vid_dir, step_names_to_run)
    work_items = _build_work_items(
        exp, videos, from_step=from_step, to_step=to_step, force=force)

    if not work_items:
        logger.info("All selected videos already complete.")
        _write_log(log_path, "Nothing to do — all steps complete.")
        return report

    # Dispatch
    pending: Dict[str, str] = {}  # future_key -> vid_id (used for tracking)

    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {}
        for vid_id, vid_dir, step_names in work_items:
            fut = pool.submit(
                _run_video_steps,
                vid_id=vid_id,
                vid_dir=str(vid_dir),
                exp_root=str(exp.root),
                step_names=step_names,
                sleap_sem=sleap_sem,
                log_path=str(log_path),
            )
            futures[fut] = vid_id

        _start_heartbeat(log_path)

        for fut in as_completed(futures):
            vid_id = futures[fut]
            try:
                results: List[VideoResult] = fut.result()
                failed_steps = [r for r in results if not r.success]
                if failed_steps:
                    report.failed.append(vid_id)
                    report.errors[vid_id] = "; ".join(
                        f"{r.step_name}: {r.error}" for r in failed_steps)
                    _write_log(log_path,
                               f"FAILED {vid_id}: {report.errors[vid_id]}")
                else:
                    report.succeeded.append(vid_id)
                    _write_log(log_path, f"OK {vid_id}")
            except Exception as exc:
                report.failed.append(vid_id)
                report.errors[vid_id] = str(exc)
                logger.error(f"Worker exception for {vid_id}: {exc}")
                _write_log(log_path, f"EXCEPTION {vid_id}: {exc}")

    _write_log(log_path, report.summary())
    logger.info(report.summary())
    return report


# ── Worker (runs in subprocess) ──────────────────────────────────────────────

def _run_video_steps(
    vid_id: str,
    vid_dir: str,
    exp_root: str,
    step_names: List[str],
    sleap_sem,
    log_path: str,
) -> List[VideoResult]:
    """Execute pipeline steps for one video.  Called in a worker process."""
    from sleap_pipeline.utils import setup_worker_logging
    from sleap_pipeline.config import load_with_override
    from sleap_pipeline.experiment import Experiment

    vid_dir_path = Path(vid_dir)
    pipeline_log = vid_dir_path / "logs" / "pipeline.log"
    pipeline_log.parent.mkdir(parents=True, exist_ok=True)
    setup_worker_logging(Path(log_path), pipeline_log)

    exp = Experiment.load(Path(exp_root))
    cfg = load_with_override(
        exp.shared_config_path(),
        exp.video_override_path(vid_id),
    )

    state = PipelineState(vid_dir_path, video_id=vid_id)
    results: List[VideoResult] = []

    for step_name in step_names:
        if step_name in INTERACTIVE_STEPS:
            logging.info(f"[{vid_id}] Skipping interactive step: {step_name}")
            continue

        hold_sleap = step_name == SLEAP_STEP_NAME

        t0 = time.monotonic()
        try:
            if hold_sleap:
                logging.info(f"[{vid_id}] Waiting for SLEAP GPU slot...")
                sleap_sem.acquire()
                logging.info(f"[{vid_id}] SLEAP GPU slot acquired.")

            _invoke_step(step_name, vid_id, vid_dir_path, cfg, state, exp)
            duration = time.monotonic() - t0
            results.append(VideoResult(
                vid_id=vid_id, step_name=step_name,
                success=True, duration_sec=duration))
            logging.info(
                f"[{vid_id}] {step_name} OK ({duration:.1f}s)")

        except Exception as exc:
            duration = time.monotonic() - t0
            err = str(exc)
            state.mark_failed(step_name, err)
            results.append(VideoResult(
                vid_id=vid_id, step_name=step_name,
                success=False, error=err, duration_sec=duration))
            logging.error(f"[{vid_id}] {step_name} FAILED: {exc}")
            break  # Stop this video on first failure

        finally:
            if hold_sleap:
                sleap_sem.release()
                logging.info(f"[{vid_id}] SLEAP GPU slot released.")

    return results


def _invoke_step(step_name: str, vid_id: str, vid_dir: Path,
                 cfg: dict, state: PipelineState,
                 exp: Experiment) -> None:
    """Import and call the step module's run() function."""
    import importlib
    from sleap_pipeline.utils import collect_ordered_files

    step_mod = importlib.import_module(f"sleap_pipeline.steps.{step_name}")

    source_dir = _get_source_dir(exp, vid_id)

    # Common kwargs passed to every step
    common = dict(
        output_dir=vid_dir,
        cfg=cfg,
        state=state,
    )

    # Step-specific argument sets
    if step_name == "step02_merge_crop":
        video_files = collect_ordered_files(source_dir, cfg)
        step_mod.run(video_files=video_files, **common)
    elif step_name == "step03_motion_detect":
        merged = vid_dir / "videos" / "merged_cropped.mp4"
        step_mod.run(merged_video=merged, **common)
    elif step_name == "step06_notebook":
        step_mod.run(exp=exp, vid_id=vid_id, **common)
    else:
        # Generic self-contained steps (04, 05, 07)
        step_mod.run(**common)


def _get_source_dir(exp: Experiment, vid_id: str) -> Path:
    entry = exp.get_video(vid_id)
    if entry is None:
        raise RuntimeError(f"Video '{vid_id}' not in experiment registry.")
    return Path(entry["source_dir"])


# ── Work planning ────────────────────────────────────────────────────────────

def _build_work_items(
    exp: Experiment,
    videos: List[dict],
    from_step: Optional[int],
    to_step: Optional[int],
    force: bool,
) -> List[Tuple[str, Path, List[str]]]:
    """Return (vid_id, vid_dir, [step_names]) for each video that has work."""
    items = []
    all_step_names = list(STEP_NAMES)

    # Step range filter
    start_idx = (from_step - 1) if from_step else 0
    end_idx = to_step if to_step else len(all_step_names)
    step_range = all_step_names[start_idx:end_idx]

    for v in videos:
        vid_id = v["id"]
        vid_dir = exp.get_video_dir(vid_id)
        if vid_dir is None:
            logger.warning(f"No directory for video {vid_id}; skipping.")
            continue

        if not vid_dir.exists():
            vid_dir.mkdir(parents=True, exist_ok=True)

        state_path = vid_dir / STATE_FILENAME
        state = PipelineState(vid_dir, video_id=vid_id)

        # Check ROI precondition
        if not (vid_dir / "analysis_config.json").exists():
            logger.warning(
                f"Video {vid_id} has no ROI (analysis_config.json missing). "
                "Run step 1 first. Skipping.")
            continue

        pending = []
        for step_name in step_range:
            if step_name in INTERACTIVE_STEPS:
                continue
            status = state.get_status(step_name)
            if force or status not in ("complete", "skipped"):
                pending.append(step_name)

        if pending:
            items.append((vid_id, vid_dir, pending))

    return items


# ── Utilities ────────────────────────────────────────────────────────────────

def _write_log(log_path: Path, message: str) -> None:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    try:
        with open(log_path, "a", encoding="utf-8") as fh:
            fh.write(f"{ts} | {message}\n")
    except OSError:
        pass


def _start_heartbeat(log_path: Path) -> None:
    """Write a heartbeat to the log in a background thread."""
    import threading

    def _beat():
        while True:
            time.sleep(HEARTBEAT_INTERVAL)
            _write_log(log_path, "heartbeat")

    t = threading.Thread(target=_beat, daemon=True)
    t.start()
