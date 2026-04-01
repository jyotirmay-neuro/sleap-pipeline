"""Step 4: SLEAP inference on motion-shortened video chunks.

Runs ``sleap track`` on each chunk sequentially, with resume logic
(skips chunks that already have non-empty ``.predictions.slp`` output).

Live progress is streamed to the terminal via :class:`SleapProgressTracker`
or an optional ``progress_callback``.
"""

import logging
import os
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Callable, List, Optional


def run(chunk_videos: List[Path], output_dir: Path, cfg: dict,
        progress_callback: Optional[Callable[[str], None]] = None,
        ) -> List[Path]:
    """Run SLEAP inference on each video chunk.

    Parameters
    ----------
    chunk_videos : list of Path
        Motion-shortened video chunks from Step 3.
    output_dir : Path
        Session output directory.
    cfg : dict
        Pipeline config (uses ``sleap_inference`` section).
    progress_callback : callable, optional
        Called with each line of SLEAP output for external progress
        tracking (e.g. TUI widget).  When *None*, a
        :class:`SleapProgressTracker` is used for console display.

    Returns
    -------
    list of Path
        Paths to the produced ``.predictions.slp`` files.
    """
    sc = cfg.get("sleap_inference", {})
    pred_dir = output_dir / "sleap_predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    log_dir = output_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    centroid_model = sc.get("centroid_model")
    instance_model = sc.get("instance_model")
    if not centroid_model or not instance_model:
        raise ValueError(
            "sleap_inference.centroid_model and sleap_inference.instance_model "
            "must be set in the pipeline config.")

    centroid_model = Path(centroid_model)
    instance_model = Path(instance_model)
    if not centroid_model.exists():
        raise FileNotFoundError(f"Centroid model not found: {centroid_model}")
    if not instance_model.exists():
        raise FileNotFoundError(f"Instance model not found: {instance_model}")

    slp_outputs: List[Path] = []
    done, skipped, errors = 0, 0, 0

    for i, vid in enumerate(chunk_videos):
        stem = f"chunk_{i:03d}"
        output_slp = pred_dir / f"{stem}.predictions.slp"
        vid_log = log_dir / f"{stem}_sleap.log"

        # Resume logic
        if output_slp.exists() and output_slp.stat().st_size > 0:
            logging.info(f"  [{i+1}/{len(chunk_videos)}] {stem}: exists — skipping")
            slp_outputs.append(output_slp)
            skipped += 1
            continue

        cmd = _build_command(vid, output_slp, centroid_model, instance_model, sc)

        logging.info(
            f"  [{i+1}/{len(chunk_videos)}] {stem}: running SLEAP inference")
        logging.debug(f"  CMD: {' '.join(cmd)}")

        try:
            ok = _run_sleap_with_progress(
                cmd, vid_log, stem, i, len(chunk_videos),
                progress_callback)

            if not ok:
                errors += 1
                continue

            if output_slp.exists() and output_slp.stat().st_size > 0:
                slp_outputs.append(output_slp)
                done += 1
                logging.info(f"  {stem}: done")
            else:
                logging.error(f"  {stem}: output missing or empty after SLEAP")
                errors += 1

        except Exception as exc:
            logging.error(f"  {stem}: exception — {exc}")
            errors += 1

    logging.info(
        f"Step 4 complete: done={done}, skipped={skipped}, errors={errors}")

    if not slp_outputs:
        raise RuntimeError("SLEAP inference produced no output files.")

    return slp_outputs


def _run_sleap_with_progress(cmd: list, vid_log: Path, stem: str,
                             chunk_idx: int, total_chunks: int,
                             progress_callback: Optional[Callable] = None,
                             ) -> bool:
    """Run a single SLEAP command with live progress streaming.

    Returns True on success, False on failure.
    """
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"

    with open(vid_log, "w", encoding="utf-8") as lf:
        lf.write(f"START : {datetime.now()}\n")
        lf.write(f"CMD   : {' '.join(cmd)}\n\n")
        lf.flush()

        proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1, env=env)

        # Use external callback or built-in progress tracker
        if progress_callback is not None:
            _stream_with_callback(proc, lf, progress_callback)
        else:
            _stream_with_tracker(proc, lf, stem, chunk_idx, total_chunks)

    if proc.returncode != 0:
        logging.error(
            f"  {stem}: SLEAP failed (rc={proc.returncode}). See {vid_log}")
        return False
    return True


def _stream_with_callback(proc, lf, callback):
    """Stream subprocess output, forwarding each line to *callback*."""
    while True:
        line = proc.stdout.readline()
        if not line and proc.poll() is not None:
            break
        if line:
            lf.write(line)
            lf.flush()
            callback(line.rstrip("\r\n"))
    proc.wait()


def _stream_with_tracker(proc, lf, stem, chunk_idx, total_chunks):
    """Stream subprocess output using the built-in SleapProgressTracker."""
    from sleap_pipeline.terminal_ui import SleapProgressTracker

    label = f"[{chunk_idx + 1}/{total_chunks}] {stem}"
    tracker = SleapProgressTracker(chunk_label=label)

    with tracker:
        while True:
            line = proc.stdout.readline()
            if not line and proc.poll() is not None:
                break
            if line:
                lf.write(line)
                lf.flush()
                tracker.feed_line(line.rstrip("\r\n"))
    proc.wait()


def _build_command(vid_path: Path, output_slp: Path,
                   centroid_model: Path, instance_model: Path,
                   sc: dict) -> list:
    """Build the ``sleap track`` CLI command."""
    cmd = [
        "sleap", "track",
        "-i", str(vid_path),
        "-m", str(centroid_model),
        "-m", str(instance_model),
    ]

    # Image format
    if sc.get("ensure_grayscale", True):
        cmd.append("--ensure_grayscale")

    # Inference performance
    cmd += ["--batch_size", str(sc.get("batch_size", 4))]
    cmd += ["--device", sc.get("device", "cuda:0")]
    cmd += ["--peak_threshold", str(sc.get("peak_threshold", 0.35))]
    cmd += ["-n", str(sc.get("max_instances", 8))]

    # Tracking
    cmd.append("-t")
    if sc.get("use_flow", True):
        cmd.append("--use_flow")

    cmd += ["--candidates_method", sc.get("candidates_method", "fixed_window")]
    cmd += ["--tracking_window_size", str(sc.get("tracking_window_size", 20))]
    cmd += ["--track_matching_method", sc.get("track_matching_method", "hungarian")]
    cmd += ["--features", sc.get("features", "centroids")]
    cmd += ["--scoring_method", sc.get("scoring_method", "euclidean_dist")]
    cmd += ["--scoring_reduction", sc.get("scoring_reduction", "mean")]

    # Optical flow
    cmd += ["--of_window_size", str(sc.get("of_window_size", 13))]
    cmd += ["--of_max_levels", str(sc.get("of_max_levels", 3))]
    cmd += ["--of_img_scale", str(sc.get("of_img_scale", 0.75))]

    # Quality gates
    cmd += ["--min_new_track_points", str(sc.get("min_new_track_points", 1))]
    cmd += ["--min_match_points", str(sc.get("min_match_points", 1))]
    cmd += ["--min_instance_peaks", str(sc.get("min_instance_peaks", 1))]

    # Duplicate suppression
    if sc.get("filter_overlapping", True):
        cmd.append("--filter_overlapping")
        cmd += ["--filter_overlapping_method",
                sc.get("filter_overlapping_method", "iou")]
        cmd += ["--filter_overlapping_threshold",
                str(sc.get("filter_overlapping_threshold", 0.75))]

    cmd += ["--filter_min_mean_node_score",
            str(sc.get("filter_min_mean_node_score", 0.1))]
    cmd += ["--filter_min_instance_score",
            str(sc.get("filter_min_instance_score", 0.1))]

    # Output
    cmd += ["-o", str(output_slp)]

    return cmd
