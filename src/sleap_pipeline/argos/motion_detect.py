# This module is derived from Argos (https://github.com/subhacom/argos)
# Original files: argos/capture.py, argos/ccapture.pyx
# Original author: Subhasis Ray <ray.subhasis@gmail.com>
# License: GPL-3.0 (see LICENSE file in this directory)
# Adapted for sleap-pipeline by Jyotirmay Neuro (2026)

"""Motion-based video shortening.

Reads a video file, detects frames with significant motion using
frame-differencing, and writes only those frames to output video(s)
along with CSV frame-mapping files. Large videos are automatically
split into chunks of ``max_frames`` each.

The Cython-accelerated versions of ``check_motion_rgb`` and
``check_motion_gray`` are used when available (see
``_motion_detect_cy.pyx``). Otherwise, the pure-Python fallback in this
module is used with identical behaviour.
"""

import csv
import logging
import os
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from sleap_pipeline.argos.video_utils import find_contours, get_video_fps
from sleap_pipeline.utils import probe_fps as _probe_fps

# ---------------------------------------------------------------------------
# Try to import Cython-accelerated functions; fall back to pure Python
# ---------------------------------------------------------------------------
_USE_CYTHON = False
try:
    from sleap_pipeline.argos._motion_detect_cy import (
        check_motion_rgb as _cy_check_motion_rgb,
        check_motion_gray as _cy_check_motion_gray,
    )
    _USE_CYTHON = True
except ImportError:
    pass


# ---------------------------------------------------------------------------
# Pure-Python motion detection (fallback)
# ---------------------------------------------------------------------------

def check_motion(frame: np.ndarray,
                 blurred_prev: np.ndarray,
                 blurred_cur: np.ndarray,
                 threshold: int = 10,
                 min_area: int = 100,
                 kernel_width: int = 21) -> bool:
    """Detect significant motion between the current frame and the previous one.

    Converts *frame* to grayscale, blurs it, computes the absolute difference
    with *blurred_prev*, thresholds the result, and checks for contours that
    exceed *min_area* pixels.

    As a side effect, *blurred_prev* is updated in-place to the current
    blurred image when motion is detected (matching the Cython implementation).

    Parameters
    ----------
    frame : ndarray, shape (H, W, 3) or (H, W)
        Current video frame (BGR or grayscale).
    blurred_prev : ndarray, shape (H, W), dtype uint8
        Blurred version of the last *saved* frame (modified in-place).
    blurred_cur : ndarray, shape (H, W), dtype uint8
        Working buffer for the current blurred frame (modified in-place).
    threshold : int
        Grayscale difference threshold for pixel change detection.
    min_area : int
        Minimum contiguous pixel area to count as actual movement.
    kernel_width : int
        Width of the Gaussian blur kernel (must be odd).

    Returns
    -------
    bool
        ``True`` if significant motion was detected.
    """
    if _USE_CYTHON:
        if frame.ndim == 3:
            return _cy_check_motion_rgb(
                frame, blurred_prev, blurred_cur,
                threshold, min_area, kernel_width)
        else:
            return _cy_check_motion_gray(
                frame, blurred_prev, blurred_cur,
                threshold, min_area, kernel_width)

    # Pure Python implementation
    if frame.ndim == 3:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    else:
        gray = frame

    blurred_cur[:, :] = cv2.GaussianBlur(
        gray, (kernel_width, kernel_width), 0)
    frame_delta = cv2.absdiff(blurred_cur, blurred_prev)
    _, thresh_img = cv2.threshold(
        frame_delta, threshold, 255, cv2.THRESH_BINARY)
    thresh_img = cv2.dilate(thresh_img, None, iterations=2)

    contours = find_contours(thresh_img)
    moving = [c for c in contours if cv2.contourArea(c) > min_area]

    if len(moving) > 0:
        blurred_prev[:, :] = blurred_cur
    return len(moving) > 0


# ---------------------------------------------------------------------------
# Main capture / motion-shortening function
# ---------------------------------------------------------------------------

def motion_capture(input_path: str,
                   output_path: str,
                   codec: str = "MJPG",
                   max_frames: int = -1,
                   threshold: int = 10,
                   min_area: int = 100,
                   kernel_width: int = 21,
                   interactive: bool = False,
                   progress_callback=None,
                   ) -> Tuple[int, int, List[str], List[str]]:
    """Process *input_path* video, keeping only frames with motion.

    Parameters
    ----------
    input_path : str
        Path to the input video file.
    output_path : str
        Path template for output video files. If *max_frames* > 0, output
        is split into numbered files: ``{stem}_{NNN}.{ext}``.
    codec : str
        FourCC codec string (default ``"MJPG"``).
    max_frames : int
        Maximum frames per output file. ``-1`` means no splitting.
    threshold : int
        Motion detection threshold (grayscale pixel difference).
    min_area : int
        Minimum contour area (pixels) to count as motion.
    kernel_width : int
        Gaussian blur kernel width (must be odd).
    interactive : bool
        If ``True``, display frames in a window during processing.
    progress_callback : callable, optional
        Called with ``(read_frames, total_frames)`` periodically for
        progress reporting (e.g. tqdm update).

    Returns
    -------
    read_frames : int
        Total input frames read.
    written_frames : int
        Total output frames written (across all chunks).
    video_paths : list of str
        Paths to the output video files produced.
    csv_paths : list of str
        Paths to the frame-mapping CSV files produced.
    """
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise IOError(f"Could not open video: {input_path}")

    fps = _probe_fps(input_path, fallback=30.0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    logging.info(
        f"Motion capture: {input_path} "
        f"({total_frames} frames, {width}x{height}, {fps:.1f} fps)")

    # File modification timestamp as baseline for timestamp column
    tstart = datetime.fromtimestamp(
        time.mktime(time.localtime(os.path.getmtime(input_path))))

    fname, _, ext = output_path.rpartition(".")
    if not ext:
        ext = "avi"
        fname = output_path

    fourcc = cv2.VideoWriter_fourcc(*codec)

    # State
    blurred_prev = None
    blurred_cur = None
    out_writer = None
    ts_file = None
    ts_writer = None

    file_count = 0
    read_frames = 0
    writ_frames = 0  # within current chunk
    total_written = 0

    video_paths: List[str] = []
    csv_paths: List[str] = []

    def _open_new_chunk():
        """Open a new output video + CSV file pair."""
        nonlocal out_writer, ts_file, ts_writer, writ_frames, file_count

        # Close previous if open
        if out_writer is not None:
            out_writer.release()
        if ts_file is not None:
            ts_file.close()

        if max_frames > 0:
            out_name = f"{fname}_{file_count:03d}.{ext}"
        else:
            out_name = f"{fname}.{ext}"
        # Skip existing filenames
        while os.path.exists(out_name):
            file_count += 1
            out_name = f"{fname}_{file_count:03d}.{ext}"

        csv_name = f"{out_name}.csv"
        file_count += 1

        logging.info(f"  Chunk: {os.path.basename(out_name)}")
        out_writer = cv2.VideoWriter(out_name, fourcc, fps, (width, height))
        ts_file = open(csv_name, "w", newline="")
        ts_writer = csv.writer(ts_file)
        ts_writer.writerow(["inframe", "outframe", "timestamp"])
        writ_frames = 0

        video_paths.append(out_name)
        csv_paths.append(csv_name)

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                break

            ts = tstart + timedelta(seconds=read_frames / fps)

            # Initialise buffers on first frame
            if blurred_prev is None:
                blurred_prev = np.zeros((height, width), dtype=np.uint8)
                blurred_cur = np.zeros((height, width), dtype=np.uint8)
                _open_new_chunk()

            # Start a new chunk if we've hit the frame limit
            if max_frames > 0 and writ_frames >= max_frames:
                _open_new_chunk()

            read_frames += 1

            # Motion detection
            has_motion = check_motion(
                frame, blurred_prev, blurred_cur,
                threshold, min_area, kernel_width)

            if has_motion:
                out_writer.write(frame)
                ts_writer.writerow([
                    read_frames - 1,
                    writ_frames,
                    ts.isoformat(),
                ])
                writ_frames += 1
                total_written += 1

            # Progress reporting
            if progress_callback and read_frames % 500 == 0:
                progress_callback(read_frames, total_frames)

            # Interactive display
            if interactive:
                cv2.imshow("Motion Capture", frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q") or key == 27:
                    break

    except KeyboardInterrupt:
        logging.warning("Motion capture interrupted by user")
    finally:
        cap.release()
        if out_writer is not None:
            out_writer.release()
        if ts_file is not None:
            ts_file.close()
        if interactive:
            cv2.destroyAllWindows()

    if progress_callback:
        progress_callback(read_frames, total_frames)

    logging.info(
        f"Motion capture complete: "
        f"{read_frames} read, {total_written} written "
        f"({total_written / max(read_frames, 1) * 100:.1f}% kept), "
        f"{len(video_paths)} chunk(s)")

    return read_frames, total_written, video_paths, csv_paths


# ---------------------------------------------------------------------------
# Convenience wrapper matching step03's expected interface
# ---------------------------------------------------------------------------

def _chunk_frames(cfg: dict) -> int:
    """Frames per output chunk; 0 = never split.

    DIPLOMAT segments internally and writes one ``.dipui`` per run, which the
    correction tools open one at a time, so by default it gets one chunk.
    """
    value = (cfg.get("motion_detection", {}) or {}).get("max_frames_per_chunk")
    if value is None:
        return 0 if cfg.get("tracking_backend", "diplomat") == "diplomat" else 50000
    return int(value)


def run_motion_detection(video_path: Path,
                         output_dir: Path,
                         cfg: dict,
                         ) -> Tuple[List[Path], List[Path]]:
    """High-level wrapper: run motion detection on a merged video.

    Parameters
    ----------
    video_path : Path
        Path to the merged+cropped video.
    output_dir : Path
        Session output directory (chunk videos go into ``videos/``).
    cfg : dict
        Pipeline config dict (uses the ``motion_detection`` section).

    Returns
    -------
    chunk_videos : list of Path
        Paths to the motion-shortened chunk video files.
    csv_paths : list of Path
        Paths to the per-chunk CSV frame-mapping files.
    """
    mc = cfg.get("motion_detection", {})
    videos_dir = output_dir / "videos"
    videos_dir.mkdir(parents=True, exist_ok=True)

    output_stem = str(videos_dir / "motion_shortened")

    try:
        from tqdm import tqdm
        pbar = tqdm(total=0, desc="Motion detection", unit="frame")

        def _progress(current, total):
            if pbar.total == 0:
                pbar.total = total
                pbar.refresh()
            pbar.n = current
            pbar.refresh()
    except ImportError:
        pbar = None
        _progress = None

    _, _, vids, csvs = motion_capture(
        input_path=str(video_path),
        output_path=f"{output_stem}.avi",
        codec=mc.get("output_format", "MJPG"),
        max_frames=_chunk_frames(cfg),
        threshold=mc.get("threshold", 10),
        min_area=mc.get("min_area", 100),
        kernel_width=mc.get("kernel_width", 21),
        interactive=False,
        progress_callback=_progress,
    )

    if pbar is not None:
        pbar.close()

    return [Path(v) for v in vids], [Path(c) for c in csvs]
