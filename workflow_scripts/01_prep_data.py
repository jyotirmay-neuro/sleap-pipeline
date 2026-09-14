#!/usr/bin/env python3
"""
01_prep_data.py
===============
Video preparation before DIPLOMAT tracking (Step 1 of the DIPLOMAT pipeline).

Three sequential stages:
  1. MERGE    – FFmpeg concat of raw recording chunks → merged.mp4
  2. CROP     – FFmpeg crop to the arena ROI (defined interactively in napari)
  3. MOTION   – Frame-difference motion detection → motion-shortened AVI chunks
                + frame_remap.csv  (maps shortened-frame → original-frame index)

Why motion-shorten?
  Pose estimation is slow. A 4-hour recording at 28fps = ~400k frames; running
  the neural net on every frame wastes GPU time on frames where nothing moves.
  The motion filter typically cuts 60-80% of frames (animals rest most of the
  time), giving 3-5x faster inference with identical track quality on active
  periods.

  The frame_remap.csv is critical: it lets post-processing reconstruct
  full-length tracks (forward-filling removed frames with the last known
  position).

Video structure
---------------
  Raw video folders (e.g. ``11213``) contain recording chunks spread across
  subdirectories. All chunks are discovered recursively via rglob and merged
  into a single file. The analysis output directory is created alongside the
  source folder with the ``_analysed`` suffix (e.g. ``11213_analysed``).

Output layout
-------------
  <session_dir>/                    (e.g. 11213_analysed)
    merged.mp4                      uncropped merge (kept for timestamp OCR)
    merged_cropped.mp4              cropped merge (arena only)
    analysis_config.json            zones, objects, crop rect, OCR region
    motion_chunks/
      motion_shortened_000.avi      the motion-shortened video
      frame_remap_000.csv           shortened-frame → original-frame mapping

  By default the whole recording becomes a single motion_shortened_000.avi,
  because DIPLOMAT needs to see the entire video in one run (see
  DEFAULT_MAX_CHUNK_FRAMES). Setting chunk_frames > 0 splits it into
  motion_shortened_001.avi, _002.avi … each with its own frame_remap.

Prerequisites
-------------
  - Trained SLEAP-NN model directories (``best.ckpt`` + ``training_config.yaml``).
    DIPLOMAT loads these natively; there is no model-conversion step.
  - napari (for GUI region marking) — run this script directly on the Linux
    machine with a display (not over SSH). Use ``--skip-gui`` for headless.

Usage
-----
  python 01_prep_data.py /path/to/raw_video_parent [vid_folder_name ...]
                         [--skip-crop]           # no crop, full frame
                         [--skip-gui]            # use workflow_config.yaml values
                         [--skip-ocr]            # no timestamp OCR
                         [--regions-only]        # merge + mark regions, then stop

Marking regions and processing separately
-----------------------------------------
  Region marking needs a display; everything after it does not, and motion
  detection on a long recording takes an hour or more. To mark every session
  in one sitting at the machine and leave the rest to run headless:

    python 01_prep_data.py PARENT sessA sessB --regions-only   # at the console
    python 01_prep_data.py PARENT sessA sessB                  # later, over SSH

  A saved analysis_config.json is always reused, with or without the GUI;
  delete it to mark a session again.
                         [--chunk-frames N]      # max frames per motion chunk
                         [--threshold T]         # motion pixel threshold
                         [--min-area A]          # min contour area in px²
                         [--kernel K]            # Gaussian blur kernel width

Example (cockroach tracking)
----------------------------
  python 01_prep_data.py /home/jyotirmay/Documents/behaviour-recording-odornotrain 11213
"""

import argparse
import csv
import json
import logging
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

# ── Logging ──────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# ── Settings ──────────────────────────────────────────────────────────────────

# FFmpeg executable — imageio-ffmpeg provides a bundled copy if available
try:
    import imageio_ffmpeg
    FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
except ImportError:
    FFMPEG = "ffmpeg"

# Maximum frames per motion-shortened chunk; 0 disables splitting entirely.
#
# 0 is the intended setting. DIPLOMAT does its own internal segmentation and
# needs the whole video in one run: splitting it here produces one .dipui per
# piece, and `diplomat interact` opens those sequentially rather than as one
# timeline, so correction would happen piece by piece instead of over the whole
# recording. Splitting also measurably costs nothing to skip — DIPLOMAT handles
# a 9948-frame video fine once the skeleton term is off.
#
# Set a positive value only if a video genuinely will not fit in RAM. Step 03
# does stitch identities across chunk boundaries if you do.
DEFAULT_MAX_CHUNK_FRAMES: int = 0

# Motion detection parameters — tuned for small fast insects on a white arena.
# Adjust these first if you get too many or too few motion frames:

# Pixel intensity difference required to flag a pixel as "changed".
# Higher → more noise-tolerant but misses slow-moving animals.
# Lower  → captures subtle movements but flags sensor noise.
DEFAULT_THRESHOLD: int = 20

# Minimum contiguous changed-pixel area (in px²) to count as real motion.
# Filters single-pixel sensor noise. Should be smaller than the smallest animal.
DEFAULT_MIN_AREA: int = 500

# Gaussian blur kernel width (must be odd). Blurring before differencing
# suppresses high-frequency sensor noise. Wider kernel = more smoothing.
# For 4K video with large animals, try 11–21. For compressed SD video, 5–9.
DEFAULT_KERNEL: int = 5

VIDEO_EXTENSIONS = (".mp4", ".avi", ".mov", ".mkv", ".MP4", ".AVI", ".MOV", ".MKV")


# ══════════════════════════════════════════════════════════════════════════════
# FPS detection — ffprobe first, cv2 fallback, config last resort
# ══════════════════════════════════════════════════════════════════════════════

def _probe_fps(video_path: Path, fallback: float = 25.0) -> float:
    """Return the actual recorded FPS from the video container.

    Tries ffprobe first (parses r_frame_rate from the stream header, which
    reflects the true capture rate).  Falls back to cv2.CAP_PROP_FPS if ffprobe
    is unavailable or returns an unusable value.  Uses *fallback* only when
    both methods fail.
    """
    import json as _json
    import shutil

    ffprobe = shutil.which("ffprobe")
    if ffprobe:
        try:
            result = subprocess.run(
                [ffprobe, "-v", "error",
                 "-select_streams", "v:0",
                 "-show_entries", "stream=r_frame_rate,avg_frame_rate",
                 "-print_format", "json",
                 str(video_path)],
                capture_output=True, text=True, timeout=15,
            )
            if result.returncode == 0:
                data = _json.loads(result.stdout)
                streams = data.get("streams", [{}])
                rates = {}
                for key in ("r_frame_rate", "avg_frame_rate"):
                    raw = streams[0].get(key, "") if streams else ""
                    if "/" in raw:
                        num, den = raw.split("/")
                        if int(den) != 0:
                            fps = float(num) / float(den)
                            if 1.0 < fps < 1000.0:
                                rates[key] = fps
                # r_frame_rate is the nominal rate and normally the right one,
                # but a stream-copy concat can leave a timebase artefact there:
                # one merge of 20 fps chunks read r_frame_rate 59.94 while
                # avg_frame_rate (frames over duration) read 19.97. Every
                # velocity would have come out three times too high.
                if "r_frame_rate" in rates and "avg_frame_rate" in rates:
                    nominal, measured = rates["r_frame_rate"], rates["avg_frame_rate"]
                    if abs(nominal - measured) > 0.05 * measured:
                        log.warning(
                            f"FPS: r_frame_rate {nominal:.4f} disagrees with "
                            f"avg_frame_rate {measured:.4f}; using the average  "
                            f"[{video_path.name}]")
                        return measured
                for key in ("r_frame_rate", "avg_frame_rate"):
                    if key in rates:
                        log.info(f"FPS (ffprobe {key}): {rates[key]:.4f}  [{video_path.name}]")
                        return rates[key]
        except Exception as exc:
            log.debug(f"ffprobe failed ({exc}), falling back to cv2")

    # cv2 fallback
    try:
        cap = cv2.VideoCapture(str(video_path))
        fps = cap.get(cv2.CAP_PROP_FPS)
        cap.release()
        if fps and 1.0 < fps < 1000.0:
            log.info(f"FPS (cv2): {fps:.4f}  [{video_path.name}]")
            return fps
    except Exception:
        pass

    log.warning(f"Could not detect FPS from {video_path.name} — using fallback {fallback}")
    return fallback


# ══════════════════════════════════════════════════════════════════════════════
# STAGE 1 — Merge video chunks with FFmpeg
# ══════════════════════════════════════════════════════════════════════════════

def merge_video_chunks(video_dir: Path, output_path: Path) -> Path:
    """Concatenate all video files in *video_dir* into a single output video.

    Uses FFmpeg stream-copy (no re-encode) when possible — this is lossless
    and very fast. Automatically falls back to full re-encode if stream-copy
    produces a corrupt output (can happen with mismatched codec parameters
    between recording chunks).

    Parameters
    ----------
    video_dir : Path
        Directory containing raw video chunks (any order-sortable names).
    output_path : Path
        Destination path for the merged video.

    Returns
    -------
    Path
        Path to the merged video file.
    """
    if output_path.exists() and output_path.stat().st_size > 1_000_000:
        log.info(f"Merged video exists: {output_path.name} — skipping merge.")
        return output_path

    video_files = sorted(
        [p for p in video_dir.iterdir() if p.suffix in VIDEO_EXTENSIONS]
    )
    if not video_files:
        raise FileNotFoundError(f"No video files found in {video_dir}")

    log.info(f"Merging {len(video_files)} chunks → {output_path.name}")

    concat_list = output_path.parent / "_concat_list.txt"
    with open(concat_list, "w") as fh:
        for vp in video_files:
            fh.write(f"file '{vp.as_posix()}'\n")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        FFMPEG, "-y",
        "-f", "concat", "-safe", "0",
        "-i", str(concat_list),
        # Stream-copy: no re-encode, preserves original quality
        "-c", "copy",
        "-an",            # strip audio (not needed for tracking)
        "-loglevel", "warning",
        str(output_path),
    ]
    log.info(f"FFmpeg: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True)

    if result.returncode != 0 or not output_path.exists():
        log.warning("Stream-copy failed — retrying with full re-encode (libx264 crf=18)")
        cmd_re = [
            FFMPEG, "-y",
            "-f", "concat", "-safe", "0",
            "-i", str(concat_list),
            "-c:v", "libx264", "-crf", "18", "-preset", "fast",
            "-an", "-loglevel", "warning",
            str(output_path),
        ]
        result2 = subprocess.run(cmd_re, capture_output=True, text=True)
        if result2.returncode != 0:
            raise RuntimeError(f"FFmpeg merge failed:\n{result2.stderr}")

    concat_list.unlink(missing_ok=True)
    log.info(f"  → {output_path.name}  ({output_path.stat().st_size / 1e6:.1f} MB)")
    return output_path


def merge_video_chunks_list(video_files: list, output_path: Path) -> Path:
    """Concatenate an explicit list of video files (already sorted by caller)."""
    if output_path.exists() and output_path.stat().st_size > 1_000_000:
        log.info(f"Merged video exists: {output_path.name} — skipping merge.")
        return output_path
    if not video_files:
        raise FileNotFoundError("No video files provided for merge.")
    log.info(f"Merging {len(video_files)} chunk(s) → {output_path.name}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    concat_list = output_path.parent / "_concat_list.txt"
    with open(concat_list, "w") as fh:
        for vp in video_files:
            fh.write(f"file '{Path(vp).as_posix()}'\n")
    cmd = [FFMPEG, "-y", "-f", "concat", "-safe", "0",
           "-i", str(concat_list), "-c", "copy", "-an",
           "-loglevel", "warning", str(output_path)]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0 or not output_path.exists():
        log.warning("Stream-copy failed — retrying with full re-encode.")
        cmd_re = [FFMPEG, "-y", "-f", "concat", "-safe", "0",
                  "-i", str(concat_list),
                  "-c:v", "libx264", "-crf", "18", "-preset", "fast",
                  "-an", "-loglevel", "warning", str(output_path)]
        result2 = subprocess.run(cmd_re, capture_output=True, text=True)
        if result2.returncode != 0:
            raise RuntimeError(f"FFmpeg merge failed:\n{result2.stderr}")
    concat_list.unlink(missing_ok=True)
    log.info(f"  → {output_path.name}  ({output_path.stat().st_size / 1e6:.1f} MB)")
    return output_path


# ══════════════════════════════════════════════════════════════════════════════
# STAGE 2 — Crop to arena ROI
# ══════════════════════════════════════════════════════════════════════════════

def crop_video(input_path: Path, output_path: Path,
               x: int, y: int, w: int, h: int) -> Path:
    """Crop *input_path* to a rectangle and write to *output_path*.

    Cropping isolates the arena from the surrounding rig hardware, reducing
    the image area that SLEAP needs to process. This gives a small inference
    speedup and prevents background objects from confusing the pose model.

    The crop rectangle must be defined in the *uncropped* coordinate system.
    Tip: run napari on the merged video and use the cursor coordinates to find
    the arena corners.

    Parameters
    ----------
    x, y : int
        Top-left corner of the crop region (pixels from top-left of frame).
    w, h : int
        Width and height of the crop region in pixels.
    """
    if output_path.exists() and output_path.stat().st_size > 1_000_000:
        log.info(f"Cropped video exists: {output_path.name} — skipping crop.")
        return output_path

    log.info(f"Cropping {input_path.name} → {output_path.name}  crop={x},{y},{w},{h}")
    cmd = [
        FFMPEG, "-y",
        "-i", str(input_path),
        "-vf", f"crop={w}:{h}:{x}:{y}",
        "-c:v", "libx264", "-crf", "18", "-preset", "fast",
        "-an", "-loglevel", "warning",
        str(output_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"FFmpeg crop failed:\n{result.stderr}")
    log.info(f"  → {output_path.name}  ({output_path.stat().st_size / 1e6:.1f} MB)")
    return output_path


# ══════════════════════════════════════════════════════════════════════════════
# STAGE 3 — Motion detection and frame shortening
# ══════════════════════════════════════════════════════════════════════════════

def _check_motion(gray_cur: np.ndarray,
                  blurred_prev: np.ndarray,
                  blurred_cur: np.ndarray,
                  threshold: int,
                  min_area: int,
                  kernel_width: int) -> bool:
    """Return True if significant motion is detected vs the previous saved frame.

    Algorithm (derived from Argos, GPL-3.0):
      1. Gaussian blur current frame to suppress high-frequency sensor noise.
      2. Absolute-difference image with the blurred *previous saved* frame.
      3. Binary threshold: pixels whose difference exceeds *threshold* → 255.
      4. Dilate threshold mask to connect nearby changed regions.
      5. Find contours in the mask and check if any contour area exceeds
         *min_area* px². If yes → motion detected; blurred_prev updated.

    Parameters
    ----------
    gray_cur : ndarray (H, W) uint8
        Current frame in grayscale.
    blurred_prev : ndarray (H, W) uint8
        Blurred version of the last *saved* frame. Modified in-place on motion.
    blurred_cur : ndarray (H, W) uint8
        Working buffer, written in-place.
    threshold : int
        Per-pixel intensity change threshold.
    min_area : int
        Minimum contour area in px².
    kernel_width : int
        Gaussian blur kernel size (must be odd).
    """
    cv2.GaussianBlur(gray_cur, (kernel_width, kernel_width), 0, dst=blurred_cur)
    delta = cv2.absdiff(blurred_cur, blurred_prev)
    _, mask = cv2.threshold(delta, threshold, 255, cv2.THRESH_BINARY)
    mask = cv2.dilate(mask, None, iterations=2)

    # cv2.RETR_EXTERNAL: only outer contours (ignore nested holes)
    # cv2.CHAIN_APPROX_SIMPLE: compress horizontal/vertical runs → smaller memory
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    moving = any(cv2.contourArea(c) > min_area for c in contours)

    if moving:
        # Only update reference frame on motion: during static periods, blurred_prev
        # stays fixed, so subsequent still frames are compared to the same reference.
        blurred_prev[:] = blurred_cur
    return moving


def motion_shorten(video_path: Path,
                   output_dir: Path,
                   max_chunk_frames: int = DEFAULT_MAX_CHUNK_FRAMES,
                   threshold: int = DEFAULT_THRESHOLD,
                   min_area: int = DEFAULT_MIN_AREA,
                   kernel_width: int = DEFAULT_KERNEL) -> list[Path]:
    """Read *video_path*, write only frames with motion to chunked AVI files.

    For each output chunk a companion CSV is written with columns:
      inframe   – original frame index in *video_path*
      outframe  – frame index within the chunk AVI

    These CSVs are used in Step 3 to map SLEAP predictions back to original
    frame indices.

    Parameters
    ----------
    video_path : Path
        Input video (merged cropped video from Stage 2).
    output_dir : Path
        Directory to write chunks and CSVs into.
    max_chunk_frames : int
        Maximum frames per output chunk. When this is reached the current AVI
        is closed and a new one opened. Splitting is needed because SLEAP loads
        entire AVI files into memory — very large files exhaust VRAM.

    Returns
    -------
    list of Path
        Paths to all output chunk AVI files.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    fps = _probe_fps(video_path, fallback=25.0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    log.info(f"Motion detection: {video_path.name}  {total} frames  {fps:.1f} fps  {w}×{h}")

    chunk_idx = 0
    chunk_frames = 0
    out_writer: cv2.VideoWriter | None = None
    csv_file = None
    csv_writer = None
    chunk_paths: list[Path] = []

    blurred_prev = np.zeros((h, w), dtype=np.uint8)
    blurred_cur  = np.zeros((h, w), dtype=np.uint8)
    inited = False  # blurred_prev not yet initialised

    def _open_chunk(idx: int):
        avi_path = output_dir / f"motion_shortened_{idx:03d}.avi"
        csv_path = output_dir / f"frame_remap_{idx:03d}.csv"
        fourcc = cv2.VideoWriter_fourcc(*"XVID")
        writer = cv2.VideoWriter(str(avi_path), fourcc, fps, (w, h), isColor=True)
        if not writer.isOpened():
            raise RuntimeError(f"Cannot open VideoWriter: {avi_path}")
        csv_fh = open(csv_path, "w", newline="")
        cw = csv.writer(csv_fh)
        cw.writerow(["inframe", "outframe"])  # header
        chunk_paths.append(avi_path)
        log.info(f"  Opened chunk {idx}: {avi_path.name}")
        return writer, csv_fh, cw

    saved_total = 0
    orig_frame = 0

    out_writer, csv_file, csv_writer = _open_chunk(chunk_idx)

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        if not inited:
            # Initialise the reference frame with the first frame's blur
            cv2.GaussianBlur(gray, (kernel_width, kernel_width), 0, dst=blurred_prev)
            inited = True
            # Always save the first frame so we have a starting reference
            out_writer.write(frame)
            csv_writer.writerow([orig_frame, chunk_frames])
            chunk_frames += 1
            saved_total += 1
        else:
            if _check_motion(gray, blurred_prev, blurred_cur,
                             threshold, min_area, kernel_width):
                out_writer.write(frame)
                csv_writer.writerow([orig_frame, chunk_frames])
                chunk_frames += 1
                saved_total += 1

                # Roll over to a new chunk when limit is reached.
                # max_chunk_frames <= 0 disables chunking — single output file.
                if max_chunk_frames > 0 and chunk_frames >= max_chunk_frames:
                    out_writer.release()
                    csv_file.close()
                    chunk_idx += 1
                    chunk_frames = 0
                    out_writer, csv_file, csv_writer = _open_chunk(chunk_idx)

        orig_frame += 1
        if orig_frame % 5000 == 0:
            pct = 100 * orig_frame / max(total, 1)
            log.info(f"  Frame {orig_frame}/{total} ({pct:.0f}%)  "
                     f"saved {saved_total} ({100*saved_total/max(orig_frame,1):.0f}%)")

    cap.release()
    if out_writer:
        out_writer.release()
    if csv_file:
        csv_file.close()

    log.info(f"Motion detection complete: {saved_total}/{orig_frame} frames saved "
             f"({100*saved_total/max(orig_frame,1):.1f}%)  "
             f"{len(chunk_paths)} chunk(s)")
    return chunk_paths


# ══════════════════════════════════════════════════════════════════════════════
# STAGE 2b — OCR timestamp extraction + temporal validation
# ══════════════════════════════════════════════════════════════════════════════

def extract_timestamps(video_path: Path,
                       output_dir: Path,
                       fps: float,
                       ocr_region: Optional[tuple] = None,
                       sample_every: int = 30) -> Optional[Path]:
    """
    OCR-extract embedded timestamps, applying scaling and debug dumping.
    """
    try:
        import pytesseract
        import pandas as pd
        import re
    except ImportError:
        log.warning("pytesseract or pandas not installed. Skipping timestamp OCR.")
        return None

    csv_path = output_dir / "timestamp_data.csv"
    if csv_path.exists():
        log.info(f"Timestamp CSV exists: {csv_path.name}, skipping OCR.")
        return csv_path

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        log.warning(f"Cannot open {video_path.name} for OCR.")
        return None

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    h     = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    w     = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))

    if ocr_region is None:
        x0, y0, x1, y1 = w // 2, int(h * 0.80), w, h
    else:
        x0, y0, x1, y1 = ocr_region

    log.info(f"Timestamp OCR: {video_path.name} fps={fps:.2f} "
             f"sample_every={sample_every} region=({x0},{y0}) to ({x1},{y1})")

    _FORMATS = [
        "%Y-%m-%d %H:%M:%S", "%Y/%m/%d %H:%M:%S",
        "%d-%m-%Y %H:%M:%S", "%d/%m/%Y %H:%M:%S",
        "%H:%M:%S"
    ]
    
    # Relaxed regex to catch potential fragmentation
    time_pattern = re.compile(r"(\d{2,4}[-/]\d{2}[-/]\d{2,4}\s+)?(\d{2}[:;]\d{2}[:;]\d{2})")

    rows: list = []
    baseline_dt = None
    baseline_frame: int = 0

    for orig_frame in range(0, total, sample_every):
        cap.set(cv2.CAP_PROP_POS_FRAMES, orig_frame)
        ok, frame = cap.read()
        if not ok:
            break

        # Crop and preprocess
        roi = frame[y0:y1, x0:x1]
        
        # Scale up by 2x for better OCR recognition
        roi_scaled = cv2.resize(roi, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
        gray = cv2.cvtColor(roi_scaled, cv2.COLOR_BGR2GRAY)

        # Pass grayscale directly (no manual thresholding)
        raw_text = pytesseract.image_to_string(
            gray,
            config="--psm 6 -c tessedit_char_whitelist=0123456789-:/OolI",
        ).strip()

        clean_text = raw_text.replace("O", "0").replace("o", "0").replace("l", "1").replace("I", "1").replace(";", ":")

        parsed_dt   = None
        parsed_ok   = False
        expected_dt = None
        drift_sec   = None

        match = time_pattern.search(clean_text)
        if match:
            target_str = match.group(0).strip()
            for fmt in _FORMATS:
                try:
                    parsed_dt = datetime.strptime(target_str, fmt)
                    parsed_ok = True
                    break
                except ValueError:
                    pass

        if parsed_ok:
            if baseline_dt is None:
                baseline_dt = parsed_dt
                baseline_frame = orig_frame
            
            expected_dt = baseline_dt + timedelta(seconds=(orig_frame - baseline_frame) / fps)
            drift_sec = (parsed_dt - expected_dt).total_seconds()

        rows.append({
            "frame_idx":     orig_frame,
            "raw_ocr":       raw_text,
            "timestamp_str": str(parsed_dt) if parsed_dt else "",
            "parsed_ok":     parsed_ok,
            "expected_time": str(expected_dt) if expected_dt else "",
            "drift_seconds": round(drift_sec, 3) if drift_sec is not None else None
        })

    cap.release()

    pd.DataFrame(rows).to_csv(csv_path, index=False)

    n_ok = sum(r["parsed_ok"] for r in rows)
    log.info(f"OCR complete: {n_ok}/{len(rows)} frames parsed.")
    return csv_path


# ══════════════════════════════════════════════════════════════════════════════
# STAGE 2c — Zone and object polygon definition → analysis_config.json
# ══════════════════════════════════════════════════════════════════════════════

def write_analysis_config(output_dir: Path,
                          zones:   list,
                          objects: list,
                          fps: float,
                          crop_rect: Optional[list] = None,
                          ocr_region: Optional[list] = None) -> Path:
    """Write analysis_config.json, read by step 03 and the analysis notebook.

    Why a separate JSON file?
      Zones and objects are experiment-level geometry that stays fixed across
      replicates.  Storing them as JSON lets you reuse the same config across
      sessions, load them into Python for custom analysis, or edit them with
      any text editor.

    Coordinate convention:
      All coordinates must be in [y, x] (row, col) order, matching napari's
      convention.  This is the same order used when you read frame coordinates
      from napari or from a mouse click in OpenCV (row-major indexing).

    Parameters
    ----------
    zones : list of {"name": str, "points": [[y,x], [y,x], ...]}
        Polygon vertices defining the named arena zones.  Points should form
        a closed polygon (first ≠ last is fine; Shapely closes automatically).
        Example: [{"name": "center", "points": [[100,100],[100,400],[400,400],[400,100]]}]
    objects : list of {"name": str, "points": [[y,x], ...]}
        Same format for object regions (nest boxes, food zones, etc.).
    fps : float
        Recording frame rate.  Stored in the config for use in metrics.
    crop_rect : [x, y, w, h] or None
        The crop rectangle applied to the video (uncropped pixel coordinates).
        Stored for reference; coordinates in zones/objects must already be in
        the *cropped* frame coordinate system.
    """
    config = {
        "fps":        fps,
        "crop_rect":  crop_rect,
        "ocr_region": ocr_region,
        "zones":      [{"name": z["name"], "coordinates": z.get("points", [])} for z in zones],
        "objects":    [{"name": o["name"], "coordinates": o.get("points", [])} for o in objects],
    }

    # A region with no vertices is almost always a config-only entry that was
    # never drawn — it would silently produce no measurements downstream.
    empty = [r["name"] for group in ("zones", "objects")
             for r in config[group] if not r["coordinates"]]
    if empty:
        log.warning(
            f"No coordinates for: {empty}. These were named but never drawn, so "
            f"they will produce nothing downstream. Mark them in the GUI, or "
            f"give each a 'points' list in workflow_config.yaml.")

    out_path = output_dir / "analysis_config.json"
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as fh:
        json.dump(config, fh, indent=2)

    log.info(f"analysis_config.json: {len(zones)} zone(s), {len(objects)} object(s) "
             f"→ {out_path}")
    return out_path


# ══════════════════════════════════════════════════════════════════════════════
# Interactive region-marking GUI — napari (ported from main toolkit step01)
# ══════════════════════════════════════════════════════════════════════════════

def _print_roi_guide(vid_name: str, zone_names: list, obj_names: list,
                     ocr_enabled: bool = True, crop_enabled: bool = True) -> None:
    print(f"\n{'─'*60}")
    print(f"NAPARI ROI marking — {vid_name}")
    print(f"{'─'*60}")
    if crop_enabled:
        print("  crop_region  [green rectangle]  → draw ONE rectangle around the arena")
        print("                                    (optional — skip it to use the full frame)")
    else:
        print("  crop_region                     → disabled, using the full frame")
    if ocr_enabled:
        print("  ocr_region   [yellow rectangle] → draw ONE rectangle over the timestamp")
    else:
        print("  ocr_region                      → disabled (OCR off)")
    if zone_names:
        print(f"  zone layers  [blue polygons]    → {zone_names}")
    if obj_names:
        print(f"  object layers[red polygons]     → {obj_names}")
    print()
    print("  Any number of regions is fine:")
    print("    • draw several polygons in one layer — they become name, name_2, …")
    print("    • or click ⊕ in the Layers panel and name it zone_X / object_X")
    print()
    print("  Close the napari window when done.")
    print(f"{'─'*60}\n")


def _extract_regions_from_viewer(viewer, img_w: int, img_h: int) -> tuple:
    """Extract crop/ocr/zones/objects from napari viewer after it closes.

    Returns
    -------
    crop_rect  : [x, y, w, h] or None
    ocr_region : [x0, y0, x1, y1] or None
    zones      : list of {"name": str, "points": [[y,x], ...]}  — cropped coords
    objects    : list of {"name": str, "points": [[y,x], ...]}  — cropped coords
    """
    def _shapes(layer_name: str):
        """Shapes of a layer, or an empty list if the layer was never created.

        Layers are optional: the crop layer is absent when cropping is off, and
        the OCR layer when OCR is off, so this must not raise.
        """
        if layer_name not in viewer.layers:
            return []
        # layer.data may be a numpy array in newer napari — use len(), not bool().
        return list(viewer.layers[layer_name].data)

    # ── Crop region ──────────────────────────────────────────────────────────
    crop_rect = None
    crop_data = _shapes("crop_region")
    if len(crop_data) > 0:
        if len(crop_data) > 1:
            log.warning("Multiple crop rectangles drawn — using the first one.")
        rect = crop_data[0]
        rows, cols = rect[:, 0], rect[:, 1]
        x0 = max(0, int(np.min(cols)))
        y0 = max(0, int(np.min(rows)))
        x1 = min(img_w, int(np.max(cols)))
        y1 = min(img_h, int(np.max(rows)))
        crop_rect = [x0, y0, x1 - x0, y1 - y0]
        log.info(f"Crop region: {crop_rect}")

    # ── OCR region ───────────────────────────────────────────────────────────
    ocr_region = None
    ocr_data = _shapes("ocr_region")
    if len(ocr_data) > 0:
        if len(ocr_data) > 1:
            log.warning("Multiple OCR rectangles drawn — using the first one.")
        rect = ocr_data[0]
        rows, cols = rect[:, 0], rect[:, 1]
        ocr_region = [
            max(0, int(np.min(cols))), max(0, int(np.min(rows))),
            min(img_w, int(np.max(cols))), min(img_h, int(np.max(rows))),
        ]
        log.info(f"OCR region: {ocr_region}")

    # ── Zones / objects: name-prefix iteration (no isinstance) ───────────────
    # Coordinates are stored relative to the cropped frame, since that is what
    # everything downstream works in.
    crop_x = crop_rect[0] if crop_rect else 0
    crop_y = crop_rect[1] if crop_rect else 0

    def _collect(prefix: str, label: str) -> list:
        """One entry per shape drawn, across all layers with this prefix.

        Several shapes may be drawn in a single layer — each becomes its own
        region, suffixed _2, _3 … so the count of regions is not limited by the
        number of names in the config.
        """
        out = []
        for layer in viewer.layers:
            if not layer.name.startswith(prefix) or len(layer.data) == 0:
                continue
            base = layer.name[len(prefix):]
            for i, shape in enumerate(layer.data):
                name = base if i == 0 else f"{base}_{i + 1}"
                pts = [[float(p[0]) - crop_y, float(p[1]) - crop_x] for p in shape]
                out.append({"name": name, "points": pts})
                log.info(f"{label} '{name}': {len(pts)} vertices")
        return out

    zones = _collect("zone_", "Zone")
    objects = _collect("object_", "Object")

    return crop_rect, ocr_region, zones, objects


def select_all_regions(video_path: Path, cfg: dict,
                       skip_ocr: bool = False,
                       skip_crop: bool = False) -> tuple:
    """Open napari to mark crop, OCR region, zones, and objects.

    Ported directly from the main toolkit's step01_roi_selection.py — same
    viewer setup, same layer conventions, same extraction logic.  Only
    dependency beyond napari is cv2 + numpy (both already required).

    Layer guide (all drawn on the uncropped first frame):
      crop_region   [green rectangle]  — arena bounding box
      ocr_region    [yellow rectangle] — timestamp location
      zone_<name>   [blue polygon]     — one per zone name from config
      object_<name> [red polygon]      — one per object name from config

    Returns
    -------
    crop_rect  : [x, y, w, h] or None
    ocr_region : [x0, y0, x1, y1] or None
    zones      : list of {"name": str, "points": [[y,x], ...]}
    objects    : list of {"name": str, "points": [[y,x], ...]}
    """
    import napari

    # Read first frame.
    cap = cv2.VideoCapture(str(video_path))
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"Cannot read first frame from {video_path}")
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img_h, img_w = frame_rgb.shape[:2]

    # ── Create viewer (identical to main toolkit) ────────────────────────────
    legend = ["BLUE=zones", "RED=objects"]
    if not skip_crop:
        legend.insert(0, "GREEN=crop")
    if not skip_ocr:
        legend.insert(-2 if not skip_crop else 0, "YELLOW=ocr")
    viewer = napari.Viewer(title=(
        f"Mark ROIs: {video_path.stem}  |  "
        + "  ".join(legend) + "  —  close when done"
    ))
    viewer.add_image(frame_rgb, name="video_frame")

    # ── Optional utility layers ──────────────────────────────────────────────
    # Only offered when that feature is enabled, so the viewer never invites a
    # region that would be thrown away.
    if not skip_crop:
        viewer.add_shapes(
            [], name="crop_region", ndim=2,
            edge_color="green", face_color=[0, 1, 0, 0.06], edge_width=3,
        )
    if not skip_ocr:
        viewer.add_shapes(
            [], name="ocr_region", ndim=2,
            edge_color="yellow", face_color=[1, 1, 0, 0.06], edge_width=2,
        )

    # ── One layer per zone name ──────────────────────────────────────────────
    zone_names = [z["name"] for z in cfg.get("zones", [])] or ["zone_1"]
    for zname in zone_names:
        layer_name = zname if zname.startswith("zone_") else f"zone_{zname}"
        viewer.add_shapes(
            [], name=layer_name, ndim=2,
            edge_color="#4488ff", face_color=[0.27, 0.53, 1, 0.15], edge_width=2,
        )

    # ── One layer per object name ────────────────────────────────────────────
    obj_names = [o["name"] for o in cfg.get("objects", [])] or ["object_1"]
    for oname in obj_names:
        layer_name = oname if oname.startswith("object_") else f"object_{oname}"
        viewer.add_shapes(
            [], name=layer_name, ndim=2,
            edge_color="#ff4444", face_color=[1, 0.27, 0.27, 0.15], edge_width=2,
        )

    _print_roi_guide(video_path.stem, zone_names, obj_names,
                     ocr_enabled=not skip_ocr, crop_enabled=not skip_crop)

    napari.run()

    # ── Warn if OCR region missing but OCR is enabled ────────────────────────
    if not skip_ocr and len(viewer.layers["ocr_region"].data) < 1:
        log.warning(
            "OCR is enabled but no OCR region was drawn.\n"
            "  Re-run with the GUI and draw a rectangle in 'ocr_region',\n"
            "  OR pass --skip-ocr to disable timestamp extraction.")

    return _extract_regions_from_viewer(viewer, img_w, img_h)


# ══════════════════════════════════════════════════════════════════════════════
# Config loading + session discovery (shared helpers)
# ══════════════════════════════════════════════════════════════════════════════

def _resolve_regions(session: Path, merged: Path, cfg: dict, launch_gui: bool,
                     skip_ocr: bool, skip_crop: bool) -> tuple:
    """Where one session's crop, OCR region, zones and objects come from.

    A saved analysis_config.json wins, with or without the GUI. It used to be
    reused only when the GUI was enabled: --skip-gui took the regions from
    workflow_config.yaml instead and wrote them over the file, so a headless
    re-run after marking by hand replaced the marking with the config's
    placeholders -- no crop and empty zones. Delete the file to re-mark.

    Returns crop_rect, ocr_region, zones, objects, and whether they were read
    from the saved file.
    """
    acfg_path = session / "analysis_config.json"
    if acfg_path.exists():
        log.info(f"Using the regions saved in {acfg_path.name} "
                 f"(delete it to mark this session again).")
        with open(acfg_path) as fh:
            acfg = json.load(fh)
        zones = [{"name": z["name"], "points": z["coordinates"]}
                 for z in acfg.get("zones", [])]
        objects = [{"name": o["name"], "points": o["coordinates"]}
                   for o in acfg.get("objects", [])]
        return acfg.get("crop_rect"), acfg.get("ocr_region"), zones, objects, True

    if launch_gui:
        log.info("Launching napari region-marking GUI…")
        try:
            crop_rect, ocr_region, zones, objects = select_all_regions(
                merged, cfg, skip_ocr=skip_ocr, skip_crop=skip_crop)
        except ImportError:
            log.error(
                "napari is not installed.  Install it:\n"
                "  pip install 'napari[all]>=0.4.19'\n"
                "OR pass --skip-gui to use values from workflow_config.yaml.")
            sys.exit(1)
        return crop_rect, ocr_region, zones, objects, False

    log.info("GUI skipped — using regions from workflow_config.yaml.")
    return (cfg.get("crop"), cfg.get("ocr_region"),
            cfg.get("zones", []) or [], cfg.get("objects", []) or [], False)
# ══════════════════════════════════════════════════════════════════════════════

def _load_workflow_config(script_path: Path, main_dir: Path) -> dict:
    """Search for workflow_config.yaml near the script, in main_dir, and cwd."""
    import yaml
    search = [script_path.parent, main_dir, Path.cwd()]
    for d in search:
        candidate = d / "workflow_config.yaml"
        if candidate.exists():
            with open(candidate) as fh:
                cfg = yaml.safe_load(fh) or {}
            log.info(f"Config: {candidate}")
            return cfg
    log.warning("workflow_config.yaml not found — using built-in defaults.")
    return {}


def _discover_sessions(main_dir: Path, vid_folders: list,
                       output_suffix: str, video_extensions: list):
    """Yield (vid_folder_name, source_dir, output_dir) for each session to process.

    If vid_folders is empty, all immediate subdirectories that are NOT output dirs
    are processed.  Source videos are discovered recursively via rglob.
    """
    ext_set = {e.lower().lstrip(".") for e in video_extensions}

    if vid_folders:
        candidates = [main_dir / name for name in vid_folders]
    else:
        candidates = sorted(
            d for d in main_dir.iterdir()
            if d.is_dir() and not d.name.endswith(output_suffix)
        )

    for source_dir in candidates:
        if not source_dir.is_dir():
            log.warning(f"Session directory not found: {source_dir} — skipping.")
            continue
        output_dir = main_dir / (source_dir.name + output_suffix)
        # Check at least one video exists
        has_video = any(
            f.suffix.lower().lstrip(".") in ext_set
            for f in source_dir.rglob("*") if f.is_file()
        )
        if not has_video:
            log.warning(f"No videos found in {source_dir} — skipping.")
            continue
        yield source_dir.name, source_dir, output_dir


def _collect_videos(source_dir: Path, video_extensions: list) -> list:
    """Return all video files under source_dir, sorted naturally."""
    ext_set = {e.lower().lstrip(".") for e in video_extensions}

    def _nat_key(p: Path):
        import re
        return [int(t) if t.isdigit() else t.lower()
                for t in re.split(r"(\d+)", str(p))]

    return sorted(
        [f for f in source_dir.rglob("*")
         if f.is_file() and f.suffix.lower().lstrip(".") in ext_set],
        key=_nat_key,
    )


# ══════════════════════════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("main_dir", type=Path,
                        help="Parent directory containing vid_folder(s) with raw videos")
    parser.add_argument("vid_folders", nargs="*",
                        help="Specific vid_folder name(s) to process. "
                             "Default: all non-output subdirectories of main_dir.")

    # ── Region marking / crop ─────────────────────────────────────────────────
    parser.add_argument("--skip-crop", action="store_true",
                        help="Do not crop; run motion detection on the full frame. "
                             "The GUI still opens for zones/objects/OCR unless "
                             "--skip-gui is also given.")
    parser.add_argument("--skip-gui", action="store_true",
                        help="Skip napari GUI; use crop/ocr/zones from workflow_config.yaml")

    # ── Motion detection (overrides config) ───────────────────────────────────
    parser.add_argument("--chunk-frames", type=int, default=None,
                        help=f"Max frames per motion chunk (config default: "
                             f"{DEFAULT_MAX_CHUNK_FRAMES}). 0 or negative = "
                             f"no chunking, a single output file. 0 is normally "
                             f"what you want: DIPLOMAT needs the whole video in "
                             f"one run.")
    parser.add_argument("--threshold",   type=int, default=None,
                        help=f"Motion pixel threshold (config default: {DEFAULT_THRESHOLD})")
    parser.add_argument("--min-area",    type=int, default=None,
                        help=f"Min contour area px² (config default: {DEFAULT_MIN_AREA})")
    parser.add_argument("--kernel",      type=int, default=None,
                        help=f"Blur kernel width, must be odd (config default: {DEFAULT_KERNEL})")

    # ── OCR ───────────────────────────────────────────────────────────────────
    parser.add_argument("--skip-ocr", action="store_true",
                        help="Skip OCR timestamp extraction")
    parser.add_argument("--ocr-every", type=int, default=None,
                        help="Sample every N frames for OCR. Overrides config.")
    parser.add_argument("--regions-only", action="store_true",
                        help="Merge and mark regions, write analysis_config.json, "
                             "then stop. A later run without the flag reuses the "
                             "saved regions and needs no display.")

    args = parser.parse_args()
    main_dir = args.main_dir.resolve()

    # ── Load config ───────────────────────────────────────────────────────────
    cfg = _load_workflow_config(Path(__file__), main_dir)
    output_suffix    = cfg.get("output_suffix", "_analysed")
    video_extensions = cfg.get("video_extensions", ["mp4", "avi", "mov", "mkv"])
    # CLI beats config, config beats the module default. Use `is not None`
    # rather than `or`: 0 is a legitimate value for every one of these, and
    # `or` would silently discard it.
    def _pick(cli_value, key, default):
        if cli_value is not None:
            return cli_value
        value = cfg.get(key)
        return default if value is None else value

    skip_ocr    = args.skip_ocr or bool(cfg.get("skip_ocr", False))
    skip_crop   = args.skip_crop or bool(cfg.get("skip_crop", False))
    skip_gui    = args.skip_gui or bool(cfg.get("skip_gui", False))
    ocr_every   = _pick(args.ocr_every, "ocr_every", 30)
    chunk_frames = _pick(args.chunk_frames, "chunk_frames", DEFAULT_MAX_CHUNK_FRAMES)
    threshold   = _pick(args.threshold, "threshold", DEFAULT_THRESHOLD)
    min_area    = _pick(args.min_area, "min_area", DEFAULT_MIN_AREA)
    kernel      = _pick(args.kernel, "kernel", DEFAULT_KERNEL)

    if chunk_frames is not None and chunk_frames <= 0:
        log.info("Chunking DISABLED — single motion_shortened_000.avi will be produced")

    # ── Determine whether to launch the napari GUI ────────────────────────────
    # The GUI, cropping and OCR are independent: skipping the crop still lets
    # you mark zones, objects and the OCR region. Only --skip-gui (or
    # skip_gui in the config) suppresses the viewer, in which case every region
    # is read from workflow_config.yaml.
    launch_gui = not skip_gui
    if args.regions_only and skip_gui:
        sys.exit("ERROR: --regions-only marks regions in the GUI, so it cannot be "
                 "combined with --skip-gui or skip_gui: true.")

    # ── Process each session ──────────────────────────────────────────────────
    sessions = list(_discover_sessions(
        main_dir, args.vid_folders, output_suffix, video_extensions))
    if not sessions:
        sys.exit("ERROR: No sessions found. Check main_dir and vid_folder names.")

    log.info(f"Found {len(sessions)} session(s) to process.")

    for vid_name, source_dir, session in sessions:
        log.info("")
        log.info(f"{'='*60}")
        log.info(f"Session: {vid_name}")
        log.info(f"  Source : {source_dir}")
        log.info(f"  Output : {session}")
        log.info(f"{'='*60}")
        session.mkdir(parents=True, exist_ok=True)

        # Collect all video chunks (recursive)
        video_files = _collect_videos(source_dir, video_extensions)
        log.info(f"  Found {len(video_files)} video file(s).")

        # ── Stage 1: Merge ────────────────────────────────────────────────────
        merged = merge_video_chunks_list(video_files, session / "merged.mp4")

        # Probe actual FPS from the merged video; config value is last resort.
        fps = _probe_fps(merged, fallback=cfg.get("fps", 25.0))

        # ── Stage 2: Regions: a saved marking, the GUI, or the config ─────────
        crop_rect, ocr_region, zones, objects, from_file = _resolve_regions(
            session, merged, cfg, launch_gui, skip_ocr, skip_crop)

        # Saved before any slow stage, so a marking survives a later failure.
        # A marking read back from the file is left exactly as it was.
        if not from_file:
            write_analysis_config(session, zones, objects,
                                  fps=fps, crop_rect=crop_rect,
                                  ocr_region=ocr_region)

        if args.regions_only:
            log.info(f"Regions saved for {vid_name}; stopping here (--regions-only). "
                     f"Run again without it to crop and motion-shorten.")
            continue

        if skip_crop and crop_rect:
            log.info("Cropping disabled — ignoring the marked crop region.")
            crop_rect = None

        # ── Cropping, applied however the region was obtained ─────────────────
        if crop_rect:
            x, y, w, h = crop_rect
            log.info(f"Crop: x={x} y={y} w={w} h={h}")
            video_for_motion = crop_video(merged, session / "merged_cropped.mp4",
                                          x, y, w, h)
        else:
            log.info("No crop region — motion detection on the full frame.")
            video_for_motion = merged

        # ── Stage 2b: OCR timestamp extraction ───────────────────────────────
        if not skip_ocr:
            extract_timestamps(merged, session, fps,
                               ocr_region=tuple(ocr_region) if ocr_region else None,
                               sample_every=ocr_every)
        else:
            log.info("OCR skipped.")

        # ── Stage 3: Motion detection ─────────────────────────────────────────
        chunk_dir = session / "motion_chunks"
        chunks = motion_shorten(
            video_for_motion, chunk_dir,
            max_chunk_frames=chunk_frames,
            threshold=threshold,
            min_area=min_area,
            kernel_width=kernel,
        )

        log.info(f"Session {vid_name} complete.")
        log.info(f"  Motion chunks ({len(chunks)}): {chunk_dir}")
        log.info("  Next step — run DIPLOMAT tracking (models and animal count "
                 "come from workflow_config.yaml):")
        log.info(f"    python 02_diplomat_track.py {session}")


if __name__ == "__main__":
    main()
