"""Timestamp extraction and video integrity validation.

Reads embedded timestamps (yyyy-mm-dd hh:mm:ss) from the bottom-right
corner of every frame in a merged (uncropped) video via Tesseract OCR,
then performs rigorous integrity checks: monotonicity, continuity,
frame-drop detection, FPS consistency, and duration alignment.

Outputs
-------
- ``timestamp_data.csv`` — per-frame OCR results
- ``video_metadata.json`` — aggregate metadata + validation results
"""

import csv
import json
import logging
import re
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from sleap_pipeline.utils import probe_fps as _probe_fps

try:
    import pytesseract
    # Verify the Tesseract binary is actually reachable
    pytesseract.get_tesseract_version()
    _HAS_TESSERACT = True
except ImportError:
    _HAS_TESSERACT = False
except pytesseract.TesseractNotFoundError:
    # pytesseract installed but the tesseract binary is missing
    _HAS_TESSERACT = False


logger = logging.getLogger(__name__)

# Regex for yyyy-mm-dd hh:mm:ss (with flexible separators).
# Date separators: - / .
# Time separators: : .   (OCR often misreads colons as periods)
# The date-time gap accepts any whitespace OR a single separator character
# to handle OCR merging the space into a digit/punctuation.
_TS_PATTERN = re.compile(
    r"(\d{4})[/\-.](\d{1,2})[/\-.](\d{1,2})"
    r"[\s/\-.:]+(\d{1,2})[:.]+(\d{2})[:.]+(\d{2})"
)


# ---------------------------------------------------------------------------
# OCR helpers
# ---------------------------------------------------------------------------

def _extract_roi(frame: np.ndarray,
                 ocr_region: Optional[dict] = None,
                 roi_w: int = 600, roi_h: int = 400) -> np.ndarray:
    """Crop the OCR region from *frame*.

    If *ocr_region* is provided (``{"x0", "y0", "x1", "y1"}``), use those
    exact pixel coordinates.  Otherwise fall back to a bottom-right crop of
    *roi_w* × *roi_h*.
    """
    h, w = frame.shape[:2]
    if ocr_region:
        x0 = max(0, int(ocr_region["x0"]))
        y0 = max(0, int(ocr_region["y0"]))
        x1 = min(w, int(ocr_region["x1"]))
        y1 = min(h, int(ocr_region["y1"]))
        return frame[y0:y1, x0:x1]
    x0 = max(w - roi_w, 0)
    y0 = max(h - roi_h, 0)
    return frame[y0:h, x0:w]


def _preprocess_for_ocr(roi: np.ndarray) -> np.ndarray:
    """Convert ROI to high-contrast grayscale for Tesseract.

    Optimised for computer-generated timestamp overlays (clean, fixed-
    width font with consistent contrast).  Uses global Otsu thresholding
    instead of adaptive — adaptive creates too much noise on the mostly-
    uniform dark backgrounds typical of camera overlays.
    """
    if roi.ndim == 3:
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    else:
        gray = roi.copy()

    # Upscale 3× for better glyph separation on small text
    gray = cv2.resize(gray, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)

    # Light blur to smooth upscale artefacts before thresholding
    gray = cv2.GaussianBlur(gray, (3, 3), 0)

    # If text is light on dark (mean < 128), invert first so Otsu sees
    # dark text on white — its expected input distribution.
    if np.mean(gray) < 128:
        gray = cv2.bitwise_not(gray)

    # Otsu global threshold — ideal for bimodal (text vs background)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)

    # Morphological close to fill small gaps inside characters
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    return binary


def _ocr_timestamp(frame: np.ndarray,
                   ocr_region: Optional[dict] = None,
                   roi_w: int = 600, roi_h: int = 400,
                   ) -> Tuple[Optional[str], Optional[datetime]]:
    """Extract and parse a timestamp from *frame*.

    Returns
    -------
    raw_text : str or None
        Raw OCR output (stripped).
    parsed : datetime or None
        Parsed datetime if the pattern matched, else None.
    """
    roi = _extract_roi(frame, ocr_region=ocr_region, roi_w=roi_w, roi_h=roi_h)
    processed = _preprocess_for_ocr(roi)

    # Tesseract config: PSM 7 = single text line (better than PSM 6 for
    # a single timestamp string).  Whitelist restricted to digits +
    # common date/time separators.
    custom_cfg = r"--oem 3 --psm 7 -c tessedit_char_whitelist=0123456789-/.: "
    raw = pytesseract.image_to_string(processed, config=custom_cfg).strip()

    match = _TS_PATTERN.search(raw)
    if match:
        try:
            parsed = datetime(
                int(match.group(1)), int(match.group(2)), int(match.group(3)),
                int(match.group(4)), int(match.group(5)), int(match.group(6)))
            return raw, parsed
        except ValueError:
            pass

    return raw, None


# ---------------------------------------------------------------------------
# Main extraction
# ---------------------------------------------------------------------------

def extract_timestamps(video_path: Path,
                       output_dir: Path,
                       ocr_region: Optional[dict] = None,
                       roi_w: int = 600,
                       roi_h: int = 400,
                       progress_callback=None,
                       ) -> Path:
    """OCR every frame in *video_path* and write ``timestamp_data.csv``.

    Parameters
    ----------
    video_path : Path
        Merged, uncropped video.
    output_dir : Path
        Session output directory (CSV goes into ``data/``).
    ocr_region : dict, optional
        Explicit ``{"x0", "y0", "x1", "y1"}`` pixel region for OCR, as saved
        by Step 1.  When provided, *roi_w* / *roi_h* are ignored.
    roi_w, roi_h : int
        Fallback: width and height of a bottom-right crop when no *ocr_region*
        is supplied.
    progress_callback : callable, optional
        ``(current_frame, total_frames)`` for progress reporting.

    Returns
    -------
    Path
        Path to the written ``timestamp_data.csv``.
    """
    if not _HAS_TESSERACT:
        raise RuntimeError(
            "Tesseract OCR is required for timestamp extraction.\n"
            "  Python wrapper:  pip install pytesseract\n"
            "  OCR engine:      conda install tesseract -c conda-forge\n"
            "Both must be installed. See also: "
            "https://github.com/tesseract-ocr/tesseract")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise IOError(f"Could not open video: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = _probe_fps(video_path)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    logger.info(
        f"Timestamp extraction: {video_path.name} "
        f"({total_frames} frames, {width}x{height}, {fps:.2f} fps)")
    if ocr_region:
        logger.info(
            f"  OCR ROI: explicit region "
            f"({ocr_region['x0']},{ocr_region['y0']}) – "
            f"({ocr_region['x1']},{ocr_region['y1']})")
    else:
        logger.info(f"  OCR ROI: bottom-right {roi_w}x{roi_h} px (fallback)")

    data_dir = output_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    csv_path = data_dir / "timestamp_data.csv"

    parsed_count = 0
    failed_count = 0

    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow([
            "frame_idx", "ocr_raw", "timestamp_parsed", "parse_ok",
        ])

        frame_idx = 0
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                break

            raw_text, parsed_dt = _ocr_timestamp(
                frame, ocr_region=ocr_region, roi_w=roi_w, roi_h=roi_h)

            if parsed_dt is not None:
                ts_str = parsed_dt.strftime("%Y-%m-%d %H:%M:%S")
                parse_ok = 1
                parsed_count += 1
            else:
                ts_str = ""
                parse_ok = 0
                failed_count += 1

            writer.writerow([frame_idx, raw_text or "", ts_str, parse_ok])
            frame_idx += 1

            if progress_callback and frame_idx % 200 == 0:
                progress_callback(frame_idx, total_frames)

    cap.release()

    if progress_callback:
        progress_callback(frame_idx, total_frames)

    logger.info(
        f"Timestamp extraction complete: {parsed_count} parsed, "
        f"{failed_count} failed out of {frame_idx} frames")

    return csv_path


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def validate_timestamps(csv_path: Path,
                        output_dir: Path,
                        fps: float,
                        num_chunks: int,
                        chunk_frame_counts: List[int],
                        max_drift_sec: float = 2.0,
                        ) -> Path:
    """Analyse ``timestamp_data.csv`` and write ``video_metadata.json``.

    Checks performed
    ----------------
    1. **Parse rate** — fraction of frames where OCR succeeded.
    2. **Monotonicity** — timestamps should never go backwards.
    3. **Duplicate detection** — consecutive identical timestamps are fine
       (sub-second frames), but a long run may indicate a freeze.
    4. **Gap / frame-drop detection** — timestamp jumps > 1 s that are
       inconsistent with the expected inter-frame interval.
    5. **Duration alignment** — total timestamp span vs expected
       ``total_frames / fps``.
    6. **FPS consistency** — measured FPS from timestamps vs reported FPS.

    Parameters
    ----------
    csv_path : Path
        Path to ``timestamp_data.csv`` from :func:`extract_timestamps`.
    output_dir : Path
        Session output directory (metadata goes into ``data/``).
    fps : float
        Reported FPS of the merged video.
    num_chunks : int
        Number of original source video chunks.
    chunk_frame_counts : list of int
        Frame count of each source chunk (in order).
    max_drift_sec : float
        Maximum acceptable drift between timestamp duration and
        expected duration before flagging a warning.

    Returns
    -------
    Path
        Path to the written ``video_metadata.json``.
    """
    import pandas as pd

    df = pd.read_csv(csv_path)
    total_frames = len(df)

    # --- Basic stats ---
    parsed_mask = df["parse_ok"] == 1
    parse_rate = parsed_mask.sum() / max(total_frames, 1)

    # Parse timestamp column into datetime for valid rows
    ts_series = pd.to_datetime(
        df.loc[parsed_mask, "timestamp_parsed"],
        format="%Y-%m-%d %H:%M:%S",
        errors="coerce")

    # --- 1. Monotonicity check ---
    reversals: List[Dict] = []
    if len(ts_series) > 1:
        diffs = ts_series.diff()
        neg_mask = diffs < pd.Timedelta(0)
        for idx in ts_series.index[neg_mask]:
            frame_idx = int(df.loc[idx, "frame_idx"])
            reversals.append({
                "frame_idx": frame_idx,
                "timestamp": str(df.loc[idx, "timestamp_parsed"]),
                "prev_timestamp": str(df.loc[idx - 1, "timestamp_parsed"]),
                "delta_sec": diffs.loc[idx].total_seconds(),
            })

    # --- 2. Duplicate / freeze detection ---
    # Consecutive frames with identical timestamps are normal (sub-second).
    # Flag runs longer than 2x the expected frames-per-second.
    freezes: List[Dict] = []
    if len(ts_series) > 1:
        valid_df = df.loc[parsed_mask].copy()
        valid_df["_ts"] = ts_series
        run_start = 0
        for i in range(1, len(valid_df)):
            if valid_df.iloc[i]["_ts"] == valid_df.iloc[run_start]["_ts"]:
                continue
            run_len = i - run_start
            if run_len > fps * 2:
                freezes.append({
                    "start_frame": int(valid_df.iloc[run_start]["frame_idx"]),
                    "end_frame": int(valid_df.iloc[i - 1]["frame_idx"]),
                    "duration_frames": run_len,
                    "timestamp": str(valid_df.iloc[run_start]["_ts"]),
                })
            run_start = i
        # Check final run
        run_len = len(valid_df) - run_start
        if run_len > fps * 2:
            freezes.append({
                "start_frame": int(valid_df.iloc[run_start]["frame_idx"]),
                "end_frame": int(valid_df.iloc[-1]["frame_idx"]),
                "duration_frames": run_len,
                "timestamp": str(valid_df.iloc[run_start]["_ts"]),
            })

    # --- 3. Gap / frame-drop detection ---
    # A "gap" is where the timestamp jumps by more than expected.
    # Expected seconds per frame = 1/fps.  We flag jumps > 1.5 seconds
    # (generous threshold since timestamps are integer seconds).
    gaps: List[Dict] = []
    if len(ts_series) > 1:
        valid_df2 = df.loc[parsed_mask].copy()
        valid_df2["_ts"] = ts_series
        time_diffs = valid_df2["_ts"].diff()
        frame_diffs = valid_df2["frame_idx"].diff()

        for i in range(1, len(valid_df2)):
            td = time_diffs.iloc[i]
            fd = frame_diffs.iloc[i]
            if td is pd.NaT or fd == 0:
                continue
            secs = td.total_seconds()
            expected_secs = fd / fps
            # Flag if timestamp jumped >1.5s more than expected
            if secs - expected_secs > 1.5:
                gaps.append({
                    "frame_idx": int(valid_df2.iloc[i]["frame_idx"]),
                    "prev_frame_idx": int(valid_df2.iloc[i - 1]["frame_idx"]),
                    "timestamp": str(valid_df2.iloc[i]["_ts"]),
                    "prev_timestamp": str(valid_df2.iloc[i - 1]["_ts"]),
                    "jump_sec": round(secs, 3),
                    "expected_sec": round(expected_secs, 3),
                })

    # --- 4. Duration alignment ---
    expected_duration_sec = total_frames / fps if fps > 0 else 0.0
    if len(ts_series) >= 2:
        first_ts = ts_series.iloc[0]
        last_ts = ts_series.iloc[-1]
        timestamp_duration_sec = (last_ts - first_ts).total_seconds()
    else:
        timestamp_duration_sec = None
        first_ts = None
        last_ts = None

    if timestamp_duration_sec is not None:
        duration_drift_sec = abs(timestamp_duration_sec - expected_duration_sec)
    else:
        duration_drift_sec = None

    # --- 5. FPS consistency ---
    if timestamp_duration_sec and timestamp_duration_sec > 0:
        measured_fps = (parsed_mask.sum() - 1) / timestamp_duration_sec
    else:
        measured_fps = None

    # --- Build metadata ---
    validation_passed = True
    warnings: List[str] = []

    if parse_rate < 0.90:
        warnings.append(
            f"Low OCR parse rate: {parse_rate:.1%} "
            f"({parsed_mask.sum()}/{total_frames} frames)")
        validation_passed = False

    if reversals:
        warnings.append(
            f"Timestamp reversals detected: {len(reversals)} occurrence(s)")
        validation_passed = False

    if gaps:
        warnings.append(
            f"Potential frame drops / gaps: {len(gaps)} occurrence(s)")
        validation_passed = False

    if freezes:
        warnings.append(
            f"Timestamp freezes (possible stuck frames): "
            f"{len(freezes)} occurrence(s)")

    if duration_drift_sec is not None and duration_drift_sec > max_drift_sec:
        warnings.append(
            f"Duration drift: {duration_drift_sec:.1f}s "
            f"(timestamp span {timestamp_duration_sec:.1f}s "
            f"vs expected {expected_duration_sec:.1f}s)")
        validation_passed = False

    if measured_fps is not None and fps > 0:
        fps_diff = abs(measured_fps - fps)
        if fps_diff > 1.0:
            warnings.append(
                f"FPS mismatch: measured {measured_fps:.2f} vs "
                f"reported {fps:.2f}")

    # Log warnings
    if warnings:
        for w in warnings:
            logger.warning(f"Timestamp validation: {w}")
    else:
        logger.info("Timestamp validation: all checks passed")

    metadata = {
        "video_info": {
            "total_frames": total_frames,
            "reported_fps": round(fps, 4),
            "measured_fps": round(measured_fps, 4) if measured_fps else None,
            "expected_duration_sec": round(expected_duration_sec, 3),
            "timestamp_duration_sec": (
                round(timestamp_duration_sec, 3)
                if timestamp_duration_sec is not None else None),
            "first_timestamp": (
                first_ts.strftime("%Y-%m-%d %H:%M:%S")
                if first_ts is not None else None),
            "last_timestamp": (
                last_ts.strftime("%Y-%m-%d %H:%M:%S")
                if last_ts is not None else None),
        },
        "source_chunks": {
            "num_chunks": num_chunks,
            "chunk_frame_counts": chunk_frame_counts,
            "total_source_frames": sum(chunk_frame_counts),
        },
        "ocr_stats": {
            "parse_rate": round(parse_rate, 4),
            "parsed_frames": int(parsed_mask.sum()),
            "failed_frames": int(total_frames - parsed_mask.sum()),
        },
        "validation": {
            "passed": validation_passed,
            "max_drift_sec": max_drift_sec,
            "duration_drift_sec": (
                round(duration_drift_sec, 3)
                if duration_drift_sec is not None else None),
            "warnings": warnings,
            "reversals": reversals,
            "gaps": gaps,
            "freezes": freezes,
        },
    }

    meta_path = output_dir / "data" / "video_metadata.json"
    with open(meta_path, "w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2)

    logger.info(f"Video metadata written to {meta_path.name}")
    return meta_path


# ---------------------------------------------------------------------------
# Combined convenience function (called from step02)
# ---------------------------------------------------------------------------

def run_timestamp_check(video_path: Path,
                        output_dir: Path,
                        fps: float,
                        num_chunks: int,
                        chunk_frame_counts: List[int],
                        cfg: dict,
                        ocr_region: Optional[dict] = None,
                        progress_callback=None,
                        ) -> Tuple[Path, Path]:
    """Extract timestamps and validate — single entry point for Step 2.

    Parameters
    ----------
    video_path : Path
        Merged, uncropped video.
    output_dir : Path
        Session output directory.
    fps : float
        Reported video FPS.
    num_chunks : int
        Number of original source video chunks.
    chunk_frame_counts : list of int
        Per-chunk frame counts.
    cfg : dict
        Pipeline config (uses ``timestamp_validation`` section).
    ocr_region : dict, optional
        Explicit ``{"x0", "y0", "x1", "y1"}`` from ``analysis_config.json``.
        When provided, config fallback roi_width_px/roi_height_px are ignored.
    progress_callback : callable, optional
        ``(current, total)`` for progress bars.

    Returns
    -------
    csv_path, meta_path : (Path, Path)
        Paths to timestamp_data.csv and video_metadata.json.
    """
    ts_cfg = cfg.get("timestamp_validation", {})
    roi_w = ts_cfg.get("roi_width_px", 600)
    roi_h = ts_cfg.get("roi_height_px", 400)
    max_drift = ts_cfg.get("max_drift_sec", 2.0)

    csv_path = extract_timestamps(
        video_path, output_dir,
        ocr_region=ocr_region,
        roi_w=roi_w, roi_h=roi_h,
        progress_callback=progress_callback)

    meta_path = validate_timestamps(
        csv_path, output_dir,
        fps=fps,
        num_chunks=num_chunks,
        chunk_frame_counts=chunk_frame_counts,
        max_drift_sec=max_drift)

    return csv_path, meta_path
