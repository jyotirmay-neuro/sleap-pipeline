"""Step 2: Merge raw video chunks, validate timestamps, then crop to ROI.

Phase 1 — FFmpeg concatenation of all video chunks (uncropped).
Phase 2 — OCR every frame's embedded timestamp (bottom-right corner,
          ``yyyy-mm-dd hh:mm:ss``), write ``timestamp_data.csv`` and
          ``video_metadata.json`` with integrity checks.
Phase 3 — FFmpeg crop to the user-defined ROI from Step 1.

The uncropped merge is kept so that timestamps (which sit outside the
arena crop region) can be read before cropping removes them.
"""

import logging
import subprocess
from pathlib import Path
from typing import Dict, List, Optional

from sleap_pipeline.utils import FFMPEG_EXE, collect_ordered_files, count_video_frames


# ── Phase 1: Merge ─────────────────────────────────────────────────────────

def _merge_chunks(video_files: List[Path],
                  output_dir: Path,
                  cfg: dict) -> Path:
    """Concatenate video chunks into a single uncropped video.

    Returns the path to ``videos/merged.mp4``.
    """
    merged_path = output_dir / "videos" / "merged.mp4"
    merged_path.parent.mkdir(parents=True, exist_ok=True)

    vm_cfg = cfg.get("video_merge", {})
    min_size = vm_cfg.get("min_size_bytes", 1_000_000)

    # Resume check
    if merged_path.exists() and merged_path.stat().st_size > min_size:
        logging.info(f"Uncropped merge exists: {merged_path.name} — skipping.")
        return merged_path

    logging.info(f"Phase 1: merging {len(video_files)} chunk(s) (no crop)")

    concat_list = output_dir / "videos" / "_ffmpeg_concat_list.txt"
    with open(concat_list, "w", encoding="utf-8") as fh:
        for vp in video_files:
            fh.write(f"file '{vp.as_posix()}'\n")

    merge_cfg = cfg.get("crop_merge", {})
    codec = merge_cfg.get("output_codec", "libx264")
    crf = str(merge_cfg.get("output_crf", 18))
    strip_audio = merge_cfg.get("strip_audio", True)

    cmd = [
        FFMPEG_EXE, "-y",
        "-f", "concat", "-safe", "0",
        "-i", str(concat_list),
        "-c:v", codec, "-crf", crf, "-preset", "fast",
    ]
    if strip_audio:
        cmd += ["-an"]
    cmd += ["-loglevel", "warning", str(merged_path)]

    log_file = output_dir / "logs" / "step02_ffmpeg_merge.log"
    log_file.parent.mkdir(parents=True, exist_ok=True)

    logging.info(f"FFmpeg merge: {' '.join(cmd)}")
    with open(log_file, "w") as lf:
        result = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT,
                                text=True)

    if result.returncode != 0:
        raise RuntimeError(
            f"FFmpeg merge failed (rc={result.returncode}). "
            f"See {log_file}")

    concat_list.unlink(missing_ok=True)

    out_frames = count_video_frames(merged_path)
    if out_frames == 0:
        raise RuntimeError(f"Merged video has 0 frames: {merged_path}")

    logging.info(f"Phase 1 complete: {merged_path.name} ({out_frames} frames)")
    return merged_path


# ── FPS detection + experiment cross-check ───────────────────────────────

def _detect_and_check_fps(merged_path: Path, cfg: dict) -> float:
    """Read FPS from merged video and warn on experiment mismatch.

    Returns detected FPS (falls back to ``tracking.fps_fallback`` if
    the video reports an unusable value).
    """
    import cv2
    cap = cv2.VideoCapture(str(merged_path))
    detected = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    fallback = cfg.get("tracking", {}).get("fps_fallback", 30.0)
    if not detected or detected <= 0:
        logging.warning(
            f"Step 2: could not read FPS from {merged_path.name}; "
            f"using fallback {fallback} fps.")
        detected = fallback

    exp_cfg = cfg.get("experiment", {})
    expected = exp_cfg.get("expected_fps")
    tolerance = exp_cfg.get("fps_tolerance", 0.5)

    if expected is not None and abs(detected - expected) > tolerance:
        logging.warning(
            f"Step 2: detected FPS {detected:.3f} differs from experiment "
            f"expected_fps {expected} (tolerance ±{tolerance}). "
            "Processing continues — verify experiment.yaml if unexpected.")

    logging.info(f"Step 2: detected FPS = {detected:.3f}")
    return detected


# ── Phase 2: Timestamp extraction + validation ────────────────────────────

def _run_timestamp_check(merged_path: Path,
                         video_files: List[Path],
                         output_dir: Path,
                         cfg: dict,
                         ocr_region: Optional[dict] = None) -> None:
    """OCR timestamps from the uncropped merge and validate integrity.

    Skipped (with a warning) if pytesseract / Tesseract is not installed.

    Parameters
    ----------
    ocr_region : dict, optional
        ``{"x0", "y0", "x1", "y1"}`` drawn in Step 1.  Required when
        ``timestamp_validation.enabled`` is True — an error is raised if
        it is absent and no fallback region was configured.
    """
    ts_cfg = cfg.get("timestamp_validation", {})
    if not ts_cfg.get("enabled", True):
        logging.info("Phase 2: timestamp validation disabled in config — skipping.")
        return

    if ocr_region is None:
        logging.warning(
            "Phase 2: OCR enabled but no OCR region was marked in Step 1. "
            "Falling back to bottom-right %dx%d px crop.",
            ts_cfg.get("roi_width_px", 600),
            ts_cfg.get("roi_height_px", 400))

    # Check for existing output (resume)
    csv_path = output_dir / "data" / "timestamp_data.csv"
    meta_path = output_dir / "data" / "video_metadata.json"
    if csv_path.exists() and meta_path.exists():
        logging.info(
            "Phase 2: timestamp data already exists — skipping extraction.")
        return

    try:
        from sleap_pipeline.timestamp_check import run_timestamp_check, _HAS_TESSERACT
    except ImportError:
        logging.warning(
            "Phase 2: could not import timestamp_check module — skipping.")
        return

    if not _HAS_TESSERACT:
        logging.warning(
            "Phase 2: Tesseract OCR not available — skipping timestamp "
            "validation. To enable, install both:\n"
            "  pip install pytesseract\n"
            "  conda install tesseract -c conda-forge")
        return

    import cv2
    cap = cv2.VideoCapture(str(merged_path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    if fps <= 0:
        fps = cfg.get("tracking", {}).get("fps_fallback", 30.0)

    chunk_frame_counts = [count_video_frames(p) for p in video_files]

    try:
        from tqdm import tqdm
        pbar = tqdm(total=0, desc="Timestamp OCR", unit="frame")

        def _progress(current, total):
            if pbar.total == 0:
                pbar.total = total
                pbar.refresh()
            pbar.n = current
            pbar.refresh()
    except ImportError:
        pbar = None
        _progress = None

    logging.info("Phase 2: extracting timestamps via OCR")
    run_timestamp_check(
        video_path=merged_path,
        output_dir=output_dir,
        fps=fps,
        num_chunks=len(video_files),
        chunk_frame_counts=chunk_frame_counts,
        cfg=cfg,
        ocr_region=ocr_region,
        progress_callback=_progress)

    if pbar is not None:
        pbar.close()


# ── Phase 3: Crop ─────────────────────────────────────────────────────────

def _crop_video(merged_path: Path,
                output_dir: Path,
                cfg: dict,
                crop_region: Optional[dict]) -> Path:
    """Crop the merged video to the arena ROI.

    If no *crop_region* is provided, the uncropped merge is simply
    returned (no second pass needed).  Returns path to
    ``videos/merged_cropped.mp4``.
    """
    if not crop_region:
        logging.info("Phase 3: no crop region defined — using uncropped merge.")
        return merged_path

    cropped_path = output_dir / "videos" / "merged_cropped.mp4"

    vm_cfg = cfg.get("video_merge", {})
    min_size = vm_cfg.get("min_size_bytes", 1_000_000)

    # Resume check
    if cropped_path.exists() and cropped_path.stat().st_size > min_size:
        logging.info(f"Cropped video exists: {cropped_path.name} — skipping.")
        return cropped_path

    w = crop_region["x1"] - crop_region["x0"]
    h = crop_region["y1"] - crop_region["y0"]
    x, y = crop_region["x0"], crop_region["y0"]
    vf = f"crop={w}:{h}:{x}:{y}"

    merge_cfg = cfg.get("crop_merge", {})
    codec = merge_cfg.get("output_codec", "libx264")
    crf = str(merge_cfg.get("output_crf", 18))
    strip_audio = merge_cfg.get("strip_audio", True)

    cmd = [
        FFMPEG_EXE, "-y",
        "-i", str(merged_path),
        "-vf", vf,
        "-c:v", codec, "-crf", crf, "-preset", "fast",
    ]
    if strip_audio:
        cmd += ["-an"]
    cmd += ["-loglevel", "warning", str(cropped_path)]

    log_file = output_dir / "logs" / "step02_ffmpeg_crop.log"
    log_file.parent.mkdir(parents=True, exist_ok=True)

    logging.info(f"Phase 3: cropping merged video — {vf}")
    logging.info(f"FFmpeg crop: {' '.join(cmd)}")
    with open(log_file, "w") as lf:
        result = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT,
                                text=True)

    if result.returncode != 0:
        raise RuntimeError(
            f"FFmpeg crop failed (rc={result.returncode}). "
            f"See {log_file}")

    out_frames = count_video_frames(cropped_path)
    src_frames = count_video_frames(merged_path)

    if out_frames == 0:
        raise RuntimeError(f"Cropped video has 0 frames: {cropped_path}")

    ratio = out_frames / max(src_frames, 1)
    if ratio < 0.95:
        logging.warning(
            f"Frame count drift after crop: {src_frames} → {out_frames} "
            f"({ratio:.1%})")
    else:
        logging.info(
            f"Phase 3 complete: {cropped_path.name} ({out_frames} frames)")

    return cropped_path


# ── Public entry point ────────────────────────────────────────────────────

def run(video_folder: Path, output_dir: Path, cfg: dict,
        crop_region: Optional[dict] = None,
        ocr_region: Optional[dict] = None,
        video_suffix: str = ".mp4") -> Path:
    """Merge, validate timestamps, and crop raw video chunks.

    Parameters
    ----------
    video_folder : Path
        Root folder containing numbered subdirectories with video chunks.
    output_dir : Path
        Session output directory.
    cfg : dict
        Pipeline config (uses ``crop_merge``, ``video_merge``, and
        ``timestamp_validation`` sections).
    crop_region : dict, optional
        ``{"x0", "y0", "x1", "y1"}`` arena crop from Step 1. If None, no crop.
    ocr_region : dict, optional
        ``{"x0", "y0", "x1", "y1"}`` timestamp OCR area from Step 1.
        Required when ``timestamp_validation.enabled`` is True; falls back
        to config ``roi_width_px``/``roi_height_px`` with a warning if absent.
    video_suffix : str
        File extension to look for (default ".mp4").

    Returns
    -------
    Path
        Path to the final video (cropped if crop_region given, else
        the uncropped merge).
    """
    # Collect video chunks
    video_files = collect_ordered_files(video_folder, video_suffix)
    if not video_files:
        # Fallback: try files directly in the folder
        video_files = sorted(
            [f for f in video_folder.iterdir()
             if f.is_file() and f.suffix.lower() == video_suffix],
            key=lambda p: p.name)

    if not video_files:
        raise RuntimeError(
            f"No {video_suffix} files found in {video_folder}")

    logging.info(f"Step 2: processing {len(video_files)} video chunk(s)")

    # Phase 1 — merge (no crop)
    merged_path = _merge_chunks(video_files, output_dir, cfg)

    # FPS detection + experiment cross-check
    _detect_and_check_fps(merged_path, cfg)

    # Phase 2 — timestamp extraction + validation
    _run_timestamp_check(merged_path, video_files, output_dir, cfg,
                         ocr_region=ocr_region)

    # Phase 3 — crop
    final_path = _crop_video(merged_path, output_dir, cfg, crop_region)

    logging.info(f"Step 2 complete -> {final_path.name}")
    return final_path
