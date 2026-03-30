"""Step 3: Motion detection and chunking via argos capture.

Calls ``argos.capture`` as a subprocess on the merged+cropped video to produce
motion-shortened video chunks and per-chunk CSV frame remap files.
"""

import logging
import subprocess
import sys
from pathlib import Path
from typing import List, Tuple

from sleap_pipeline.frame_remap import FrameRemap
from sleap_pipeline.utils import natural_sort_key


def run(merged_video: Path, output_dir: Path, cfg: dict
        ) -> Tuple[List[Path], FrameRemap]:
    """Run argos capture for motion-based frame selection and chunking.

    Parameters
    ----------
    merged_video : Path
        Path to the merged+cropped video from Step 2.
    output_dir : Path
        Session output directory.
    cfg : dict
        Pipeline config (uses ``motion_detection`` section).

    Returns
    -------
    chunk_videos : list of Path
        Paths to the motion-shortened video chunks.
    frame_remap : FrameRemap
        Mapping between shortened and original frames.
    """
    mc = cfg.get("motion_detection", {})
    videos_dir = output_dir / "videos"
    videos_dir.mkdir(parents=True, exist_ok=True)

    output_stem = videos_dir / "motion_shortened"
    output_video = output_stem.with_suffix(".avi")

    # Check if argos is available
    if not _argos_available():
        logging.warning(
            "argos is not installed. Skipping motion detection — "
            "using full video as single chunk with identity remap.")
        return _passthrough(merged_video, output_dir)

    # Check for existing output
    existing_chunks = _find_chunks(videos_dir, "motion_shortened")
    existing_csvs = _find_csvs(videos_dir, "motion_shortened")
    if existing_chunks and existing_csvs:
        logging.info(
            f"Motion detection output exists: {len(existing_chunks)} chunk(s) "
            f"— skipping.")
        remap = _build_remap(existing_csvs, merged_video, output_dir)
        return existing_chunks, remap

    # Build argos capture command
    cmd = [
        sys.executable, "-m", "argos.capture",
        "-i", str(merged_video),
        "-o", str(output_video),
        "--motion_based",
        "--roi", "0",
        "--max_frames", str(mc.get("max_frames_per_chunk", 50000)),
        "--kernel_width", str(mc.get("kernel_width", 21)),
        "--threshold", str(mc.get("threshold", 10)),
        "--min_area", str(mc.get("min_area", 100)),
        "--interactive", "0",
    ]

    fmt = mc.get("output_format", "MJPG")
    if fmt:
        cmd += ["--codec", fmt]

    log_file = output_dir / "logs" / "step03_argos_capture.log"
    log_file.parent.mkdir(parents=True, exist_ok=True)

    logging.info(f"Argos capture: {' '.join(cmd)}")

    with open(log_file, "w") as lf:
        result = subprocess.run(
            cmd, stdout=lf, stderr=subprocess.STDOUT, text=True)

    if result.returncode != 0:
        raise RuntimeError(
            f"argos capture failed (rc={result.returncode}). "
            f"See {log_file}")

    # Discover output chunks and CSVs
    chunk_videos = _find_chunks(videos_dir, "motion_shortened")
    csv_paths = _find_csvs(videos_dir, "motion_shortened")

    if not chunk_videos:
        raise RuntimeError(
            "argos capture produced no output video chunks. "
            f"See {log_file}")

    if not csv_paths:
        logging.warning(
            "No frame remap CSVs found from argos capture. "
            "Using identity remap.")
        return _passthrough(merged_video, output_dir)

    remap = _build_remap(csv_paths, merged_video, output_dir)

    logging.info(
        f"Step 3 complete: {len(chunk_videos)} chunk(s), "
        f"{remap.n_shortened_frames} motion frames")
    return chunk_videos, remap


def _passthrough(merged_video: Path, output_dir: Path
                 ) -> Tuple[List[Path], FrameRemap]:
    """Fallback: treat the full video as a single chunk with identity remap."""
    from sleap_pipeline.utils import count_video_frames
    n = count_video_frames(merged_video)
    remap = FrameRemap.identity(n)
    remap_path = output_dir / "data" / "frame_remap.json"
    remap.save(remap_path)
    return [merged_video], remap


def _build_remap(csv_paths: List[Path], merged_video: Path,
                 output_dir: Path) -> FrameRemap:
    from sleap_pipeline.utils import count_video_frames
    total = count_video_frames(merged_video)
    remap = FrameRemap.from_argos_csvs(csv_paths, total)
    remap_path = output_dir / "data" / "frame_remap.json"
    remap.save(remap_path)
    return remap


def _argos_available() -> bool:
    try:
        import argos  # noqa: F401
        return True
    except ImportError:
        return False


def _find_chunks(videos_dir: Path, stem: str) -> List[Path]:
    """Find motion-shortened video chunks sorted naturally."""
    patterns = [f"{stem}_*.avi", f"{stem}_*.mp4", f"{stem}.avi"]
    found = []
    for pat in patterns:
        found.extend(videos_dir.glob(pat))
    return sorted(set(found), key=lambda p: natural_sort_key(p.name))


def _find_csvs(videos_dir: Path, stem: str) -> List[Path]:
    """Find argos frame remap CSVs sorted naturally."""
    patterns = [f"{stem}_*.csv", f"{stem}*.avi.csv", f"{stem}*.mp4.csv"]
    found = []
    for pat in patterns:
        found.extend(videos_dir.glob(pat))
    # Also check data dir
    data_dir = videos_dir.parent / "data"
    if data_dir.exists():
        for pat in patterns:
            found.extend(data_dir.glob(pat))
    return sorted(set(found), key=lambda p: natural_sort_key(p.name))
