"""Step 3: Motion detection and chunking.

Uses the integrated motion detection module (derived from Argos) to produce
motion-shortened video chunks and per-chunk CSV frame remap files.

The motion detection algorithm keeps only frames where significant movement
is detected between consecutive frames, typically reducing video length by
60-80% while retaining all behaviourally relevant frames.
"""

import logging
from pathlib import Path
from typing import List, Tuple

from sleap_pipeline.argos.motion_detect import run_motion_detection
from sleap_pipeline.frame_remap import FrameRemap
from sleap_pipeline.utils import natural_sort_key


def run(merged_video: Path, output_dir: Path, cfg: dict
        ) -> Tuple[List[Path], FrameRemap]:
    """Run motion-based frame selection and chunking.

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
    videos_dir = output_dir / "videos"
    videos_dir.mkdir(parents=True, exist_ok=True)

    # Check for existing output (resume logic)
    existing_chunks = _find_chunks(videos_dir, "motion_shortened")
    existing_csvs = _find_csvs(videos_dir, "motion_shortened")
    if existing_chunks and existing_csvs:
        logging.info(
            f"Motion detection output exists: {len(existing_chunks)} chunk(s) "
            f"-- skipping.")
        remap = _build_remap(existing_csvs, merged_video, output_dir)
        return existing_chunks, remap

    # Log whether Cython acceleration is available
    from sleap_pipeline.argos import _HAS_CYTHON
    if _HAS_CYTHON:
        logging.info("Motion detection: using Cython-accelerated backend")
    else:
        logging.info(
            "Motion detection: using pure-Python backend "
            "(run 'python -m sleap_pipeline.argos.build_ext' to enable "
            "Cython acceleration for ~3-5x speedup)")

    # Run motion detection
    chunk_videos, csv_paths = run_motion_detection(
        merged_video, output_dir, cfg)

    if not chunk_videos:
        logging.warning(
            "Motion detection produced no output chunks. "
            "Falling back to full video as single chunk.")
        return _passthrough(merged_video, output_dir)

    if not csv_paths:
        logging.warning(
            "No frame remap CSVs produced. Using identity remap.")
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
