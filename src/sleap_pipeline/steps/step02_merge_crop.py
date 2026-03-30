"""Step 2: Merge raw video chunks and crop to the ROI region.

Discovers all video chunks across numbered subdirectories, concatenates them
with FFmpeg, optionally crops to the user-defined crop region from Step 1.
"""

import logging
import subprocess
from pathlib import Path
from typing import Dict, List, Optional

from sleap_pipeline.utils import FFMPEG_EXE, collect_ordered_files, count_video_frames


def run(video_folder: Path, output_dir: Path, cfg: dict,
        crop_region: Optional[dict] = None,
        video_suffix: str = ".mp4") -> Path:
    """Merge and crop raw video chunks into a single video.

    Parameters
    ----------
    video_folder : Path
        Root folder containing numbered subdirectories with video chunks.
    output_dir : Path
        Session output directory.
    cfg : dict
        Pipeline config (uses ``crop_merge`` and ``video_merge`` sections).
    crop_region : dict, optional
        ``{"x0", "y0", "x1", "y1"}`` from Step 1. If None, no crop applied.
    video_suffix : str
        File extension to look for (default ".mp4").

    Returns
    -------
    Path
        Path to the merged (and optionally cropped) video.
    """
    merged_path = output_dir / "videos" / "merged_cropped.mp4"
    merged_path.parent.mkdir(parents=True, exist_ok=True)

    merge_cfg = cfg.get("crop_merge", {})
    vm_cfg = cfg.get("video_merge", {})
    min_size = vm_cfg.get("min_size_bytes", 1_000_000)

    # Resume check
    if merged_path.exists() and merged_path.stat().st_size > min_size:
        logging.info(f"Merged video exists: {merged_path.name} — skipping.")
        return merged_path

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

    logging.info(f"Step 2: merging {len(video_files)} video chunk(s)")

    # Build FFmpeg concat list
    concat_list = output_dir / "videos" / "_ffmpeg_concat_list.txt"
    with open(concat_list, "w", encoding="utf-8") as fh:
        for vp in video_files:
            fh.write(f"file '{vp.as_posix()}'\n")

    # Build filter string
    vf_filters = []
    if crop_region:
        w = crop_region["x1"] - crop_region["x0"]
        h = crop_region["y1"] - crop_region["y0"]
        x, y = crop_region["x0"], crop_region["y0"]
        vf_filters.append(f"crop={w}:{h}:{x}:{y}")

    # Attempt 1: single-pass concat + crop + encode
    codec = merge_cfg.get("output_codec", "libx264")
    crf = str(merge_cfg.get("output_crf", 18))
    strip_audio = merge_cfg.get("strip_audio", True)

    cmd = [
        FFMPEG_EXE, "-y",
        "-f", "concat", "-safe", "0",
        "-i", str(concat_list),
    ]
    if vf_filters:
        cmd += ["-vf", ",".join(vf_filters)]
    cmd += ["-c:v", codec, "-crf", crf, "-preset", "fast"]
    if strip_audio:
        cmd += ["-an"]
    cmd += ["-loglevel", "warning", str(merged_path)]

    log_file = output_dir / "logs" / "step02_ffmpeg.log"
    log_file.parent.mkdir(parents=True, exist_ok=True)

    logging.info(f"FFmpeg: {' '.join(cmd)}")
    with open(log_file, "w") as lf:
        result = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, text=True)

    if result.returncode != 0:
        raise RuntimeError(
            f"FFmpeg merge+crop failed (rc={result.returncode}). "
            f"See {log_file}")

    # Validate
    out_frames = count_video_frames(merged_path)
    src_frames = sum(count_video_frames(p) for p in video_files)
    if out_frames == 0:
        raise RuntimeError(f"Merged video has 0 frames: {merged_path}")

    ratio = out_frames / max(src_frames, 1)
    if ratio < 0.90:
        logging.warning(
            f"Frame count mismatch: expected ~{src_frames}, got {out_frames} "
            f"({ratio:.1%})")
    else:
        logging.info(
            f"Merge+crop OK: {out_frames} frames "
            f"(expected ~{src_frames}, ratio {ratio:.1%})")

    # Clean up concat list
    concat_list.unlink(missing_ok=True)

    logging.info(f"Step 2 complete -> {merged_path.name}")
    return merged_path
