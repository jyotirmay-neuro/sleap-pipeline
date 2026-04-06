"""Step 10: Labelled video generation with skeleton overlays."""

import logging
from pathlib import Path
from typing import List, Optional

import numpy as np

from sleap_pipeline.coord_transform import CoordTransform
from sleap_pipeline.video_renderer import LabelledVideoRenderer


def run(tracks: np.ndarray, node_names: List[str],
        video_path: Path, output_dir: Path, cfg: dict,
        transform: CoordTransform, fps: float,
        suffix: str = "", generate_full: bool = False,
        full_tracks: Optional[np.ndarray] = None,
        full_video: Optional[Path] = None) -> List[Path]:
    """Generate labelled video(s) with skeleton overlays.

    Parameters
    ----------
    tracks : ndarray
        Shortened tracks from Step 6.
    node_names : list of str
    video_path : Path
        Motion-shortened video.
    output_dir : Path
    cfg : dict
    transform : CoordTransform
    fps : float
    suffix : str
        Optional suffix (e.g. "_corrected").
    generate_full : bool
        Whether to also generate a full-length labelled video.
    full_tracks : ndarray, optional
        Full-length tracks from Step 7 (needed if generate_full=True).
    full_video : Path, optional
        Full merged video (needed if generate_full=True).

    Returns
    -------
    list of Path
        Paths to generated video files.
    """
    videos_dir = output_dir / "videos"
    videos_dir.mkdir(parents=True, exist_ok=True)
    outputs = []

    # Shortened labelled video (always generated)
    short_out = videos_dir / f"labelled_shortened{suffix}.mp4"
    if short_out.exists() and short_out.stat().st_size > 10_000:
        logging.info(f"Labelled video exists: {short_out.name} — skipping")
    else:
        logging.info("Generating shortened labelled video...")
        renderer = LabelledVideoRenderer(
            video_path, short_out, tracks, node_names,
            cfg, transform, fps)
        renderer.render()
    outputs.append(short_out)

    # Full-length labelled video (optional, very slow for long recordings)
    if generate_full and full_tracks is not None and full_video is not None:
        full_out = videos_dir / f"labelled_full{suffix}.mp4"
        if full_out.exists() and full_out.stat().st_size > 10_000:
            logging.info(f"Full labelled video exists: {full_out.name} — skipping")
        else:
            logging.info("Generating full-length labelled video...")
            renderer = LabelledVideoRenderer(
                full_video, full_out, full_tracks, node_names,
                cfg, transform, fps)
            renderer.render()
        outputs.append(full_out)

    logging.info(f"Step 10 complete: {len(outputs)} video(s)")
    return outputs
