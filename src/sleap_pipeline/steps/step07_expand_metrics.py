"""Step 7: expand corrected tracks to the full timeline, then compute metrics.

Split out of Step 5 so that manual correction sits between the two. Step 5 does
the algorithmic quality work -- stitching fragments into consistent animals and
interpolating short gaps -- and leaves the result on the motion-shortened
timeline. The correction editor also works on that timeline, so a reviewer sees
the same frames and the same identities the data actually has. Only once the
tracks are as good as they are going to get does this step expand them back to
the original timeline and derive metrics.

Doing it the other way round meant expanding, then correcting, then expanding
again -- and every metric CSV in between described tracks nobody had fixed yet.

Inputs
------
``data/stitched_shortened_tracks.slp``  from Step 5, possibly re-written by
                                        the correction step
``data/frame_remap.json``               shortened -> original frame mapping
``data/analysis_config.json``           zones, FPS, crop region

Outputs
-------
``data/full_length_tracks.slp`` and the metric CSVs.
"""

import logging
from pathlib import Path
from typing import List, Optional

from sleap_pipeline.io_utils import load_slp

# Phase B and C live in the stitch module still, because they are written
# against its helpers; importing them keeps one implementation rather than a
# copy that can drift.
from sleap_pipeline.steps.step05_stitch_merge import (
    _compute_metrics, _find_video, _reconstruct,
)


def _load_stitched(output_dir: Path):
    """Read Step 5's output back, with the names and skeleton it saved."""
    slp_path = output_dir / "data" / "stitched_shortened_tracks.slp"
    if not slp_path.exists():
        raise FileNotFoundError(
            f"{slp_path.name} not found. Run Step 5 (stitch + interpolate) "
            f"before expanding to the full timeline.")

    from sleap_pipeline.io_utils import load_slp_to_array

    tracks, node_names, track_names = load_slp_to_array(slp_path)
    labels = load_slp(slp_path)
    skeleton = labels.skeletons[0] if labels.skeletons else None
    return tracks, node_names, skeleton, track_names


def run(output_dir: Path, cfg: dict, state=None) -> None:
    """Expand shortened tracks to the original timeline and compute metrics."""
    shortened_tracks, node_names, skeleton, track_names = _load_stitched(output_dir)
    logging.info(
        f"Loaded stitched tracks: {shortened_tracks.shape[0]} shortened "
        f"frames, {shortened_tracks.shape[1]} animal(s)")

    video_path = _find_video(output_dir)

    full_tracks = _reconstruct(
        shortened_tracks, output_dir, cfg,
        node_names, skeleton, track_names, video_path)
    logging.info("Expansion complete -> full_length_tracks.slp")

    _compute_metrics(full_tracks, node_names, output_dir, cfg)
    logging.info("Step 7 complete: expansion + metrics done")
