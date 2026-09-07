"""Step 5: Stitch chunks and interpolate gaps, on the shortened timeline.

Phase A of what used to be a three-phase step. It stitches ``.predictions.slp``
chunks, harmonises track IDs at boundaries, links fragments globally and
interpolates short gaps, saving ``data/stitched_shortened_tracks.slp``.

It stops there, on the motion-shortened timeline. Expansion to the original
timeline and the metric CSVs are Step 7, with manual correction (Step 6) in
between: the correction editor works on the shortened timeline, so leaving the
tracks there means a reviewer sees the same frames and identities the data has.
Running the expansion first also produced metric CSVs describing tracks nobody
had corrected yet.

Phases B and C still live in this module, as ``_reconstruct`` and
``_compute_metrics``, because they are written against its helpers; Step 7
imports them rather than keeping a copy that could drift.
"""

import json
import logging
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from sleap_pipeline.frame_remap import FrameRemap
from sleap_pipeline.io_utils import (
    load_slp_to_array, numpy_to_labels, save_slp, save_csvs,
)
from sleap_pipeline.stitcher import ChunkMerger, GlobalStitcher, interpolate_gaps


# ── Phase A: Stitch ──────────────────────────────────────────────────────────

def _stitch(output_dir: Path, cfg: dict
            ) -> Tuple[np.ndarray, List[str], Optional[object], dict, dict, dict]:
    """Stitch all prediction chunks into a single shortened-video track array.

    Returns
    -------
    tracks : ndarray (n_short_frames, n_tracks, n_nodes, 2)
    node_names : list[str]
    skeleton : sleap_io.Skeleton or None
    merge_stats : dict
    stitch_stats : dict
    interp_stats : dict
    """
    pred_dir = output_dir / "sleap_predictions"
    slp_files = sorted(pred_dir.glob("*.predictions.slp"),
                       key=lambda p: p.stem)
    if not slp_files:
        raise RuntimeError(
            f"No .predictions.slp files found in {pred_dir}. "
            "Run Step 4 first.")

    max_animals = cfg["tracking"]["max_real_animals"]
    logging.info(f"Phase A: loading {len(slp_files)} prediction chunk(s)")

    chunk_arrays = []
    canonical_nodes = None
    skeleton = None

    for i, slp_path in enumerate(slp_files):
        data, nodes, labels = load_slp_to_array(
            slp_path, node_names_ref=canonical_nodes,
            max_animals=max_animals)
        if canonical_nodes is None:
            canonical_nodes = nodes
        if skeleton is None and labels.skeletons:
            skeleton = labels.skeletons[0]
        chunk_arrays.append({"data": data, "nodes": nodes})
        logging.info(
            f"  Chunk {i}: {data.shape[0]} frames, "
            f"{data.shape[1]} tracks, {data.shape[2]} nodes")

    merger = ChunkMerger(cfg, node_names_hint=canonical_nodes)
    merged, node_names, merge_stats = merger.merge_from_arrays(chunk_arrays)
    logging.info(f"  Merged: {merged.shape}")

    stitcher = GlobalStitcher(node_names, cfg)
    stitched, stitch_stats = stitcher.stitch(merged)
    logging.info(f"  Stitched: {stitched.shape}")

    max_interp = cfg["interpolation"]["max_interp_frames"]
    tracks, interp_stats = interpolate_gaps(stitched, max_interp)
    logging.info(f"  Interpolated gaps <= {max_interp} frames")

    return tracks, node_names, skeleton, merge_stats, stitch_stats, interp_stats


# ── Phase B: Reconstruct + gap-fill ─────────────────────────────────────────

def _gap_fill_tracks(tracks: np.ndarray) -> np.ndarray:
    """Forward- then backward-fill NaN positions across all tracks/nodes.

    Handles SLEAP non-detections so every frame has a position estimate,
    producing continuous time-series in metric CSVs and notebook plots.

    Parameters
    ----------
    tracks : ndarray, shape (F, T, N, 2)

    Returns
    -------
    filled : ndarray, same shape
    """
    filled = tracks.copy()
    F, T, N, _ = filled.shape

    for t in range(T):
        for n in range(N):
            x = filled[:, t, n, 0]
            y = filled[:, t, n, 1]

            # Forward-fill
            last_x, last_y = np.nan, np.nan
            for f in range(F):
                if not np.isnan(x[f]):
                    last_x, last_y = x[f], y[f]
                elif not np.isnan(last_x):
                    filled[f, t, n, 0] = last_x
                    filled[f, t, n, 1] = last_y

            # Backward-fill leading NaNs
            last_x, last_y = np.nan, np.nan
            for f in range(F - 1, -1, -1):
                if not np.isnan(filled[f, t, n, 0]):
                    last_x, last_y = filled[f, t, n, 0], filled[f, t, n, 1]
                elif not np.isnan(last_x):
                    filled[f, t, n, 0] = last_x
                    filled[f, t, n, 1] = last_y

    return filled


def _reconstruct(shortened_tracks: np.ndarray, output_dir: Path,
                 cfg: dict, node_names: List[str],
                 skeleton=None, track_names: Optional[List[str]] = None,
                 video_path: Optional[Path] = None,
                 ) -> np.ndarray:
    """Map shortened tracks to full-length timeline and gap-fill.

    Returns full_tracks ndarray (F_orig, T, N, 2).
    """
    remap_path = output_dir / "data" / "frame_remap.json"
    if not remap_path.exists():
        logging.warning(
            "frame_remap.json not found — treating as identity remap.")
        full_tracks = _gap_fill_tracks(shortened_tracks)
        _save_full_tracks(full_tracks, node_names, output_dir,
                          skeleton, track_names, video_path)
        return full_tracks

    remap = FrameRemap.load(remap_path)

    if remap.is_identity:
        logging.info("Phase B: identity remap — skipping frame expansion.")
        full_tracks = _gap_fill_tracks(shortened_tracks)
        _save_full_tracks(full_tracks, node_names, output_dir,
                          skeleton, track_names, video_path)
        return full_tracks

    total_frames = remap.total_original_frames
    n_short = shortened_tracks.shape[0]
    _, n_tracks, n_nodes, n_dims = shortened_tracks.shape

    logging.info(
        f"Phase B: expanding {n_short} shortened frames → "
        f"{total_frames} original frames")

    full_tracks = np.full(
        (total_frames, n_tracks, n_nodes, n_dims),
        np.nan, dtype=shortened_tracks.dtype)

    kept = remap.get_kept_frames()
    n_place = min(len(kept), n_short)
    for i in range(n_place):
        orig_idx = kept[i]
        if orig_idx < total_frames:
            full_tracks[orig_idx] = shortened_tracks[i]

    # Forward-fill removed frames (no-motion frames removed by Step 3)
    n_filled = 0
    for f in range(1, total_frames):
        if np.all(np.isnan(full_tracks[f, :, :, 0])):
            full_tracks[f] = full_tracks[f - 1]
            n_filled += 1
    logging.info(f"  Forward-filled {n_filled} removed frames")

    # Gap-fill SLEAP non-detections (Subproject A)
    full_tracks = _gap_fill_tracks(full_tracks)
    logging.info("  Gap-filled SLEAP non-detections")

    _save_full_tracks(full_tracks, node_names, output_dir,
                      skeleton, track_names, video_path)
    return full_tracks


def _save_full_tracks(tracks: np.ndarray, node_names: List[str],
                      output_dir: Path, skeleton, track_names, video_path):
    from sleap_pipeline.io_utils import numpy_to_labels, save_slp
    labels = numpy_to_labels(
        tracks, node_names,
        video_path=video_path,
        track_names=track_names,
        skeleton=skeleton,
        provenance={"pipeline_step": "step05_stitch_merge"},
    )
    slp_path = output_dir / "data" / "full_length_tracks.slp"
    save_slp(labels, slp_path)
    logging.info(
        f"  Saved {slp_path.name} "
        f"({tracks.shape[0]} frames, {tracks.nbytes / 1e6:.0f} MB)")


# ── Phase C: Metrics ─────────────────────────────────────────────────────────

def _compute_metrics(full_tracks: np.ndarray, node_names: List[str],
                     output_dir: Path, cfg: dict) -> None:
    """Compute all metric DataFrames and write CSVs. No static plots."""
    from sleap_pipeline.coord_transform import CoordTransform
    from sleap_pipeline.io_utils import save_csvs
    from sleap_pipeline.metrics import MetricsCalculator

    acfg_path = output_dir / "analysis_config.json"
    if not acfg_path.exists():
        logging.warning(
            "analysis_config.json not found — skipping metrics.")
        return

    with open(acfg_path) as fh:
        analysis_config = json.load(fh)

    fps = (analysis_config.get("fps")
           or cfg.get("tracking", {}).get("fps_fallback", 25.0))
    analysis_config.setdefault("fps", fps)

    crop = analysis_config.get("crop_region")
    img = analysis_config.get("image_size", {})
    if crop:
        # CoordTransform's first positional argument is ``no_crop``, not the
        # crop dict; passing the dict made every transform a no-op with zero
        # display dimensions.
        transform = CoordTransform.from_crop_region(
            crop, int(img.get("width", 0)), int(img.get("height", 0)))
    else:
        transform = CoordTransform(
            no_crop=True, img_w=int(img.get("width", 0)),
            img_h=int(img.get("height", 0)))

    logging.info(
        f"Phase C: computing metrics "
        f"({full_tracks.shape[0]} frames, {full_tracks.shape[1]} tracks, "
        f"fps={fps})")

    # Optional: build movement Dataset for filtered kinematics (Phase B)
    movement_ds = None
    try:
        from sleap_pipeline.movement_bridge import (
            MOVEMENT_AVAILABLE, apply_movement_filtering, tracks_to_movement_ds)
        if MOVEMENT_AVAILABLE:
            ds = tracks_to_movement_ds(full_tracks, node_names, fps=fps)
            movement_ds = apply_movement_filtering(ds, cfg)
    except Exception as _exc:
        logging.debug(f"movement bridge skipped: {_exc}")

    mc = MetricsCalculator(analysis_config, cfg, node_names, transform)
    (perframe_df, rolling_df, cumulative_df, summary_df,
     interanimal_df, zone_trans_df) = mc.compute(full_tracks, movement_ds=movement_ds)

    save_csvs(output_dir, perframe_df, rolling_df, cumulative_df,
              summary_df, interanimal_df, zone_trans_df)
    logging.info("Phase C complete: metric CSVs written")


# ── Public entry point ────────────────────────────────────────────────────────

def run(output_dir: Path, cfg: dict, state=None) -> None:
    """Stitch chunks and interpolate gaps for one video session.

    All inputs are discovered from *output_dir*:
    - ``sleap_predictions/*.predictions.slp`` — chunk predictions
    - ``data/frame_remap.json``               — shortened→original mapping
    - ``data/analysis_config.json``            — zones, FPS, crop region

    Outputs written to ``data/``:
    - ``stitched_shortened_tracks.slp``
    - ``stitch_qc.json``

    Expansion to the original timeline and the metric CSVs are Step 7, so that
    correction can happen in between on the same timeline this step leaves the
    tracks on.
    """
    # Phase A — stitch chunks
    shortened_tracks, node_names, skeleton, merge_stats, stitch_stats, interp_stats = _stitch(output_dir, cfg)
    n_tracks = shortened_tracks.shape[1]
    track_names = [f"animal_{t}" for t in range(n_tracks)]

    # Save shortened result
    video_path = _find_video(output_dir)
    labels_short = numpy_to_labels(
        shortened_tracks, node_names,
        video_path=video_path,
        track_names=track_names,
        skeleton=skeleton,
        provenance={"pipeline_step": "step05_stitch_merge"},
    )
    slp_short = output_dir / "data" / "stitched_shortened_tracks.slp"
    save_slp(labels_short, slp_short)
    logging.info(f"Phase A complete -> {slp_short.name}")

    # Expansion to the original timeline and the metric CSVs are Step 7. They
    # are deliberately not run here: manual correction happens in between, and
    # everything derived before it describes tracks nobody has fixed yet.

    # Build and save Stitch QC Report
    from sleap_pipeline.stitch_qc import StitchQCReport
    try:
        n_chunks = merge_stats.get("n_boundaries", 0) + 1
        qc = StitchQCReport.build(
            n_chunks=n_chunks,
            merge_stats=merge_stats,
            stitch_stats=stitch_stats,
            interp_stats=interp_stats,
            tracks_before_interp=shortened_tracks,
            tracks_final=shortened_tracks,
        )
        qc.save(output_dir / "data" / "stitch_qc.json")
        from rich.console import Console
        Console().print(qc.to_rich_table())
    except Exception as exc:
        logging.warning(f"Stitch QC report failed (non-fatal): {exc}", exc_info=True)

    logging.info("Step 5 complete: stitched + interpolated "
                 "(still on the motion-shortened timeline)")


def _find_video(output_dir: Path) -> Optional[Path]:
    for name in ("merged_cropped.mp4", "merged.mp4"):
        p = output_dir / "videos" / name
        if p.exists():
            return p
    return None
