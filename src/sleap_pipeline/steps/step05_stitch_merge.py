"""Step 5: Stitch chunks and link fragments, on the shortened timeline.

Phase A of what used to be a three-phase step. It stitches ``.predictions.slp``
chunks, harmonises track IDs at boundaries and links fragments globally on
body positions (:mod:`sleap_pipeline.body`), saving
``data/stitched_shortened_tracks.slp`` and ``data/track_quality.csv``.

Gaps are left open here. Interpolation is part of the expansion (Step 7), after
correction, so the correction editor shows only what tracking placed and every
filled-in position is recorded as such in ``position_source``.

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
from sleap_pipeline.body import animal_names
from sleap_pipeline.stitcher import ChunkMerger, GlobalStitcher, interpolate_gaps


# ── Phase A: Stitch ──────────────────────────────────────────────────────────

def load_merged(output_dir: Path, cfg: dict
                ) -> Tuple[np.ndarray, List[str], Optional[object], dict]:
    """Every prediction chunk, merged into one shortened-video array, unlinked.

    Returns ``(merged, node_names, skeleton, merge_stats)``. Linking
    (:class:`GlobalStitcher`) runs on this; the tuner reuses it to try
    settings without re-reading the chunks.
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
    return merged, node_names, skeleton, merge_stats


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
    merged, node_names, skeleton, merge_stats = load_merged(output_dir, cfg)

    stitcher = GlobalStitcher(node_names, cfg)
    stitched, stitch_stats = stitcher.stitch(merged)
    logging.info(f"  Stitched: {stitched.shape}")

    # What Step 7 will interpolate, counted for the QC report only.
    max_interp = cfg["interpolation"]["max_interp_frames"]
    _, interp_stats = interpolate_gaps(stitched, max_interp)

    return stitched, node_names, skeleton, merge_stats, stitch_stats, interp_stats


def _write_track_quality(tracks: np.ndarray, node_names: List[str], cfg: dict,
                         output_dir: Path, track_names: List[str]) -> None:
    """data/track_quality.csv: coverage, duplicates and jumps per animal."""
    from sleap_pipeline.body import (
        body_positions, expected_distances, resolve_anchor, track_quality_report)
    try:
        expected, source = expected_distances(node_names, cfg, tracks)
        anchor = resolve_anchor(node_names, cfg)
        pos, support = body_positions(tracks, node_names, cfg, anchor, expected)
        fps = session_fps(output_dir, cfg)
        report = track_quality_report(pos, support, expected, fps, track_names)
        path = output_dir / "data" / "track_quality.csv"
        report.to_csv(path, index=False)
        logging.info(f"  Body geometry from {source}; quality -> {path.name}")
    except Exception as exc:
        logging.warning(f"Track quality report skipped: {exc}")


def session_fps(output_dir: Path, cfg: dict) -> float:
    acfg = output_dir / "analysis_config.json"
    if acfg.exists():
        try:
            fps = json.loads(acfg.read_text()).get("fps")
            if fps:
                return float(fps)
        except (ValueError, OSError):
            pass
    return float(cfg.get("tracking", {}).get("fps_fallback", 25.0))


# ── Phase B: Reconstruct + gap-fill ─────────────────────────────────────────

def _gap_fill_tracks(tracks: np.ndarray) -> np.ndarray:
    """Hold each part's nearest position through every remaining gap."""
    from sleap_pipeline.expansion import hold_positions
    return hold_positions(tracks)


def _reconstruct(shortened_tracks: np.ndarray, output_dir: Path,
                 cfg: dict, node_names: List[str],
                 skeleton=None, track_names: Optional[List[str]] = None,
                 video_path: Optional[Path] = None,
                 ) -> np.ndarray:
    """Map shortened tracks to the full-length timeline and fill every gap.

    Saves ``data/full_length_tracks.slp`` and ``data/position_source.npy``
    (see :mod:`sleap_pipeline.expansion`). Returns the full tracks
    ``(F_orig, T, N, 2)``.
    """
    from sleap_pipeline.expansion import (
        expand_to_timeline, save_position_source, summarise_sources)

    max_interp = cfg["interpolation"]["max_interp_frames"]
    remap_path = output_dir / "data" / "frame_remap.json"
    kept, total = None, None
    if not remap_path.exists():
        logging.warning("frame_remap.json not found — treating as identity remap.")
    else:
        remap = FrameRemap.load(remap_path)
        if remap.is_identity:
            logging.info("Phase B: identity remap — no frame expansion.")
        else:
            kept, total = remap.get_kept_frames(), remap.total_original_frames
            logging.info(f"Phase B: expanding {shortened_tracks.shape[0]} shortened "
                         f"frames → {total} original frames")

    full_tracks, source = expand_to_timeline(shortened_tracks, kept, total, max_interp)
    save_position_source(output_dir, source)
    logging.info(f"  Positions: {summarise_sources(source)}")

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

    from sleap_pipeline.expansion import load_position_source
    source = load_position_source(output_dir)
    if source is not None and source.shape[:2] != full_tracks.shape[:2]:
        logging.warning("position_source.npy does not match the tracks; ignoring it")
        source = None

    mc = MetricsCalculator(analysis_config, cfg, node_names, transform)
    (perframe_df, rolling_df, cumulative_df, summary_df,
     interanimal_df, zone_trans_df) = mc.compute(full_tracks, movement_ds=movement_ds,
                                                 position_source=source)

    save_csvs(output_dir, perframe_df, rolling_df, cumulative_df,
              summary_df, interanimal_df, zone_trans_df)
    logging.info("Phase C complete: metric CSVs written")


# ── Public entry point ────────────────────────────────────────────────────────

def run(output_dir: Path, cfg: dict, state=None) -> None:
    """Stitch chunks and link fragments for one video session.

    All inputs are discovered from *output_dir*:
    - ``sleap_predictions/*.predictions.slp`` — chunk predictions
    - ``data/frame_remap.json``               — shortened→original mapping
    - ``data/analysis_config.json``            — zones, FPS, crop region

    Outputs written to ``data/``:
    - ``stitched_shortened_tracks.slp``  (tracks A1..An, gaps left open)
    - ``track_quality.csv``
    - ``stitch_qc.json``

    Expansion to the original timeline and the metric CSVs are Step 7, so that
    correction can happen in between on the same timeline this step leaves the
    tracks on.
    """
    # Phase A — stitch chunks
    shortened_tracks, node_names, skeleton, merge_stats, stitch_stats, interp_stats = _stitch(output_dir, cfg)

    # Hand edits were made on the tracks about to be replaced; keep them aside
    # (correction.<timestamp>/) rather than leave them pointing at nothing.
    from sleap_pipeline.correction import guard_relink
    guard_relink(output_dir, node_names)
    n_tracks = shortened_tracks.shape[1]
    track_names = animal_names(n_tracks)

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
    _write_track_quality(shortened_tracks, node_names, cfg, output_dir, track_names)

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
            tracks_final=interpolate_gaps(
                shortened_tracks, cfg["interpolation"]["max_interp_frames"])[0],
        )
        qc.save(output_dir / "data" / "stitch_qc.json")
        from rich.console import Console
        Console().print(qc.to_rich_table())
    except Exception as exc:
        logging.warning(f"Stitch QC report failed (non-fatal): {exc}", exc_info=True)

    logging.info("Step 5 complete: stitched + linked "
                 "(still on the motion-shortened timeline; gaps filled in Step 7)")


def _find_video(output_dir: Path) -> Optional[Path]:
    for name in ("merged_cropped.mp4", "merged.mp4"):
        p = output_dir / "videos" / name
        if p.exists():
            return p
    return None
