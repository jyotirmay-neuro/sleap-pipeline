#!/usr/bin/env python3
"""
run_sleap_post_analysis.py
==========================
Complete post-processing pipeline for multi-animal SLEAP predictions split
across 5-minute video chunks.  Run this BEFORE manual proofreading.

Pipeline stages
---------------
  1. ROI DEFINITION    – Interactive Napari window; saved to analysis_config.json.
                         Skipped on re-runs if config already exists.
  2. CHUNK MERGING     – Loads all *.predictions.slp, harmonises track IDs
                         across chunk boundaries, produces one merged array.
  3. VIDEO MERGING     – FFmpeg concat → merged_video.mp4.
                         Audio stripped by default (keeps pcm_alaw compatible).
                         Auto-retries with full re-encode if stream-copy fails.
  4. GLOBAL STITCHING  – Globally optimal min-cost bipartite fragment matching.
  5. INTERPOLATION     – Linear fill of interior NaN gaps ≤ max_interp_frames.
  6. METRICS           – Full expanded behavioural metric suite.
  7. OUTPUT            – processed_tracks.h5, 5-file CSV suite,
                         merged_tracks.predictions.slp  ← open THIS in SLEAP
                         GUI for proofreading.  After correcting tracks, use
                         File → Save (overwrites the same file) then run
                         run_sleap_post_correction.py.
  8. PLOTS             – All publication-ready PNGs.
  9. LABELLED VIDEO    – Optional (--label-video; OFF by default for this script).

Configuration
-------------
  Edit post_sleap_config.yaml in the same directory as this script.

Usage
-----
  python run_sleap_post_analysis.py /path/to/main_dir [vid1 vid2 ...]
                                    [--label-video | --no-label-video]
                                    [--gif]
"""

import sys
import json
import logging
import argparse
import traceback
import multiprocessing
from pathlib import Path
from typing import Optional
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent))
from sleap_pipeline_lib import (
    load_config, archive_config,
    CoordTransform, RoiSelector,
    VideoMerger, ChunkMerger, GlobalStitcher,
    interpolate_gaps,
    MetricsCalculator, PlotGenerator, LabelledVideoRenderer,
    extract_arena_frame,
    save_hdf5, save_csvs, export_sleap_slp,
    make_output_dirs,
    get_logger, setup_worker_logging, natural_sort_key,
)
import cv2


# ==============================================================================
# ── PER-SESSION WORKER ─────────────────────────────────────────────────────────
# ==============================================================================

def run_analysis_worker(task: dict) -> dict:
    vid_id     = task["vid_id"]
    output_dir = Path(task["output_dir"])
    cfg        = task["cfg"]
    make_video = task["make_video"]
    make_gif   = task["make_gif"]

    setup_worker_logging(
        pipeline_log_file = Path(task["log_file"]),
        session_log_file  = Path(task["output_dir"]) / "logs" / f"{vid_id}.log",
    )
    logging.info(f"=== Worker starting: {vid_id} ===")

    try:
        dirs = make_output_dirs(output_dir)

        # ── Load ROI / fps config ─────────────────────────────────────────────
        acfg_path = output_dir / "analysis_config.json"
        if not acfg_path.exists():
            raise FileNotFoundError(
                f"analysis_config.json not found in {output_dir}. "
                "ROI selection (Phase 1) must be completed first."
            )
        with open(acfg_path) as fh:
            acfg = json.load(fh)
        fps = float(acfg.get("fps", cfg["tracking"]["fps_fallback"]))

        archive_config(Path(__file__).parent, output_dir)

        # ── Phase 3: chunk merging ────────────────────────────────────────────
        merger = ChunkMerger(output_dir, cfg)
        tracks, node_names, frame_map, slp_files = merger.merge()
        logging.info(f"Merged array: {tracks.shape}")

        # ── Phase 2: video merging ────────────────────────────────────────────
        merged_video: Optional[Path] = None
        try:
            vm           = VideoMerger(output_dir, slp_files, cfg)
            merged_video = vm.merge()
        except Exception as exc:
            logging.error(f"Video merge failed (non-fatal): {exc}")

        # ── Phase 4: global stitching ─────────────────────────────────────────
        stitcher = GlobalStitcher(node_names, cfg)
        tracks   = stitcher.stitch(tracks)
        logging.info(f"Stitched array: {tracks.shape}")

        # ── Phase 5: interpolation ────────────────────────────────────────────
        tracks = interpolate_gaps(tracks, cfg["interpolation"]["max_interp_frames"])

        # ── Coordinate transform ──────────────────────────────────────────────
        img_w, img_h = 0, 0
        if merged_video and merged_video.exists():
            cap   = cv2.VideoCapture(str(merged_video))
            img_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            img_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            cap.release()

        transform = CoordTransform.from_zone_polygons(
            zones   = acfg.get("zones", []),
            padding = cfg["arena"]["padding_px"],
            img_w   = img_w,
            img_h   = img_h,
            no_crop = cfg["arena"]["no_crop"],
        )

        # ── Phase 6: metrics ──────────────────────────────────────────────────
        calc = MetricsCalculator(acfg, cfg, node_names, transform)
        (perframe_df, rolling_df, cumulative_df,
         summary_df, interanimal_df, zone_trans_df) = calc.compute(tracks)

        # ── Phase 7: save outputs ─────────────────────────────────────────────
        save_hdf5(
            output_dir   = output_dir,
            tracks       = tracks,
            node_names   = node_names,
            fps          = fps,
            vid_id       = vid_id,
            frame_map    = frame_map,
            transform    = transform,
            merged_video = merged_video,
            filename     = "processed_tracks.h5",
        )
        save_csvs(
            output_dir    = output_dir,
            perframe_df   = perframe_df,
            rolling_df    = rolling_df,
            cumulative_df = cumulative_df,
            summary_df    = summary_df,
            interanimal_df= interanimal_df,
            zone_trans_df = zone_trans_df,
        )
        # Written to the ROOT of the session folder (not data/) so the user
        # can open it directly in the SLEAP GUI, proofread, and save back in
        # place — the post-correction script reads the same file from the same
        # location.
        try:
            export_sleap_slp(
                output_dir   = output_dir,
                tracks       = tracks,
                node_names   = node_names,
                merged_video = merged_video,
                filename     = "merged_tracks.predictions.slp",
            )
        except Exception as exc:
            # Non-fatal: HDF5 + CSVs are already written and are the primary
            # outputs.  Log loudly so the failure is visible.
            logging.error(
                f"SLEAP .slp export failed — check the session log for the "
                f"full traceback.  HDF5 and CSVs are unaffected.\n{exc}"
            )

        # ── Phase 8: plots ────────────────────────────────────────────────────
        arena_frame = None
        if merged_video and merged_video.exists():
            arena_frame = extract_arena_frame(
                merged_video,
                cfg["arena"]["reference_frame_index"],
                transform,
            )

        plotter = PlotGenerator(
            dirs        = dirs,
            analysis_cfg= acfg,
            pipeline_cfg= cfg,
            node_names  = node_names,
            fps         = fps,
            transform   = transform,
            arena_frame = arena_frame,
        )
        plotter.generate_all(tracks, perframe_df, interanimal_df=interanimal_df)

        if make_gif:
            plotter.generate_gif(tracks)

        # ── Phase 9: labelled video (optional) ───────────────────────────────
        if make_video and merged_video and merged_video.exists():
            out_vid = output_dir / "videos" / "labelled_video.mp4"
            renderer = LabelledVideoRenderer(
                merged_video = merged_video,
                output_path  = out_vid,
                tracks       = tracks,
                node_names   = node_names,
                pipeline_cfg = cfg,
                transform    = transform,
                fps          = fps,
            )
            try:
                renderer.render()
            except Exception as exc:
                logging.error(f"Labelled video failed (non-fatal): {exc}")

        logging.info(f"=== Session complete: {vid_id} ===")
        return {"vid_id": vid_id, "status": "success"}

    except Exception as exc:
        logging.error(f"Worker FAILED for {vid_id}: {exc}")
        logging.error(traceback.format_exc())
        return {"vid_id": vid_id, "status": "error", "error": str(exc)}


# ==============================================================================
# ── SESSION DISCOVERY ──────────────────────────────────────────────────────────
# ==============================================================================

def discover_sessions(main_dir: Path, cfg: dict) -> dict:
    ext_set  = set(cfg.get("output", {}).get("video_extensions",
                                              ["mp4", "avi", "mov", "mkv"]))
    sessions = {}

    for entry in sorted(main_dir.iterdir(), key=natural_sort_key):
        if not entry.is_dir():
            continue
        analysed_dir = main_dir / f"{entry.name}_sleap_analysed"
        if not analysed_dir.exists():
            continue

        first_video: Optional[Path] = None
        for ext in ext_set:
            # Videos live in sub-folders (e.g. 20251110/13/53.mp4),
            # so rglob is required — a flat glob misses them.
            vids = sorted(entry.rglob(f"*.{ext}"), key=natural_sort_key)
            if vids:
                first_video = vids[0]
                break

        if first_video is None:
            logging.warning(f"No video found in {entry}; skipping.")
            continue

        sessions[entry.name] = {
            "id":          entry.name,
            "root_dir":    entry,
            "first_video": first_video,
            "output_dir":  analysed_dir,
        }

    return sessions


# ==============================================================================
# ── MAIN ───────────────────────────────────────────────────────────────────────
# ==============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description="SLEAP pre-proofreading post-analysis pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "main_dir",
        help="Parent directory containing video date-folders and their "
             "*_sleap_analysed counterparts.",
    )
    parser.add_argument(
        "target_videos", nargs="*",
        help="(Optional) Specific session IDs to process.  Default: all.",
    )
    parser.add_argument(
        "--label-video",    dest="label_video",
        action="store_true",  default=False,
        help="Generate labelled_video.mp4 with skeleton trails (slow)."
             "  Default: OFF for pre-proofreading.",
    )
    parser.add_argument(
        "--no-label-video", dest="label_video",
        action="store_false",
    )
    parser.add_argument(
        "--gif", action="store_true", default=False,
        help="Generate animated heatmap GIF (slow).",
    )
    args = parser.parse_args()

    main_dir = Path(args.main_dir).resolve()
    if not main_dir.exists():
        sys.exit(f"ERROR: Directory not found: {main_dir}")

    cfg    = load_config(Path(__file__).parent)
    log_dir= main_dir / ".pipeline" / "sleap_analysis_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = get_logger("PreAnalysis", log_dir / "pipeline_global.log")
    logger.info(f"Run started: {datetime.now().isoformat()}")

    sessions = discover_sessions(main_dir, cfg)
    logger.info(f"Discovered {len(sessions)} session(s).")

    if args.target_videos:
        targets = set(args.target_videos)
        missing = targets - set(sessions.keys())
        if missing:
            logger.warning(f"Sessions not found: {missing}")
        sessions = {k: v for k, v in sessions.items() if k in targets}

    if not sessions:
        sys.exit("No sessions to process.  Check *_sleap_analysed folders exist.")

    # ── Phase 1: ROI selection (interactive, must be sequential) ─────────────
    logger.info("─── Phase 1: ROI Selection ───")
    for vid_id, info in sessions.items():
        try:
            RoiSelector(vid_id, info["first_video"], info["output_dir"]).run()
        except Exception as exc:
            logger.error(f"ROI selection failed for {vid_id}: {exc}")
            info["skip"] = True

    # ── Phases 2–9: parallel ─────────────────────────────────────────────────
    cpu_count   = multiprocessing.cpu_count()
    max_workers = max(1, (cpu_count // 2) - 1)

    tasks = [
        {
            "vid_id":     vid_id,
            "output_dir": str(info["output_dir"]),
            "cfg":        cfg,
            "make_video": args.label_video,
            "make_gif":   args.gif,
            "log_file":   str(log_dir / f"{vid_id}.log"),
        }
        for vid_id, info in sessions.items()
        if not info.get("skip")
    ]

    logger.info(
        f"─── Phases 2–9: Parallel Analysis ({max_workers} workers) ───"
    )
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        futures = {pool.submit(run_analysis_worker, t): t["vid_id"] for t in tasks}
        for fut in as_completed(futures):
            vid = futures[fut]
            try:
                res = fut.result()
                status = "✓" if res["status"] == "success" else "✗"
                msg    = res.get("error", "")
                logger.info(f"  {status} {vid}{(' – ' + msg) if msg else ''}")
            except Exception as exc:
                logger.error(f"  ✗ {vid} – critical: {exc}")

    logger.info(f"Pipeline finished: {datetime.now().isoformat()}")


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
