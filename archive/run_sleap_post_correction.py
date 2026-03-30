#!/usr/bin/env python3
"""
run_sleap_post_correction.py
============================
Run this AFTER you have manually reviewed and corrected tracks in the SLEAP GUI.

Workflow
--------
  1. Open  merged_tracks.predictions.slp  in SLEAP GUI (File → Open Labels).
     This file lives at the root of the *_sleap_analysed/ folder.
  2. Fix identity swaps, broken tracks, mislabelled poses.
  3. File → Save  (Ctrl+S).  Save to the SAME file in the SAME location.
     Do NOT use "Save As" or rename the file.
  4. Run this script:

       python run_sleap_post_correction.py /path/to/main_dir [vid1 vid2 ...]
                                           [--no-label-video] [--gif]

  The script:
    – Reads the corrected merged_tracks.predictions.slp from its session root.
    – Re-runs interpolation, metrics, plots, and (by default) labelled video.
    – Writes all outputs with a _corrected suffix so the original pipeline
      outputs are preserved alongside the corrected ones.

Configuration
-------------
  Uses the same post_sleap_config.yaml as run_sleap_post_analysis.py.

Outputs (in *_sleap_analysed/)
------------------------------
  data/
    corrected_tracks.h5
    metrics_perframe_corrected.csv
    metrics_rolling_corrected.csv
    metrics_cumulative_corrected.csv
    session_summary_corrected.csv
    interanimal_metrics_corrected.csv
    zone_transitions_corrected.csv
  videos/
    labelled_video_corrected.mp4  (default ON)
  plots/  (all with _corrected suffix)
    trajectories/, heatmaps/, ethogram/, velocity/
  config/
    post_sleap_config_<timestamp>.yaml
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
    CoordTransform,
    interpolate_gaps,
    MetricsCalculator, PlotGenerator, LabelledVideoRenderer,
    extract_arena_frame,
    save_hdf5, save_csvs,
    load_hdf5_metadata, load_slp_to_array,
    make_output_dirs,
    get_logger, setup_worker_logging, natural_sort_key,
)
import cv2

# The single SLP file produced by run_sleap_post_analysis.py, proofread by the
# user in-place via the SLEAP GUI (File → Save, NOT Save As).
MERGED_SLP = "merged_tracks.predictions.slp"


# ==============================================================================
# ── PER-SESSION WORKER ─────────────────────────────────────────────────────────
# ==============================================================================

def run_correction_worker(task: dict) -> dict:
    vid_id     = task["vid_id"]
    output_dir = Path(task["output_dir"])
    cfg        = task["cfg"]
    make_video = task["make_video"]
    make_gif   = task["make_gif"]

    setup_worker_logging(
        pipeline_log_file = Path(task["log_file"]),
        session_log_file  = Path(task["output_dir"]) / "logs" / f"{vid_id}_correction.log",
    )
    logging.info(f"=== Correction worker starting: {vid_id} ===")

    try:
        dirs = make_output_dirs(output_dir)

        # ── Load ROI / fps config ─────────────────────────────────────────────
        acfg_path = output_dir / "analysis_config.json"
        if not acfg_path.exists():
            raise FileNotFoundError(
                f"analysis_config.json not found in {output_dir}."
            )
        with open(acfg_path) as fh:
            acfg = json.load(fh)
        fps = float(acfg.get("fps", cfg["tracking"]["fps_fallback"]))

        archive_config(Path(__file__).parent, output_dir)

        # ── Find the .slp to load ─────────────────────────────────────────────
        # The user opens merged_tracks.predictions.slp in SLEAP GUI, corrects
        # tracks, and saves back in-place with File → Save (Ctrl+S).
        # The file lives at the root of the session folder, not in data/.
        slp_path = output_dir / MERGED_SLP
        if not slp_path.exists():
            raise FileNotFoundError(
                f"'{MERGED_SLP}' not found in {output_dir}.\n"
                "Expected workflow:\n"
                "  1. Run run_sleap_post_analysis.py first.\n"
                f"  2. Open {MERGED_SLP} in SLEAP GUI.\n"
                "  3. Correct tracks, then File → Save (NOT Save As).\n"
                "  4. Run this script."
            )
        logging.info(f"Loading: {slp_path.name}")

        # ── Read reference metadata from original HDF5 ───────────────────────
        h5_path        = output_dir / "data" / "processed_tracks.h5"
        node_names_ref = None
        merged_video   = output_dir / "videos" / "merged_video.mp4"
        max_animals    = cfg["tracking"]["max_real_animals"]

        if h5_path.exists():
            try:
                meta = load_hdf5_metadata(h5_path)
                node_names_ref = meta.get("node_names")
                recorded = meta.get("merged_video_path")
                if recorded:
                    rp = Path(recorded)
                    if rp.exists():
                        merged_video = rp
                    else:
                        logging.warning(
                            f"Recorded merged_video_path {rp} not found; "
                            f"trying default location."
                        )
                logging.info(f"Reference nodes: {node_names_ref}")
            except Exception as exc:
                logging.warning(f"Could not read HDF5 metadata: {exc}")
        else:
            logging.warning(
                "processed_tracks.h5 not found — node names will be read "
                "directly from the .slp file with no alignment."
            )

        # ── Load corrected .slp → numpy array ────────────────────────────────
        tracks, node_names = load_slp_to_array(
            slp_path,
            node_names_ref = node_names_ref,
            max_animals    = max_animals,
        )
        logging.info(f"Loaded array: {tracks.shape}, nodes: {node_names}")

        # ── Interpolation ─────────────────────────────────────────────────────
        tracks = interpolate_gaps(tracks, cfg["interpolation"]["max_interp_frames"])

        # ── Coordinate transform ──────────────────────────────────────────────
        img_w, img_h = 0, 0
        if merged_video.exists():
            cap   = cv2.VideoCapture(str(merged_video))
            img_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            img_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            cap.release()
        elif h5_path.exists():
            try:
                meta  = load_hdf5_metadata(h5_path)
                img_w = int(meta.get("crop_x1", 0))
                img_h = int(meta.get("crop_y1", 0))
            except Exception:
                pass

        transform = CoordTransform.from_zone_polygons(
            zones   = acfg.get("zones", []),
            padding = cfg["arena"]["padding_px"],
            img_w   = img_w,
            img_h   = img_h,
            no_crop = cfg["arena"]["no_crop"],
        )

        # ── Metrics ───────────────────────────────────────────────────────────
        calc = MetricsCalculator(acfg, cfg, node_names, transform)
        (perframe_df, rolling_df, cumulative_df,
         summary_df, interanimal_df, zone_trans_df) = calc.compute(tracks)

        # ── Save HDF5 + CSVs ──────────────────────────────────────────────────
        save_hdf5(
            output_dir   = output_dir,
            tracks       = tracks,
            node_names   = node_names,
            fps          = fps,
            vid_id       = vid_id,
            frame_map    = None,           # frame map stays in original HDF5
            transform    = transform,
            merged_video = merged_video if merged_video.exists() else None,
            filename     = "corrected_tracks.h5",
        )
        save_csvs(
            output_dir    = output_dir,
            perframe_df   = perframe_df,
            rolling_df    = rolling_df,
            cumulative_df = cumulative_df,
            summary_df    = summary_df,
            interanimal_df= interanimal_df,
            zone_trans_df = zone_trans_df,
            suffix        = "_corrected",
        )

        # The .slp is NOT re-exported here — the user's corrected version is
        # preserved as-is.  The corrected_tracks.h5 is the authoritative output.

        # ── Plots ─────────────────────────────────────────────────────────────
        arena_frame = None
        if merged_video.exists():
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
            suffix      = "_corrected",
        )
        plotter.generate_all(tracks, perframe_df, interanimal_df=interanimal_df)

        if make_gif:
            plotter.generate_gif(tracks)

        # ── Labelled video (default ON for post-correction) ───────────────────
        if make_video and merged_video.exists():
            out_vid = output_dir / "videos" / "labelled_video_corrected.mp4"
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

        logging.info(f"=== Correction complete: {vid_id} ===")
        return {"vid_id": vid_id, "status": "success"}

    except Exception as exc:
        logging.error(f"Correction FAILED for {vid_id}: {exc}")
        logging.error(traceback.format_exc())
        return {"vid_id": vid_id, "status": "error", "error": str(exc)}


# ==============================================================================
# ── SESSION DISCOVERY ──────────────────────────────────────────────────────────
# ==============================================================================

def discover_sessions(main_dir: Path) -> dict:
    sessions = {}
    for entry in sorted(main_dir.iterdir(), key=natural_sort_key):
        if not entry.is_dir():
            continue
        if not entry.name.endswith("_sleap_analysed"):
            continue
        vid_id  = entry.name.replace("_sleap_analysed", "")
        has_cfg = (entry / "analysis_config.json").exists()
        has_slp = (entry / MERGED_SLP).exists()
        if has_cfg and has_slp:
            sessions[vid_id] = {"id": vid_id, "output_dir": entry}
        elif has_cfg and not has_slp:
            logging.warning(
                f"Skipping {vid_id}: '{MERGED_SLP}' not found in {entry}. "
                "Run run_sleap_post_analysis.py first, then proofread and "
                "save in-place with File → Save in the SLEAP GUI."
            )
    return sessions


# ==============================================================================
# ── MAIN ───────────────────────────────────────────────────────────────────────
# ==============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description="SLEAP post-correction pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "main_dir",
        help="Parent directory containing *_sleap_analysed session folders.",
    )
    parser.add_argument(
        "target_videos", nargs="*",
        help="(Optional) Specific session IDs to process.  Default: all.",
    )
    parser.add_argument(
        "--label-video",    dest="label_video",
        action="store_true",  default=True,
        help="Generate labelled_video_corrected.mp4 (default: ON).",
    )
    parser.add_argument(
        "--no-label-video", dest="label_video",
        action="store_false",
        help="Skip labelled video generation.",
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
    log_dir= main_dir / ".pipeline" / "sleap_correction_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = get_logger("PostCorrection", log_dir / "correction_global.log")
    logger.info(f"Run started: {datetime.now().isoformat()}")

    sessions = discover_sessions(main_dir)
    logger.info(
        f"Discovered {len(sessions)} session(s) ready for post-correction."
    )

    if args.target_videos:
        targets = set(args.target_videos)
        missing = targets - set(sessions.keys())
        if missing:
            logger.warning(f"Sessions not found: {missing}")
        sessions = {k: v for k, v in sessions.items() if k in targets}

    if not sessions:
        sys.exit(
            f"No sessions found with '{MERGED_SLP}' ready for post-correction.\n"
            "Check that:\n"
            "  1. *_sleap_analysed folders exist (run_sleap_batch.py was run).\n"
            "  2. run_sleap_post_analysis.py has completed for each session.\n"
            f"  3. The SLEAP GUI was used to proofread {MERGED_SLP} and "
            "File → Save was used (not Save As)."
        )

    cpu_count   = multiprocessing.cpu_count()
    max_workers = max(1, (cpu_count // 2) - 1)
    logger.info(f"Processing {len(sessions)} session(s) ({max_workers} workers)")

    tasks = [
        {
            "vid_id":     vid_id,
            "output_dir": str(info["output_dir"]),
            "cfg":        cfg,
            "make_video": args.label_video,
            "make_gif":   args.gif,
            "log_file":   str(log_dir / f"{vid_id}_correction.log"),
        }
        for vid_id, info in sessions.items()
    ]

    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        futures = {pool.submit(run_correction_worker, t): t["vid_id"] for t in tasks}
        for fut in as_completed(futures):
            vid = futures[fut]
            try:
                res    = fut.result()
                status = "✓" if res["status"] == "success" else "✗"
                msg    = res.get("error", "")
                logger.info(f"  {status} {vid}{(' – ' + msg) if msg else ''}")
            except Exception as exc:
                logger.error(f"  ✗ {vid} – critical: {exc}")

    logger.info(f"Post-correction pipeline complete: {datetime.now().isoformat()}")


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
