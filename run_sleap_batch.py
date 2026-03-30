#!/usr/bin/env python3
"""
run_sleap_batch.py
==================
Runs SLEAP inference (sleap track) on every video chunk found inside
one or more date-folders, writing one <stem>.predictions.slp file per chunk.

Directory layout expected
-------------------------
  <main_dir>/
    <vid_folder>/          (e.g. "20251110")
      13/
        53.mp4
        54.mp4
        ...

Output layout (mirrors the source tree)
----------------------------------------
  <main_dir>/
    <vid_folder>_sleap_analysed/
      13/
        53.predictions.slp
        53_sleap.log
        ...

Key design decisions
--------------------
  * RESUME LOGIC – a chunk is skipped if its .slp file already exists and is
    non-empty. Safe to re-run after any crash.
  * MAX_PARALLEL – default 1 (one GPU job at a time). Raise only if you have
    multiple independent GPUs.
  * All stdout/stderr from sleap track goes to per-video log files so the
    main console stays readable.
  * A graceful SIGINT handler lets you Ctrl-C without leaving zombie processes.

Usage
-----
  python run_sleap_batch.py \\
      /path/to/centroid_model \\
      /path/to/instance_model \\
      /path/to/main_dir \\
      vid_folder1 vid_folder2 ...

  Internally runs: sleap track -i <video> -m <centroid> -m <instance> ...
"""

import os
import sys
import signal
import subprocess
from pathlib import Path
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed

try:
    from tqdm import tqdm
    TQDM_AVAILABLE = True
except ImportError:
    TQDM_AVAILABLE = False

# ============================================================
# USER-ADJUSTABLE SETTINGS
# ============================================================

# How many sleap-track processes to run in parallel.
# Keep at 1 unless you have multiple GPUs.
MAX_PARALLEL: int = 1

# sleap track is a subcommand of the sleap CLI (SLEAP >= 1.4).
# Must be split into two elements for subprocess.
SLEAP_CMD: list = ["sleap", "track"]

# Video file extensions to scan for (case-insensitive, without dot).
VIDEO_EXTENSIONS: tuple = ("mp4", "avi", "mov", "mkv")

# Arguments forwarded verbatim to every sleap-track call.
# Tune these to match your experimental setup.
# sleap track (SLEAP >= 1.6) full argument reference.
# Command: sleap track -i <video> -m <centroid> -m <instance> [OPTIONS] -o <output>
SLEAP_ARGS: list = [
 
    # -------------------------------------------------------------------------
    # IMAGE FORMAT
    # -------------------------------------------------------------------------
    # Tell the model to treat the video as single-channel grayscale.
    # If your videos are colour (RGB) but your model was trained on grayscale,
    # this flag converts them automatically before inference.
    # Remove this flag only if your model was trained on colour images.
    "--ensure_grayscale",
 
 
    # -------------------------------------------------------------------------
    # INFERENCE PERFORMANCE
    # -------------------------------------------------------------------------
 
    # Number of video frames processed simultaneously on the GPU.
    # HIGHER = faster inference but more VRAM used.
    # LOWER  = slower but safer if you get out-of-memory errors.
    # Typical range: 2–16. Start at 4 and increase if VRAM allows.
    "--batch_size", "4",
 
    # Which compute device to run on.
    # "cuda:0" = first GPU (recommended).
    # "cuda:1" = second GPU if you have one.
    # "cpu"    = fallback if no GPU available (very slow).
    "--device", "cuda:0",
 
    # Minimum confidence score (0.0–1.0) for a keypoint peak to be accepted.
    # This threshold is applied to the raw confidence maps output by the model.
    # TOO LOW  → ghost detections, background noise treated as animals.
    # TOO HIGH → real animals missed, especially in difficult poses or occlusion.
    #            A missed detection in one frame can cause a track break — the
    #            tracker loses the animal and spawns a new track when it reappears.
    # Typical range: 0.3–0.6. Adjust in 0.05 steps while reviewing output.
    # Start lower (0.3–0.35) if you see track breaks; raise if you see ghosts.
    "--peak_threshold", "0.35",
 
    # Hard cap on the maximum number of animal instances kept per frame.
    # Any detections beyond this count are dropped (lowest-scoring ones first).
    # Set this to your maximum expected animal count plus a small buffer (1–2).
    # Example: if you expect at most 7 cockroaches, set to 8.
    # This replaces the legacy --tracking_pre_cull / --tracking_clean params.
    "-n", "8",
 
 
    # -------------------------------------------------------------------------
    # TRACKING — GENERAL
    # -------------------------------------------------------------------------
    # Enable tracking: links pose detections across frames into animal identities.
    # Without this flag, each frame is predicted independently with no track IDs.
    "-t",
 
    # Enable optical flow assistance for tracking (see OPTICAL FLOW section).
    # Optical flow predicts where each animal will appear next based on pixel
    # motion, and shifts candidate poses before matching. This significantly
    # reduces track breaks for fast-moving animals and helps the tracker
    # bridge frames where an animal is briefly missed by the pose model.
    "--use_flow",
 
    # Candidate selection method — how past detections are gathered for matching.
    #
    # "fixed_window" (recommended default):
    #   Looks at ALL instances from the last N frames (--tracking_window_size).
    #   Simple, robust, lower memory. Works well for most cases.
    #
    # "local_queues":
    #   Maintains a separate history queue per track ID.
    #   Can handle track breaks better but uses more memory and computation.
    #   IMPORTANT: "--max_tracks" only works with local_queues.
    #   WARNING: local_queues has a known crash bug (numpy error on empty score
    #            arrays) when a track goes dormant. Use fixed_window instead.
    "--candidates_method", "fixed_window",
 
    # How many past frames to look back when matching current detections to tracks.
    # This is the most important parameter for surviving track breaks:
    # if an animal is hidden/missed for N frames, its track ID is lost forever
    # once the window expires — and a new track ID is spawned when it reappears.
    #
    # HIGHER = tracks survive longer gaps. Use if animals frequently occlude
    #          each other or disappear briefly behind obstacles.
    # LOWER  = tracks expire faster, reducing confusion in dense groups.
    #
    # Typical range: 5–25 depending on video frame rate and occlusion frequency.
    # Rule of thumb: set to (fps × longest_expected_occlusion_in_seconds).
    # Example: at 28fps, a 0.7 second occlusion needs window_size >= 20.
    "--tracking_window_size", "20",
 
 
    # -------------------------------------------------------------------------
    # TRACKING — MATCHING ALGORITHM
    # -------------------------------------------------------------------------
 
    # Algorithm to solve the assignment problem of matching detections to tracks.
    #
    # "hungarian" (recommended):
    #   Finds the globally optimal assignment. Slower but more accurate.
    #   Best when animals are close together or frequently overlap.
    #   NOTE: crashes with "cost matrix is infeasible" if ANY frame produces
    #         zero valid instances (all filtered out by quality gates). If you
    #         see this error, lower your quality gate thresholds first before
    #         changing anything else.
    #
    # "greedy":
    #   Assigns greedily from best match to worst. Faster but suboptimal.
    #   Does not crash on edge cases. Use temporarily to diagnose crashes.
    "--track_matching_method", "hungarian",
 
    # What feature is extracted from each instance to represent it for matching.
    #
    # "centroids":
    #   Uses the single centre point of each animal. Most robust when individual
    #   keypoint confidence is uncertain. Recommended for small skeletons (<=5 nodes)
    #   or when keypoint accuracy is imperfect.
    #
    # "keypoints":
    #   Uses the full pose (all keypoints). More discriminative but sensitive to
    #   per-keypoint errors. Best with large, accurate skeletons (10+ nodes).
    #
    # "bboxes":
    #   Uses the bounding box of each instance.
    #
    # For a 3-node skeleton with some keypoint uncertainty → use "centroids".
    "--features", "centroids",
 
    # How similarity between a candidate track and a current detection is computed.
    # Must be compatible with the chosen --features:
    #
    # "euclidean_dist" → use with "centroids" or "keypoints"
    #   Raw pixel distance between points. Lower = closer = better match.
    #   Works in absolute pixel units, NOT normalised (0–1).
    #
    # "oks"            → use with "keypoints" only
    #   Object Keypoint Similarity. Normalised (0–1). Accounts for keypoint
    #   importance and distance relative to animal size.
    #
    # "iou"            → use with "bboxes" only
    #   Intersection-over-Union of bounding boxes.
    #
    # "cosine_sim"     → use with "keypoints" or "image"
    #   Cosine similarity between feature vectors. Normalised (0–1).
    "--scoring_method", "euclidean_dist",
 
    # How to aggregate scores across multiple candidates in the tracking window.
    # (Each current detection is compared against several past instances per track.)
    #
    # "mean":
    #   Average of all candidate scores. Simple and reliable.
    #   REQUIRED when using euclidean_dist (unbounded, unnormalised scores).
    #   This is the correct choice for fixed_window + euclidean_dist.
    #
    # "max":
    #   Best score in the window. Equivalent to robust_quantile at 1.0.
    #
    # "robust_quantile":
    #   Uses the Nth quantile of scores (set by --robust_best_instance).
    #   Designed for NORMALISED scores (oks, cosine_sim) to be robust to outliers.
    #   DO NOT use with euclidean_dist — unbounded raw distances produce
    #   unreliable quantiles and can crash with empty candidate arrays.
    "--scoring_reduction", "mean",
 
 
    # -------------------------------------------------------------------------
    # OPTICAL FLOW
    # -------------------------------------------------------------------------
    # Optical flow tracks pixel motion between consecutive frames and shifts
    # each candidate's predicted pose to where the animal is likely to appear
    # next. This bridges gaps where the pose model misses a detection, reducing
    # track breaks without needing to raise the tracking window size further.
 
    # Size of the local pixel patch (in pixels) used to estimate motion at each
    # pyramid level. Should be smaller than the animal body size.
    # If your animal is ~30px wide, keep this at 13–15px.
    # TOO LARGE → flow bleeds across animal boundaries, incorrect shifts.
    # TOO SMALL → not enough texture to compute reliable flow.
    "--of_window_size", "13",
 
    # Number of image pyramid levels for optical flow computation.
    # Higher = captures larger motions between frames (fast animals).
    # Lower  = faster computation, sufficient for slow animals.
    # Typical range: 2–4.
    "--of_max_levels", "3",
 
    # Scale factor applied to frames before computing optical flow.
    # LOWER = faster computation, but loses fine detail.
    # HIGHER = more accurate flow but slower.
    # Note: this scales the raw video frame, independent of model input scale.
    # For small fast insects, values between 0.75–1.0 are recommended.
    "--of_img_scale", "0.75",
 
 
    # -------------------------------------------------------------------------
    # QUALITY GATES — control what gets kept vs discarded
    # -------------------------------------------------------------------------
    # IMPORTANT: if these thresholds are too strict, they can silently drop ALL
    # instances in a single frame — leaving the Hungarian matcher with an empty
    # cost matrix and causing a "cost matrix is infeasible" crash. If you see
    # that error, lower these values before changing anything else.
 
    # Minimum number of keypoints an instance must have to START a new track.
    # Prevents single-keypoint ghost detections from spawning new track IDs.
    # With a 3-node skeleton: 2 means at least 2 nodes must be found.
    # Set to 1 if animals are frequently partially visible (occlusion/edge of frame)
    # to prevent the tracker from treating a reappearing animal as a brand-new one.
    "--min_new_track_points", "1",
 
    # Minimum number of keypoints an instance must have to MATCH an existing track.
    # Keeping this at 1 allows a partially-detected animal (e.g. only thorax
    # visible during occlusion) to still re-match its original track rather
    # than being dropped and spawning a new ID when fully visible again.
    "--min_match_points", "1",
 
    # Minimum number of valid keypoint peaks for an instance to survive after
    # inference, before tracking even begins. This is the earliest filter applied.
    # Instances below this count are dropped before the tracker ever sees them.
    # Set to 1 to ensure partially-visible animals reach the tracker at all.
    "--min_instance_peaks", "1",
 
 
    # -------------------------------------------------------------------------
    # DUPLICATE SUPPRESSION (NMS — Non-Maximum Suppression)
    # -------------------------------------------------------------------------
    # Removes duplicate overlapping detections before tracking sees them.
    # Useful when the centroid model fires multiple times on the same animal.
 
    # Enable overlap filtering.
    "--filter_overlapping",
 
    # Method to measure overlap between two instances.
    # "iou" (Intersection over Union) is the standard choice.
    "--filter_overlapping_method", "iou",
 
    # If two instances overlap by more than this fraction (0.0–1.0), the
    # lower-scoring one is dropped.
    # TOO LOW  → real animals suppressed when they are close to each other.
    # TOO HIGH → genuine duplicates on the same animal survive into tracking.
    # Typical range: 0.5–0.8. For dense groups, lean higher to avoid suppressing
    # nearby-but-distinct animals.
    "--filter_overlapping_threshold", "0.75",
 
    # Drop any instance whose AVERAGE keypoint confidence is below this value.
    # Catches detections where the model found something but wasn't confident
    # about any specific keypoint — typical of background false positives.
    # TOO HIGH → real but uncertain detections dropped, causing track breaks.
    # Typical range: 0.05–0.2. Start low; raise only if you see ghost tracks.
    "--filter_min_mean_node_score", "0.1",
 
    # Drop any instance whose OVERALL detection confidence (from the centroid
    # model) is below this value. This is a different scale to the per-node
    # score above — the centroid model outputs a single instance-level score.
    # TOO HIGH → animals detected but discarded before reaching the tracker,
    #            causing the same track-break problem as peak_threshold being
    #            too high.
    # Typical range: 0.05–0.15. Keep at or below filter_min_mean_node_score.
    "--filter_min_instance_score", "0.1",
]
# ============================================================
# GLOBALS
# ============================================================

_stop_requested: bool = False


def _sig_handler(sig, frame) -> None:
    """Catch Ctrl-C and set a flag so workers finish gracefully."""
    global _stop_requested
    _stop_requested = True
    print("\n[MAIN] Ctrl-C received – finishing current jobs then stopping.\n")


signal.signal(signal.SIGINT, _sig_handler)


# ============================================================
# LOGGING
# ============================================================

def _write_global_log(main_dir: Path, message: str) -> None:
    """Append a timestamped line to the pipeline-level log file."""
    ts = datetime.now().isoformat(timespec="seconds")
    log_path = main_dir / ".pipeline" / "logs" / "sleap_batch.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as fh:
        fh.write(f"[{ts}] {message}\n")


def _safe_print(msg: str, pbar=None) -> None:
    """Print without interleaving with tqdm output."""
    if pbar:
        pbar.write(msg)
    else:
        print(msg)


# ============================================================
# WORKER
# ============================================================

def _run_one_video(
    main_dir: Path,
    vid_folder_name: str,
    vid_path: Path,
    centroid_model: Path,
    instance_model: Path,
) -> dict:
    """
    Run sleap-track for a single video file.

    Returns a dict with keys:
      status  – "done" | "skipped" | "error" | "stopped"
      video   – relative path string (for display)
      msg     – error message (only on "error")
      log_file– path to the per-video log (only on "error")
    """
    if _stop_requested:
        return {"status": "stopped", "video": str(vid_path.name)}

    # ---- Build output paths ------------------------------------------------
    # Mirror the source tree under <vid_folder>_sleap_analysed/
    top_output_dir = main_dir / f"{vid_folder_name}_sleap_analysed"

    try:
        rel_path = vid_path.relative_to(main_dir / vid_folder_name)
    except ValueError:
        # Fallback: flat layout, just use the filename
        rel_path = Path(vid_path.name)

    output_dir = top_output_dir / rel_path.parent
    output_dir.mkdir(parents=True, exist_ok=True)

    output_slp  = output_dir / f"{vid_path.stem}.predictions.slp"
    vid_log     = output_dir / f"{vid_path.stem}_sleap.log"

    # ---- Resume logic ------------------------------------------------------
    if output_slp.exists() and output_slp.stat().st_size > 0:
        return {"status": "skipped", "video": str(rel_path)}

    # ---- Build CLI command -------------------------------------------------
    cmd = [
        *SLEAP_CMD,
        "-i", str(vid_path),
        "-m", str(centroid_model),
        "-m", str(instance_model),
        *SLEAP_ARGS,
        "-o", str(output_slp),
    ]

    env = os.environ.copy()
    # Device selection is handled by --device auto in SLEAP_ARGS above.
    # No environment variable overrides needed.

    # ---- Execute -----------------------------------------------------------
    try:
        with open(vid_log, "w", encoding="utf-8") as log_fh:
            log_fh.write(f"START : {datetime.now()}\n")
            log_fh.write(f"CMD   : {' '.join(cmd)}\n\n")
            log_fh.flush()

            proc = subprocess.Popen(
                cmd,
                stdout=log_fh,
                stderr=subprocess.STDOUT,
                text=True,
                env=env,
            )
            proc.wait()

        if proc.returncode != 0:
            return {
                "status": "error",
                "video": str(rel_path),
                "msg": f"Return code {proc.returncode}",
                "log_file": str(vid_log),
            }

    except Exception as exc:
        return {
            "status": "error",
            "video": str(rel_path),
            "msg": str(exc),
            "log_file": str(vid_log),
        }

    return {"status": "done", "video": str(rel_path)}


# ============================================================
# MAIN
# ============================================================

def main() -> None:
    if len(sys.argv) < 5:
        print(
            "Usage: python run_sleap_batch.py "
            "CENTROID_MODEL INSTANCE_MODEL MAIN_DIR vid1 [vid2 ...]\n"
            "\n"
            "  CENTROID_MODEL   Path to trained centroid model folder\n"
            "  INSTANCE_MODEL   Path to trained instance model folder\n"
            "  MAIN_DIR         Parent directory containing video date-folders\n"
            "  vid1 [vid2 ...]  Video date-folder names to process\n"
        )
        sys.exit(1)

    centroid_model = Path(sys.argv[1]).resolve()
    instance_model = Path(sys.argv[2]).resolve()
    main_dir       = Path(sys.argv[3]).resolve()
    target_folders = sys.argv[4:]

    # ---- Validate inputs ---------------------------------------------------
    if not centroid_model.exists():
        sys.exit(f"ERROR: Centroid model not found: {centroid_model}")
    if not instance_model.exists():
        sys.exit(f"ERROR: Instance model not found: {instance_model}")
    if not main_dir.exists():
        sys.exit(f"ERROR: Main directory not found: {main_dir}")

    print(f"[BATCH] Main dir      : {main_dir}")
    print(f"[BATCH] Centroid model: {centroid_model}")
    print(f"[BATCH] Instance model: {instance_model}")
    print(f"[BATCH] Max parallel  : {MAX_PARALLEL}")
    _write_global_log(main_dir, f"START BATCH | parallel={MAX_PARALLEL}")

    # ---- Collect tasks (video file, source folder name) --------------------
    tasks: list[tuple[str, Path]] = []

    for folder_name in target_folders:
        folder_path = main_dir / folder_name
        if not folder_path.exists():
            print(f"[WARN] Folder not found, skipping: {folder_name}")
            continue

        found = sorted(
            (
                v for v in folder_path.rglob("*")
                if v.is_file()
                and v.suffix.lower().lstrip(".") in VIDEO_EXTENSIONS
            ),
            key=lambda p: str(p),
        )

        if not found:
            print(f"[WARN] No video files found in: {folder_path}")

        for v in found:
            tasks.append((folder_name, v))

    if not tasks:
        sys.exit("[BATCH] No tasks found. Check your folder names and video extensions.")

    print(f"[BATCH] Tasks to process: {len(tasks)}")

    # ---- Dispatch ----------------------------------------------------------
    counters = {"done": 0, "skipped": 0, "error": 0}

    with ThreadPoolExecutor(max_workers=MAX_PARALLEL) as pool:
        futures = {
            pool.submit(
                _run_one_video, main_dir, folder_name, vid_path,
                centroid_model, instance_model
            ): vid_path
            for folder_name, vid_path in tasks
        }

        pbar = tqdm(total=len(tasks), unit="vid", dynamic_ncols=True) if TQDM_AVAILABLE else None

        try:
            for fut in as_completed(futures):
                res = fut.result()
                status = res["status"]
                counters[status] = counters.get(status, 0) + 1

                if pbar:
                    pbar.update(1)

                if status == "done":
                    _safe_print(f"[DONE]    {res['video']}", pbar)
                    _write_global_log(main_dir, f"DONE: {res['video']}")

                elif status == "skipped":
                    _safe_print(f"[SKIP]    {res['video']}", pbar)

                elif status == "error":
                    _safe_print(f"[ERROR]   {res['video']} – {res.get('msg', '?')}", pbar)
                    _safe_print(f"          Log: {res.get('log_file', 'n/a')}", pbar)
                    _write_global_log(main_dir, f"ERROR: {res['video']} | {res.get('msg')}")

                if _stop_requested:
                    _safe_print("[BATCH] Stop requested – cancelling pending jobs.", pbar)
                    pool.shutdown(wait=False, cancel_futures=True)
                    break

        except KeyboardInterrupt:
            _safe_print("[BATCH] Interrupted.", pbar)
            pool.shutdown(wait=False)

        finally:
            if pbar:
                pbar.close()

    print(
        f"\n[BATCH] Finished. "
        f"Done: {counters.get('done', 0)}  "
        f"Skipped: {counters.get('skipped', 0)}  "
        f"Errors: {counters.get('error', 0)}"
    )
    print(f"[BATCH] Global log: {main_dir / '.pipeline' / 'logs' / 'sleap_batch.log'}")


if __name__ == "__main__":
    main()
