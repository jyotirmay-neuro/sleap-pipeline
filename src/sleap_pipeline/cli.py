"""CLI entry point and pipeline orchestrator.

Usage::

    sleap-pipeline <main_dir> <video_folder> [OPTIONS]
    python -m sleap_pipeline <main_dir> <video_folder> [OPTIONS]

Options::

    --step N          Run only step N (1-11)
    --from-step N     Start from step N
    --to-step N       Run through step N
    --force           Overwrite existing results
    --config PATH     Config file path
    --init-config     Copy default config to current directory
    --list-steps      Show all steps and current status
    --validate        Check prerequisites without running
    --check-deps      Check all dependency status and exit
    --build-ext       Build optional Cython extensions
"""

import argparse
import json
import logging
import shutil
import sys
import traceback
from pathlib import Path

from sleap_pipeline import __version__
from sleap_pipeline.config import CONFIG_FILENAME, DEFAULTS, load_config, archive_config
from sleap_pipeline.pipeline_state import STEP_NAMES, PipelineState
from sleap_pipeline.utils import get_logger, make_output_dirs


def main(argv=None) -> int:
    args = _parse_args(argv)

    # --init-config: copy default config and exit
    if args.init_config:
        return _init_config()

    # --check-deps: show dependency status and exit
    if args.check_deps:
        return _check_deps()

    # --build-ext: build Cython extensions and exit
    if args.build_ext:
        return _build_ext()

    if not args.main_dir or not args.video_folder:
        print("Error: main_dir and video_folder are required.\n"
              "Run with --help for usage.", file=sys.stderr)
        return 1

    main_dir = Path(args.main_dir).resolve()
    video_folder_name = args.video_folder
    video_folder = main_dir / video_folder_name

    if not main_dir.exists():
        print(f"Error: main_dir does not exist: {main_dir}", file=sys.stderr)
        return 1

    # Output directory
    output_dir = main_dir / f"{video_folder_name}_pipeline"
    output_dir.mkdir(parents=True, exist_ok=True)
    dirs = make_output_dirs(output_dir)

    # Logging
    log_file = dirs["logs"] / "pipeline.log"
    logger = get_logger("sleap_pipeline", log_file)
    logging.getLogger().handlers = logger.handlers
    logging.getLogger().setLevel(logging.INFO)

    # Config
    cfg_search = Path(args.config).parent if args.config else main_dir
    cfg = load_config(cfg_search)
    archive_config(cfg_search, output_dir)

    # Pipeline state
    state = PipelineState(output_dir, session_id=video_folder_name)

    # --list-steps
    if args.list_steps:
        state.print_status()
        return 0

    # Determine step range
    from_step, to_step = 1, 11
    if args.step:
        from_step = to_step = args.step
    if args.from_step:
        from_step = args.from_step
    if args.to_step:
        to_step = args.to_step

    # --list-variables
    if args.list_variables:
        return _list_variables(output_dir, cfg)

    # --validate
    if args.validate:
        return _validate(state, from_step, to_step)

    logging.info(f"sleap-pipeline v{__version__}")
    logging.info(f"Session: {video_folder_name}")
    logging.info(f"Output:  {output_dir}")
    logging.info(f"Steps:   {from_step} -> {to_step}")

    # Run pipeline
    return _run_pipeline(
        state, cfg, main_dir, video_folder, output_dir, dirs,
        from_step, to_step, args.force)


def _run_pipeline(state, cfg, main_dir, video_folder, output_dir, dirs,
                  from_step, to_step, force) -> int:
    """Execute pipeline steps in sequence."""

    # Shared state between steps
    ctx = _PipelineContext(
        cfg=cfg, main_dir=main_dir, video_folder=video_folder,
        output_dir=output_dir, dirs=dirs)

    step_funcs = {
        1: _step01, 2: _step02, 3: _step03, 4: _step04,
        5: _step05, 6: _step06, 7: _step07, 8: _step08,
        9: _step09, 10: _step10, 11: _step11,
    }

    for step_num in range(from_step, to_step + 1):
        step_name = STEP_NAMES[step_num - 1]
        status = state.get_status(step_name)

        if status == "complete" and not force:
            logging.info(f"Step {step_num}: {step_name} — already complete, skipping")
            continue

        # Check prerequisites
        missing = state.validate_prerequisites(step_name)
        if missing and not force:
            logging.error(
                f"Step {step_num}: prerequisites not met: "
                f"{', '.join(missing)}")
            return 1

        logging.info(f"{'='*60}")
        logging.info(f"Step {step_num}: {step_name}")
        logging.info(f"{'='*60}")

        state.mark_running(step_name)
        try:
            outputs = step_funcs[step_num](ctx, state)
            state.mark_complete(step_name, outputs=outputs)
            logging.info(f"Step {step_num}: complete")
        except Exception as exc:
            state.mark_failed(step_name, str(exc))
            logging.error(f"Step {step_num} FAILED: {exc}")
            logging.error(traceback.format_exc())
            return 1

    logging.info("Pipeline finished successfully.")
    state.print_status()
    return 0


class _PipelineContext:
    """Mutable bag of state passed between steps."""

    def __init__(self, cfg, main_dir, video_folder, output_dir, dirs):
        self.cfg = cfg
        self.main_dir = main_dir
        self.video_folder = video_folder
        self.output_dir = output_dir
        self.dirs = dirs
        # Populated by steps
        self.analysis_config = None
        self.merged_video = None
        self.chunk_videos = None
        self.frame_remap = None
        self.slp_files = None
        self.shortened_tracks = None
        self.node_names = None
        self.full_tracks = None
        self.transform = None
        self.fps = None
        self.zones = []
        self.objects = []

    def _load_analysis_config(self):
        """Load analysis config if not already loaded."""
        if self.analysis_config is None:
            cfg_path = self.output_dir / "analysis_config.json"
            if cfg_path.exists():
                with open(cfg_path) as fh:
                    self.analysis_config = json.load(fh)
                self.fps = self.analysis_config.get(
                    "fps", self.cfg["tracking"]["fps_fallback"])
                self.zones = self.analysis_config.get("zones", [])
                self.objects = self.analysis_config.get("objects", [])

    def _load_transform(self):
        """Build CoordTransform from analysis config."""
        if self.transform is None:
            from sleap_pipeline.coord_transform import CoordTransform
            self._load_analysis_config()
            ac = self.analysis_config or {}
            crop = ac.get("crop_region")
            img_w = ac.get("image_width", 0)
            img_h = ac.get("image_height", 0)
            if crop:
                self.transform = CoordTransform.from_crop_region(
                    crop, img_w, img_h)
            else:
                self.transform = CoordTransform(no_crop=True,
                                                img_w=img_w, img_h=img_h)

    def _load_frame_remap(self):
        """Load frame remap from disk if not in memory."""
        if self.frame_remap is None:
            from sleap_pipeline.frame_remap import FrameRemap
            remap_path = self.output_dir / "data" / "frame_remap.json"
            if remap_path.exists():
                self.frame_remap = FrameRemap.load(remap_path)

    def _load_shortened_tracks(self):
        """Load shortened tracks from HDF5 if not in memory."""
        if self.shortened_tracks is None:
            from sleap_pipeline.io_utils import load_hdf5_tracks
            h5 = self.output_dir / "data" / "stitched_shortened_tracks.h5"
            if h5.exists():
                self.shortened_tracks, meta = load_hdf5_tracks(h5)
                self.node_names = meta.get("node_names")

    def _load_full_tracks(self):
        """Load full-length tracks from HDF5 if not in memory."""
        if self.full_tracks is None:
            from sleap_pipeline.io_utils import load_hdf5_tracks
            h5 = self.output_dir / "data" / "full_length_tracks.h5"
            if h5.exists():
                self.full_tracks, _ = load_hdf5_tracks(h5)

    def _find_merged_video(self):
        if self.merged_video is None:
            p = self.output_dir / "videos" / "merged_cropped.mp4"
            if p.exists():
                self.merged_video = p

    def _find_chunk_videos(self):
        if self.chunk_videos is None:
            from sleap_pipeline.steps.step03_motion_detect import _find_chunks
            vdir = self.output_dir / "videos"
            self.chunk_videos = _find_chunks(vdir, "motion_shortened")
            if not self.chunk_videos:
                self._find_merged_video()
                if self.merged_video:
                    self.chunk_videos = [self.merged_video]

    def _find_slp_files(self):
        if self.slp_files is None:
            pred_dir = self.output_dir / "sleap_predictions"
            if pred_dir.exists():
                self.slp_files = sorted(pred_dir.glob("*.predictions.slp"))


# ── Step implementations ────────────────────────────────────────────────────

def _step01(ctx: _PipelineContext, state: PipelineState):
    from sleap_pipeline.steps import step01_roi_selection
    first_vid = _find_first_video(ctx.video_folder)
    cfg_path = step01_roi_selection.run(
        first_vid, ctx.output_dir,
        vid_id=ctx.video_folder.name)
    ctx._load_analysis_config()
    return [str(cfg_path)]


def _step02(ctx: _PipelineContext, state: PipelineState):
    from sleap_pipeline.steps import step02_merge_crop
    ctx._load_analysis_config()
    crop = (ctx.analysis_config or {}).get("crop_region")
    merged = step02_merge_crop.run(
        ctx.video_folder, ctx.output_dir, ctx.cfg,
        crop_region=crop)
    ctx.merged_video = merged
    return [str(merged)]


def _step03(ctx: _PipelineContext, state: PipelineState):
    from sleap_pipeline.steps import step03_motion_detect
    ctx._find_merged_video()
    if ctx.merged_video is None:
        raise RuntimeError("No merged video found. Run Step 2 first.")
    chunks, remap = step03_motion_detect.run(
        ctx.merged_video, ctx.output_dir, ctx.cfg)
    ctx.chunk_videos = chunks
    ctx.frame_remap = remap
    return [str(p) for p in chunks]


def _step04(ctx: _PipelineContext, state: PipelineState):
    from sleap_pipeline.steps import step04_sleap_inference
    ctx._find_chunk_videos()
    if not ctx.chunk_videos:
        raise RuntimeError("No chunk videos found. Run Step 3 first.")
    slps = step04_sleap_inference.run(
        ctx.chunk_videos, ctx.output_dir, ctx.cfg)
    ctx.slp_files = slps
    return [str(p) for p in slps]


def _step05(ctx: _PipelineContext, state: PipelineState):
    from sleap_pipeline.steps import step05_sleap_to_argos
    ctx._find_slp_files()
    if not ctx.slp_files:
        raise RuntimeError("No .slp files found. Run Step 4 first.")
    csvs = step05_sleap_to_argos.run(
        ctx.slp_files, ctx.output_dir, ctx.cfg)
    return [str(p) for p in csvs]


def _step06(ctx: _PipelineContext, state: PipelineState):
    from sleap_pipeline.steps import step06_stitch_merge
    ctx._find_slp_files()
    if not ctx.slp_files:
        raise RuntimeError("No .slp files found. Run Step 4 first.")
    tracks, nodes, h5 = step06_stitch_merge.run(
        ctx.slp_files, ctx.output_dir, ctx.cfg)
    ctx.shortened_tracks = tracks
    ctx.node_names = nodes
    return [str(h5)]


def _step07(ctx: _PipelineContext, state: PipelineState):
    from sleap_pipeline.steps import step07_reconstruct
    ctx._load_shortened_tracks()
    ctx._load_frame_remap()
    ctx._load_transform()
    ctx._find_merged_video()
    if ctx.shortened_tracks is None:
        raise RuntimeError("No shortened tracks found. Run Step 6 first.")
    if ctx.frame_remap is None:
        raise RuntimeError("No frame remap found. Run Step 3 first.")
    full, h5 = step07_reconstruct.run(
        ctx.shortened_tracks, ctx.node_names, ctx.frame_remap,
        ctx.output_dir, ctx.cfg,
        transform=ctx.transform, merged_video=ctx.merged_video)
    ctx.full_tracks = full
    return [str(h5)]


def _step08(ctx: _PipelineContext, state: PipelineState):
    from sleap_pipeline.steps import step08_metrics
    ctx._load_full_tracks()
    ctx._load_shortened_tracks()
    ctx._load_transform()
    ctx._load_analysis_config()

    tracks = ctx.full_tracks if ctx.full_tracks is not None else ctx.shortened_tracks
    if tracks is None:
        raise RuntimeError("No tracks found. Run Step 6 or 7 first.")
    ctx._find_merged_video()
    fps = ctx.fps or ctx.cfg["tracking"]["fps_fallback"]

    step08_metrics.run(
        tracks, ctx.node_names, ctx.output_dir, ctx.cfg,
        ctx.transform, fps, ctx.zones, ctx.objects,
        merged_video=ctx.merged_video)
    return ["metrics + plots"]


def _step09(ctx: _PipelineContext, state: PipelineState):
    from sleap_pipeline.steps import step09_visualization
    ctx._load_shortened_tracks()
    ctx._find_chunk_videos()
    if ctx.shortened_tracks is None:
        raise RuntimeError("No shortened tracks found. Run Step 6 first.")
    vid = ctx.chunk_videos[0] if ctx.chunk_videos else None
    if vid is None:
        raise RuntimeError("No video found for visualization.")
    fps = ctx.fps or ctx.cfg["tracking"]["fps_fallback"]
    corrected, changes_made = step09_visualization.run(
        ctx.shortened_tracks, ctx.node_names, vid,
        ctx.output_dir, ctx.cfg, fps=fps)
    ctx.shortened_tracks = corrected

    if changes_made:
        # Reset cached full tracks so downstream steps use fresh data
        ctx.full_tracks = None
        _prompt_regenerate(ctx, state)

    return ["interactive correction"]


def _prompt_regenerate(ctx: _PipelineContext, state: PipelineState):
    """Ask whether to regenerate downstream outputs after track corrections."""
    print("\n" + "=" * 60)
    print("Tracks were modified during correction.")
    print("Downstream outputs (reconstruction, metrics, plots) are now stale.")
    print("=" * 60)
    print("\nOptions:")
    print("  [y] Regenerate now  (re-runs Steps 7-8)")
    print("  [n] Skip for now    (regenerate later with --from-step 7 --to-step 8 --force)")
    try:
        answer = input("\nRegenerate downstream outputs now? [y/N]: ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        answer = "n"

    if answer in ("y", "yes"):
        logging.info("Regenerating downstream outputs (Steps 7-8)...")
        try:
            state.mark_running(STEP_NAMES[6])  # step07
            outputs_7 = _step07(ctx, state)
            state.mark_complete(STEP_NAMES[6], outputs=outputs_7)
            logging.info("Step 7 (reconstruct): complete")

            state.mark_running(STEP_NAMES[7])  # step08
            outputs_8 = _step08(ctx, state)
            state.mark_complete(STEP_NAMES[7], outputs=outputs_8)
            logging.info("Step 8 (metrics): complete")

            print("\nSteps 7-8 regenerated successfully.")
        except Exception as exc:
            logging.error(f"Regeneration failed: {exc}")
            print(f"\nRegeneration failed: {exc}")
            print("You can retry later with: --from-step 7 --to-step 8 --force")
    else:
        logging.info("Skipping downstream regeneration (user deferred).")
        print("\nSkipped. When ready, regenerate with:")
        print("  sleap-pipeline <main_dir> <video_folder> --from-step 7 --to-step 8 --force")


def _step10(ctx: _PipelineContext, state: PipelineState):
    from sleap_pipeline.steps import step10_labelled_video
    ctx._load_shortened_tracks()
    ctx._load_full_tracks()
    ctx._load_transform()
    ctx._find_chunk_videos()
    ctx._find_merged_video()
    if ctx.shortened_tracks is None:
        raise RuntimeError("No shortened tracks found. Run Step 6 first.")
    vid = ctx.chunk_videos[0] if ctx.chunk_videos else ctx.merged_video
    fps = ctx.fps or ctx.cfg["tracking"]["fps_fallback"]
    gen_full = ctx.cfg.get("pipeline", {}).get("generate_full_length_video", False)
    outputs = step10_labelled_video.run(
        ctx.shortened_tracks, ctx.node_names, vid,
        ctx.output_dir, ctx.cfg, ctx.transform, fps,
        generate_full=gen_full,
        full_tracks=ctx.full_tracks,
        full_video=ctx.merged_video)
    return [str(p) for p in outputs]


def _step11(ctx: _PipelineContext, state: PipelineState):
    from sleap_pipeline.steps import step11_notebook
    vid_id = ctx.video_folder.name if ctx.video_folder else ""
    nb_path = step11_notebook.run(ctx.output_dir, ctx.cfg, vid_id=vid_id)
    return [str(nb_path)]


# ── Helpers ─────────────────────────────────────────────────────────────────

def _find_first_video(video_folder: Path) -> Path:
    """Find the first video file in the folder tree."""
    exts = {".mp4", ".avi", ".mov", ".mkv"}
    # Check subdirectories first (numbered chunks)
    for sub in sorted(video_folder.iterdir()):
        if sub.is_dir():
            for f in sorted(sub.iterdir()):
                if f.is_file() and f.suffix.lower() in exts:
                    return f
    # Then direct children
    for f in sorted(video_folder.iterdir()):
        if f.is_file() and f.suffix.lower() in exts:
            return f
    raise FileNotFoundError(
        f"No video files found in {video_folder}")


def _list_variables(output_dir: Path, cfg: dict) -> int:
    """Print available metric columns for custom formula authoring."""
    import pandas as pd
    scopes = {
        "perframe": "metrics_perframe.csv",
        "summary": "session_summary.csv",
        "interanimal": "interanimal_metrics.csv",
    }
    data_dir = output_dir / "data"
    found_any = False
    for scope, filename in scopes.items():
        csv_path = data_dir / filename
        if csv_path.exists():
            cols = pd.read_csv(csv_path, nrows=0).columns.tolist()
            found_any = True
            print(f"\n── {scope} ({filename}) ── {len(cols)} columns")
            for c in sorted(cols):
                print(f"  {c}")
        else:
            print(f"\n── {scope} ── (not yet computed, run Step 8 first)")

    # Show any custom metrics already in config
    cm = cfg.get("custom_metrics", {})
    custom_count = sum(len(cm.get(s, [])) for s in ("perframe", "summary", "interanimal"))
    if custom_count:
        print(f"\n── custom metrics defined in config ── {custom_count} total")
        for scope in ("perframe", "summary", "interanimal"):
            for d in cm.get(scope, []):
                print(f"  [{scope}] {d.get('name', '?')}: {d.get('formula', '?')}")

    if not found_any:
        print("\nHint: run Step 8 first to generate metrics CSVs, "
              "then re-run --list-variables.")
    return 0


def _validate(state, from_step, to_step) -> int:
    """Check prerequisites for the requested step range."""
    all_ok = True
    for step_num in range(from_step, to_step + 1):
        step_name = STEP_NAMES[step_num - 1]
        missing = state.validate_prerequisites(step_name)
        status = state.get_status(step_name)
        if missing:
            logging.warning(
                f"Step {step_num} ({step_name}): "
                f"missing prerequisites: {', '.join(missing)}")
            all_ok = False
        else:
            logging.info(
                f"Step {step_num} ({step_name}): "
                f"prerequisites OK (status: {status})")
    return 0 if all_ok else 1


def _init_config() -> int:
    """Copy default config to current directory."""
    import yaml
    dest = Path.cwd() / CONFIG_FILENAME
    if dest.exists():
        print(f"{CONFIG_FILENAME} already exists in current directory.")
        return 1
    with open(dest, "w") as fh:
        yaml.dump(DEFAULTS, fh, default_flow_style=False, sort_keys=False)
    print(f"Default config written to {dest}")
    print("Edit this file to set your model paths and parameters.")
    return 0


def _parse_args(argv=None):
    p = argparse.ArgumentParser(
        prog="sleap-pipeline",
        description="End-to-end multi-animal tracking pipeline with SLEAP and Argos")
    p.add_argument("main_dir", nargs="?",
                   help="Parent directory containing video folders")
    p.add_argument("video_folder", nargs="?",
                   help="Video folder name within main_dir")
    p.add_argument("--step", type=int, metavar="N",
                   help="Run only step N (1-11)")
    p.add_argument("--from-step", type=int, metavar="N",
                   help="Start from step N")
    p.add_argument("--to-step", type=int, metavar="N",
                   help="Run through step N")
    p.add_argument("--force", action="store_true",
                   help="Overwrite existing results")
    p.add_argument("--config", metavar="PATH",
                   help="Config file path")
    p.add_argument("--init-config", action="store_true",
                   help="Copy default config to current directory")
    p.add_argument("--list-steps", action="store_true",
                   help="Show step status and exit")
    p.add_argument("--validate", action="store_true",
                   help="Check prerequisites without running")
    p.add_argument("--list-variables", action="store_true",
                   help="List available metric columns for custom formulas")
    p.add_argument("--check-deps", action="store_true",
                   help="Check dependency status and exit")
    p.add_argument("--build-ext", action="store_true",
                   help="Build optional Cython acceleration extensions")
    p.add_argument("--version", action="version",
                   version=f"%(prog)s {__version__}")
    return p.parse_args(argv)


def _check_deps() -> int:
    """Check and report status of all dependencies."""

    def _check(name, import_fn, extra_info=None):
        try:
            ver = import_fn()
            print(f"  [OK] {name}: {ver}")
            return True
        except Exception as e:
            hint = f" -- {extra_info}" if extra_info else ""
            print(f"  [!!] {name}: NOT FOUND{hint}")
            return False

    print(f"\nsleap-pipeline v{__version__} -- Dependency Status\n")

    # Core Python packages
    print("Core packages:")
    _check("numpy", lambda: __import__("numpy").__version__)
    _check("scipy", lambda: __import__("scipy").__version__)
    _check("pandas", lambda: __import__("pandas").__version__)
    _check("opencv", lambda: __import__("cv2").__version__)
    _check("h5py", lambda: __import__("h5py").__version__)
    _check("shapely", lambda: __import__("shapely").__version__)
    _check("matplotlib", lambda: __import__("matplotlib").__version__)

    # SLEAP I/O
    print("\nSLEAP:")
    _check("sleap-io", lambda: __import__("sleap_io").__version__)

    # SLEAP inference CLI
    print()
    try:
        import subprocess
        result = subprocess.run(
            ["sleap", "track", "--help"],
            capture_output=True, text=True, timeout=10)
        if result.returncode == 0:
            print("  [OK] sleap track CLI: available")
        else:
            print("  [!!] sleap track CLI: NOT FOUND")
            print("       Install with: pip install sleap-nn")
    except (FileNotFoundError, subprocess.TimeoutExpired):
        print("  [!!] sleap track CLI: NOT FOUND")
        print("       Install with: pip install sleap-nn")

    # Motion detection (internal)
    print("\nMotion detection:")
    from sleap_pipeline.argos import _HAS_CYTHON
    if _HAS_CYTHON:
        print("  [OK] Cython-accelerated motion detection: available")
    else:
        print("  [--] Cython acceleration: not built (using pure Python)")
        print("       Build with: sleap-pipeline --build-ext")

    # GUI
    print("\nGUI:")
    _check("napari", lambda: __import__("napari").__version__,
           "pip install napari")
    _check("magicgui", lambda: __import__("magicgui").__version__,
           "pip install magicgui")
    _check("PyQt5", lambda: __import__("PyQt5.QtCore").QtCore.PYQT_VERSION_STR,
           "pip install PyQt5")

    # External tools
    print("\nExternal tools:")
    try:
        import subprocess
        result = subprocess.run(
            ["ffmpeg", "-version"],
            capture_output=True, text=True, timeout=5)
        if result.returncode == 0:
            ver_line = result.stdout.split("\n")[0] if result.stdout else "OK"
            print(f"  [OK] FFmpeg: {ver_line.strip()}")
        else:
            print("  [!!] FFmpeg: NOT FOUND")
    except (FileNotFoundError, subprocess.TimeoutExpired):
        print("  [!!] FFmpeg: NOT FOUND")
        print("       Install from: https://ffmpeg.org/download.html")

    print()
    return 0


def _build_ext() -> int:
    """Build optional Cython extensions with user prompting."""
    from sleap_pipeline.argos.build_ext import prompt_and_build
    success = prompt_and_build()
    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())
