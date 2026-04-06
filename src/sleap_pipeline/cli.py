"""CLI entry point and pipeline orchestrator.

Usage::

    sleap-pipeline <main_dir> <video_folder> [OPTIONS]
    python -m sleap_pipeline <main_dir> <video_folder> [OPTIONS]

Modes::

    Interactive (TUI):  sleap-pipeline <main_dir> <video_folder>
    Direct (headless):  sleap-pipeline <main_dir> <video_folder> --step N
    Utility:            sleap-pipeline --check-deps / --init-config / --build-ext

Options::

    --step N          Run only step N (1–10)
    --from-step N     Start from step N
    --to-step N       Run through step N
    --force           Overwrite existing results
    --config PATH     Config file path
    --init-config     Copy default config to current directory
    --list-steps      Show all steps and current status
    --validate        Check prerequisites without running
    --check-deps      Check all dependency status and exit
    --build-ext       Build optional Cython extensions
    --no-tui          Force direct mode even without execution flags
"""

import argparse
import json
import logging
import shutil
import sys
import time
import traceback
from pathlib import Path

from sleap_pipeline import __version__
from sleap_pipeline.config import CONFIG_FILENAME, DEFAULTS, load_config, archive_config
from sleap_pipeline.pipeline_state import (
    STEP_NAMES, STEP_NUM_TO_NAME, VALID_STEP_NUMS, PipelineState,
)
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
    from_step, to_step = 1, 10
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

    # Decide mode: TUI (interactive) vs direct (headless)
    has_exec_flags = args.step or args.from_step or args.to_step or args.force
    use_tui = not has_exec_flags and not args.no_tui

    if use_tui:
        return _launch_tui(
            main_dir, video_folder, video_folder_name,
            output_dir, dirs, cfg, state)

    # Direct mode — run with rich-styled output
    from sleap_pipeline.terminal_ui import pipeline_banner
    pipeline_banner(__version__, video_folder_name, output_dir,
                    from_step, to_step)
    logging.info(f"sleap-pipeline v{__version__}")
    logging.info(f"Session: {video_folder_name}")
    logging.info(f"Output:  {output_dir}")
    logging.info(f"Steps:   {from_step} -> {to_step}")

    return _run_pipeline(
        state, cfg, main_dir, video_folder, output_dir, dirs,
        from_step, to_step, args.force)


def _launch_tui(main_dir, video_folder, video_folder_name,
                output_dir, dirs, cfg, state) -> int:
    """Launch the interactive Textual TUI."""
    from sleap_pipeline.tui.app import PipelineApp

    app = PipelineApp(
        main_dir=main_dir,
        video_folder=video_folder,
        video_folder_name=video_folder_name,
        output_dir=output_dir,
        dirs=dirs,
        cfg=cfg,
        state=state,
    )
    app.run()
    return 0


def _run_pipeline(state, cfg, main_dir, video_folder, output_dir, dirs,
                  from_step, to_step, force) -> int:
    """Execute pipeline steps in sequence (direct / headless mode)."""
    from sleap_pipeline.terminal_ui import (
        step_start_panel, step_complete_panel, step_skip_panel,
        step_fail_panel, pipeline_finished_panel,
    )

    ctx = _PipelineContext(
        cfg=cfg, main_dir=main_dir, video_folder=video_folder,
        output_dir=output_dir, dirs=dirs)

    valid_steps = [s for s in VALID_STEP_NUMS
                   if from_step <= s <= to_step]

    for step_num in valid_steps:
        step_name = STEP_NUM_TO_NAME[step_num]
        status = state.get_status(step_name)

        if status == "complete" and not force:
            step_skip_panel(step_num)
            logging.info(f"Step {step_num}: {step_name} — already complete, skipping")
            continue

        # Check prerequisites
        missing = state.validate_prerequisites(step_name)
        if missing and not force:
            logging.error(
                f"Step {step_num}: prerequisites not met: "
                f"{', '.join(missing)}")
            return 1

        step_start_panel(step_num, step_name)
        state.mark_running(step_name)
        t0 = time.time()

        try:
            outputs = run_step(ctx, state, step_num)
            elapsed = time.time() - t0
            state.mark_complete(step_name, outputs=outputs)
            step_complete_panel(step_num, elapsed)
        except Exception as exc:
            elapsed = time.time() - t0
            state.mark_failed(step_name, str(exc))
            step_fail_panel(step_num, str(exc), elapsed)
            logging.error(traceback.format_exc())
            return 1

    pipeline_finished_panel()
    state.print_status()
    return 0


# ── Step dispatcher (shared by TUI and direct mode) ────────────────────────

STEP_FUNCS = {}  # populated below after step function definitions


def run_step(ctx: "_PipelineContext", state: PipelineState,
             step_num: int, **kwargs) -> list:
    """Run a single pipeline step. Used by both TUI and direct mode."""
    return STEP_FUNCS[step_num](ctx, state, **kwargs)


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
        """Load shortened tracks from .slp if not in memory."""
        if self.shortened_tracks is None:
            from sleap_pipeline.io_utils import labels_to_numpy, load_slp
            slp = self.output_dir / "data" / "stitched_shortened_tracks.slp"
            if slp.exists():
                labels = load_slp(slp)
                self.shortened_tracks, self.node_names = labels_to_numpy(labels)
                self._shortened_labels = labels
            else:
                # Fallback to HDF5 for backwards compatibility
                from sleap_pipeline.io_utils import load_hdf5_tracks
                h5 = self.output_dir / "data" / "stitched_shortened_tracks.h5"
                if h5.exists():
                    self.shortened_tracks, meta = load_hdf5_tracks(h5)
                    self.node_names = meta.get("node_names")

    def _load_full_tracks(self):
        """Load full-length tracks from .slp if not in memory."""
        if self.full_tracks is None:
            from sleap_pipeline.io_utils import labels_to_numpy, load_slp
            slp = self.output_dir / "data" / "full_length_tracks.slp"
            if slp.exists():
                labels = load_slp(slp)
                self.full_tracks, _ = labels_to_numpy(labels)
                self._full_labels = labels
            else:
                # Fallback to HDF5 for backwards compatibility
                from sleap_pipeline.io_utils import load_hdf5_tracks
                h5 = self.output_dir / "data" / "full_length_tracks.h5"
                if h5.exists():
                    self.full_tracks, _ = load_hdf5_tracks(h5)

    def _find_merged_video(self):
        if self.merged_video is None:
            # Prefer cropped, fall back to uncropped merge
            for name in ("merged_cropped.mp4", "merged.mp4"):
                p = self.output_dir / "videos" / name
                if p.exists():
                    self.merged_video = p
                    break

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

def _step01(ctx: _PipelineContext, state: PipelineState, **kw):
    from sleap_pipeline.steps import step01_roi_selection
    first_vid = _find_first_video(ctx.video_folder)
    cfg_path = step01_roi_selection.run(
        first_vid, ctx.output_dir,
        vid_id=ctx.video_folder.name)
    ctx._load_analysis_config()
    return [str(cfg_path)]


def _step02(ctx: _PipelineContext, state: PipelineState, **kw):
    from sleap_pipeline.steps import step02_merge_crop
    ctx._load_analysis_config()
    crop = (ctx.analysis_config or {}).get("crop_region")
    merged = step02_merge_crop.run(
        ctx.video_folder, ctx.output_dir, ctx.cfg,
        crop_region=crop)
    ctx.merged_video = merged
    return [str(merged)]


def _step03(ctx: _PipelineContext, state: PipelineState, **kw):
    from sleap_pipeline.steps import step03_motion_detect
    ctx._find_merged_video()
    if ctx.merged_video is None:
        raise RuntimeError("No merged video found. Run Step 2 first.")
    chunks, remap = step03_motion_detect.run(
        ctx.merged_video, ctx.output_dir, ctx.cfg)
    ctx.chunk_videos = chunks
    ctx.frame_remap = remap
    return [str(p) for p in chunks]


def _step04(ctx: _PipelineContext, state: PipelineState, **kw):
    from sleap_pipeline.steps import step04_sleap_inference
    ctx._find_chunk_videos()
    if not ctx.chunk_videos:
        raise RuntimeError("No chunk videos found. Run Step 3 first.")
    progress_callback = kw.get("progress_callback")
    slps = step04_sleap_inference.run(
        ctx.chunk_videos, ctx.output_dir, ctx.cfg,
        progress_callback=progress_callback)
    ctx.slp_files = slps
    return [str(p) for p in slps]


def _step05(ctx: _PipelineContext, state: PipelineState, **kw):
    from sleap_pipeline.steps import step05_stitch_merge
    ctx._find_slp_files()
    ctx._find_merged_video()
    if not ctx.slp_files:
        raise RuntimeError("No .slp files found. Run Step 4 first.")
    tracks, nodes, slp = step05_stitch_merge.run(
        ctx.slp_files, ctx.output_dir, ctx.cfg,
        video_path=ctx.merged_video)
    ctx.shortened_tracks = tracks
    ctx.node_names = nodes
    return [str(slp)]


def _step06(ctx: _PipelineContext, state: PipelineState, **kw):
    from sleap_pipeline.steps import step06_reconstruct
    ctx._load_shortened_tracks()
    ctx._load_frame_remap()
    ctx._load_transform()
    ctx._find_merged_video()
    if ctx.shortened_tracks is None:
        raise RuntimeError("No shortened tracks found. Run Step 5 first.")
    if ctx.frame_remap is None:
        raise RuntimeError("No frame remap found. Run Step 3 first.")
    suffix = kw.get("suffix", "")
    full, slp = step06_reconstruct.run(
        ctx.shortened_tracks, ctx.node_names, ctx.frame_remap,
        ctx.output_dir, ctx.cfg,
        transform=ctx.transform, merged_video=ctx.merged_video,
        suffix=suffix)
    ctx.full_tracks = full
    return [str(slp)]


def _step07(ctx: _PipelineContext, state: PipelineState, **kw):
    from sleap_pipeline.steps import step07_metrics
    ctx._load_full_tracks()
    ctx._load_shortened_tracks()
    ctx._load_transform()
    ctx._load_analysis_config()

    tracks = ctx.full_tracks if ctx.full_tracks is not None else ctx.shortened_tracks
    if tracks is None:
        raise RuntimeError("No tracks found. Run Step 5 or 6 first.")
    ctx._find_merged_video()
    fps = ctx.fps or ctx.cfg["tracking"]["fps_fallback"]

    step07_metrics.run(
        tracks, ctx.node_names, ctx.output_dir, ctx.cfg,
        ctx.transform, fps, ctx.zones, ctx.objects,
        merged_video=ctx.merged_video)
    return ["metrics + plots"]


def _step08(ctx: _PipelineContext, state: PipelineState, **kw):
    from sleap_pipeline.steps import step08_visualization
    ctx._load_shortened_tracks()
    ctx._find_chunk_videos()
    if ctx.shortened_tracks is None:
        raise RuntimeError("No shortened tracks found. Run Step 5 first.")
    vid = ctx.chunk_videos[0] if ctx.chunk_videos else None
    if vid is None:
        raise RuntimeError("No video found for visualization.")
    fps = ctx.fps or ctx.cfg["tracking"]["fps_fallback"]
    slp_path = ctx.output_dir / "data" / "stitched_shortened_tracks.slp"

    corrected, changes_made, corrected_frames = step08_visualization.run(
        slp_path=slp_path,
        video_path=vid,
        output_dir=ctx.output_dir,
        cfg=ctx.cfg,
        node_names=ctx.node_names,
        tracks=ctx.shortened_tracks,
        fps=fps)
    ctx.shortened_tracks = corrected

    if changes_made:
        ctx.full_tracks = None
        _prompt_regenerate_post_edit(ctx, state)

    return ["interactive correction"]


def _prompt_regenerate_post_edit(ctx: _PipelineContext, state: PipelineState):
    """Ask whether to regenerate downstream outputs after track corrections.

    Post-edit outputs are saved with '_post_edit' suffix so the original
    pre-correction metrics and plots are preserved for comparison.
    """
    from sleap_pipeline.terminal_ui import console
    console.print()
    from rich.panel import Panel
    console.print(Panel(
        "[bold yellow]Tracks were modified during correction.[/bold yellow]\n"
        "Downstream outputs (reconstruction, metrics, plots) are now stale.\n\n"
        "[bold]Post-edit outputs will be saved alongside originals:[/bold]\n"
        "  full_length_tracks_post_edit.slp\n"
        "  metrics_perframe_post_edit.csv\n"
        "  plots/post_edit/\n\n"
        "[bold]Options:[/bold]\n"
        "  [green]y[/green] Regenerate now  (re-runs Steps 6-7 with _post_edit suffix)\n"
        "  [dim]n[/dim] Skip for now    (regenerate later with "
        "--from-step 6 --to-step 7 --force)",
        title="Track Correction — Post-Edit", border_style="yellow", width=70))

    try:
        answer = input("\nRegenerate post-edit outputs now? [y/N]: ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        answer = "n"

    if answer in ("y", "yes"):
        logging.info("Regenerating post-edit outputs (Steps 6-7)...")
        try:
            # Step 6 with post_edit suffix
            from sleap_pipeline.steps import step06_reconstruct
            ctx._load_frame_remap()
            ctx._load_transform()
            ctx._find_merged_video()
            full, slp = step06_reconstruct.run(
                ctx.shortened_tracks, ctx.node_names, ctx.frame_remap,
                ctx.output_dir, ctx.cfg,
                transform=ctx.transform, merged_video=ctx.merged_video,
                suffix="_post_edit")
            ctx.full_tracks = full
            logging.info("Step 6 (reconstruct post-edit): complete")

            # Step 7 with post_edit suffix
            from sleap_pipeline.steps import step07_metrics
            ctx._load_analysis_config()
            fps = ctx.fps or ctx.cfg["tracking"]["fps_fallback"]
            step07_metrics.run(
                ctx.full_tracks, ctx.node_names, ctx.output_dir, ctx.cfg,
                ctx.transform, fps, ctx.zones, ctx.objects,
                merged_video=ctx.merged_video,
                suffix="_post_edit")
            logging.info("Step 7 (metrics post-edit): complete")

            console.print(
                "\n[green]Post-edit Steps 6-7 complete.[/green]\n"
                "[dim]Compare pre- and post-edit outputs to assess "
                "correction impact.[/dim]")
        except Exception as exc:
            logging.error(f"Post-edit regeneration failed: {exc}")
            console.print(f"\n[red]Regeneration failed: {exc}[/red]")
            console.print("[dim]You can retry later with: "
                          "--from-step 7 --to-step 8 --force[/dim]")
    else:
        logging.info("Skipping post-edit regeneration (user deferred).")
        console.print("\n[dim]Skipped. When ready, regenerate with:[/dim]")
        console.print("[dim]  sleap-pipeline <main_dir> <video_folder> "
                      "--from-step 6 --to-step 7 --force[/dim]")


def _step09(ctx: _PipelineContext, state: PipelineState, **kw):
    from sleap_pipeline.steps import step09_labelled_video
    ctx._load_shortened_tracks()
    ctx._load_full_tracks()
    ctx._load_transform()
    ctx._find_chunk_videos()
    ctx._find_merged_video()
    if ctx.shortened_tracks is None:
        raise RuntimeError("No shortened tracks found. Run Step 5 first.")
    vid = ctx.chunk_videos[0] if ctx.chunk_videos else ctx.merged_video
    fps = ctx.fps or ctx.cfg["tracking"]["fps_fallback"]
    gen_full = ctx.cfg.get("pipeline", {}).get("generate_full_length_video", False)
    outputs = step09_labelled_video.run(
        ctx.shortened_tracks, ctx.node_names, vid,
        ctx.output_dir, ctx.cfg, ctx.transform, fps,
        generate_full=gen_full,
        full_tracks=ctx.full_tracks,
        full_video=ctx.merged_video)
    return [str(p) for p in outputs]


def _step10(ctx: _PipelineContext, state: PipelineState, **kw):
    from sleap_pipeline.steps import step10_notebook
    vid_id = ctx.video_folder.name if ctx.video_folder else ""
    nb_path = step10_notebook.run(ctx.output_dir, ctx.cfg, vid_id=vid_id)
    return [str(nb_path)]


# Register step functions
STEP_FUNCS = {
    1: _step01, 2: _step02, 3: _step03, 4: _step04, 5: _step05,
    6: _step06, 7: _step07, 8: _step08, 9: _step09, 10: _step10,
}


# ── Helpers ─────────────────────────────────────────────────────────────────

def _find_first_video(video_folder: Path) -> Path:
    """Find the first video file in the folder tree."""
    exts = {".mp4", ".avi", ".mov", ".mkv"}
    for sub in sorted(video_folder.iterdir()):
        if sub.is_dir():
            for f in sorted(sub.iterdir()):
                if f.is_file() and f.suffix.lower() in exts:
                    return f
    for f in sorted(video_folder.iterdir()):
        if f.is_file() and f.suffix.lower() in exts:
            return f
    raise FileNotFoundError(
        f"No video files found in {video_folder}")


def _list_variables(output_dir: Path, cfg: dict) -> int:
    """Print available metric columns for custom formula authoring."""
    import pandas as pd
    from sleap_pipeline.terminal_ui import console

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
            console.print(f"\n[bold cyan]{scope}[/bold cyan] "
                          f"[dim]({filename}) \u2014 {len(cols)} columns[/dim]")
            for c in sorted(cols):
                console.print(f"  {c}")
        else:
            console.print(f"\n[bold cyan]{scope}[/bold cyan] "
                          f"[dim]\u2014 not yet computed, run Step 8 first[/dim]")

    cm = cfg.get("custom_metrics", {})
    custom_count = sum(len(cm.get(s, [])) for s in ("perframe", "summary", "interanimal"))
    if custom_count:
        console.print(f"\n[bold cyan]custom metrics[/bold cyan] "
                      f"[dim]\u2014 {custom_count} defined in config[/dim]")
        for scope in ("perframe", "summary", "interanimal"):
            for d in cm.get(scope, []):
                console.print(f"  [{scope}] {d.get('name', '?')}: "
                              f"{d.get('formula', '?')}")

    if not found_any:
        console.print("\n[dim]Hint: run Step 8 first to generate metrics CSVs, "
                      "then re-run --list-variables.[/dim]")
    return 0


def _validate(state, from_step, to_step) -> int:
    """Check prerequisites for the requested step range."""
    all_ok = True
    for step_num in [s for s in VALID_STEP_NUMS
                     if from_step <= s <= to_step]:
        step_name = STEP_NUM_TO_NAME[step_num]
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
    from sleap_pipeline.terminal_ui import console
    dest = Path.cwd() / CONFIG_FILENAME
    if dest.exists():
        console.print(f"[yellow]{CONFIG_FILENAME} already exists in "
                      f"current directory.[/yellow]")
        return 1
    with open(dest, "w") as fh:
        yaml.dump(DEFAULTS, fh, default_flow_style=False, sort_keys=False)
    console.print(f"[green]\u2713[/green] Default config written to {dest}")
    console.print("[dim]Edit this file to set your model paths and "
                  "parameters.[/dim]")
    return 0


def _parse_args(argv=None):
    p = argparse.ArgumentParser(
        prog="sleap-pipeline",
        description="End-to-end multi-animal pose tracking pipeline with SLEAP")
    p.add_argument("main_dir", nargs="?",
                   help="Parent directory containing video folders")
    p.add_argument("video_folder", nargs="?",
                   help="Video folder name within main_dir")
    p.add_argument("--step", type=int, metavar="N",
                   help="Run only step N (1-10)")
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
    p.add_argument("--no-tui", action="store_true",
                   help="Force direct (headless) mode")
    p.add_argument("--version", action="version",
                   version=f"%(prog)s {__version__}")
    return p.parse_args(argv)


def _check_deps() -> int:
    """Check and report status of all dependencies."""
    from sleap_pipeline.terminal_ui import (
        deps_table_start, deps_row_ok, deps_row_fail, deps_row_info,
        deps_table_print,
    )

    table = deps_table_start(__version__)

    def _check(name, import_fn, extra_info=None):
        try:
            ver = import_fn()
            deps_row_ok(table, name, str(ver))
            return True
        except Exception:
            deps_row_fail(table, name, extra_info or "")
            return False

    # Core Python packages
    _check("numpy", lambda: __import__("numpy").__version__)
    _check("scipy", lambda: __import__("scipy").__version__)
    _check("pandas", lambda: __import__("pandas").__version__)
    _check("opencv", lambda: __import__("cv2").__version__)
    _check("h5py", lambda: __import__("h5py").__version__)
    _check("shapely", lambda: __import__("shapely").__version__)
    _check("matplotlib", lambda: __import__("matplotlib").__version__)
    _check("rich", lambda: __import__("rich").__version__)
    _check("textual", lambda: __import__("textual").__version__)

    # SLEAP I/O
    _check("sleap-io", lambda: __import__("sleap_io").__version__)

    # SLEAP inference CLI
    try:
        import subprocess
        result = subprocess.run(
            ["sleap", "track", "--help"],
            capture_output=True, text=True, timeout=10)
        if result.returncode == 0:
            deps_row_ok(table, "sleap track CLI", "available")
        else:
            deps_row_fail(table, "sleap track CLI", "pip install sleap-nn")
    except (FileNotFoundError, subprocess.TimeoutExpired):
        deps_row_fail(table, "sleap track CLI", "pip install sleap-nn")

    # Motion detection
    from sleap_pipeline.argos import _HAS_CYTHON
    if _HAS_CYTHON:
        deps_row_ok(table, "Cython motion detection", "available")
    else:
        deps_row_info(table, "Cython acceleration",
                      "not built (sleap-pipeline --build-ext)")

    # GUI
    _check("napari", lambda: __import__("napari").__version__,
           "pip install napari")
    _check("magicgui", lambda: __import__("magicgui").__version__,
           "pip install magicgui")
    _check("PyQt5", lambda: __import__("PyQt5.QtCore").QtCore.PYQT_VERSION_STR,
           "pip install PyQt5")

    # Timestamp OCR
    _check("pytesseract", lambda: __import__("pytesseract").__version__,
           "pip install pytesseract")
    try:
        import pytesseract as _pyt
        ver = _pyt.get_tesseract_version()
        deps_row_ok(table, "Tesseract-OCR engine", str(ver))
    except Exception:
        deps_row_fail(table, "Tesseract-OCR engine",
                      "conda install tesseract -c conda-forge")

    # External tools
    try:
        import subprocess
        result = subprocess.run(
            ["ffmpeg", "-version"],
            capture_output=True, text=True, timeout=5)
        if result.returncode == 0:
            ver_line = result.stdout.split("\n")[0] if result.stdout else "OK"
            deps_row_ok(table, "FFmpeg", ver_line.strip())
        else:
            deps_row_fail(table, "FFmpeg", "ffmpeg.org/download.html")
    except (FileNotFoundError, subprocess.TimeoutExpired):
        deps_row_fail(table, "FFmpeg", "ffmpeg.org/download.html")

    deps_table_print(table)
    return 0


def _build_ext() -> int:
    """Build optional Cython extensions with user prompting."""
    from sleap_pipeline.argos.build_ext import prompt_and_build
    success = prompt_and_build()
    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())
