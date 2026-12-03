"""CLI entry point and pipeline orchestrator.

Usage::

    sleap-pipeline <exp_dir> [OPTIONS]
    python -m sleap_pipeline <exp_dir> [OPTIONS]

Modes::

    Interactive (TUI):  sleap-pipeline <exp_dir>
    Direct (headless):  sleap-pipeline <exp_dir> --video <sel> [--step N]
    Utility:            sleap-pipeline --check-deps / --init-config / --build-ext

Experiment setup::

    sleap-pipeline --new <path> --name <name>
    sleap-pipeline <exp> --add-video <src> --condition <cond> --rep <n>
    sleap-pipeline <exp> --edit-config

Run options::

    --video SEL       Video selection: all | vid01 | cond=ctrl | cond=ctrl,rep=1
    --step N          Run only step N (1-8)
    --from-step N     Start from step N
    --to-step N       Run through step N
    --force           Re-run steps even if complete
    --serial          Disable parallel execution
    --max-parallel N  Max parallel workers (default: 2)
    --config PATH     Config file path

Utilities::

    --list-steps      Show step status for selected video(s)
    --list-variables  List metric columns for custom formulas
    --audit-report    Generate pipeline audit report
    --aggregate       Build cross-video aggregate metrics
    --open-notebook   Open notebook (video ID or "experiment")
    --init-config     Copy default config to current directory
    --check-deps      Check dependency status and exit
    --build-ext       Build optional Cython extensions
    --list-blocks     Show personal notebook blocks
    --list-reference  Show shipped reference analysis scripts
    --add-block NAME  Copy reference script to personal blocks dir
"""

import argparse
import json
import logging
import shutil
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

from sleap_pipeline import __version__
from sleap_pipeline.config import (
    CONFIG_FILENAME, DEFAULTS, ConfigManager, load_config, archive_config,
)
from sleap_pipeline.config_validator import (
    validate_step_config, get_step_config_values,
)
from sleap_pipeline.pipeline_state import (
    STEP_NAMES, STEP_NUM_TO_NAME, VALID_STEP_NUMS, PipelineState,
)
from sleap_pipeline.run_manager import RunManager
from sleap_pipeline.utils import get_logger, make_output_dirs


def main(argv=None) -> int:
    args = _parse_args(argv)

    # ── Utility flags (exp-independent) ────────────────────────────────────
    if args.init_config:
        return _init_config()
    if args.check_deps:
        return _check_deps()
    if args.build_ext:
        return _build_ext()
    if args.list_blocks:
        from sleap_pipeline.notebook_blocks import print_blocks_listing
        print_blocks_listing()
        return 0
    if args.open_blocks_dir:
        from sleap_pipeline.notebook_blocks import open_blocks_dir
        open_blocks_dir()
        return 0
    if args.list_reference:
        from sleap_pipeline.notebook_blocks import print_reference_listing
        print_reference_listing()
        return 0
    if args.add_block:
        from sleap_pipeline.notebook_blocks import add_block_from_reference
        try:
            dst = add_block_from_reference(
                args.add_block,
                overwrite=getattr(args, "overwrite_block", False))
            print(f"Block added: {dst}")
        except (FileNotFoundError, FileExistsError) as exc:
            print(f"Error: {exc}")
            return 1
        return 0

    # ── Experiment creation ─────────────────────────────────────────────────
    if args.new:
        return _cmd_new(args)

    # ── Resolve experiment directory ─────────────────────────────────────────
    from sleap_pipeline.experiment import Experiment

    exp_dir: Path | None = None
    if args.exp_dir:
        exp_dir = Path(args.exp_dir).resolve()

    # No exp_dir given — interactive prompt
    if exp_dir is None:
        exp_dir = _prompt_exp_dir()
        if exp_dir is None:
            return 1

    # Validate it's an experiment
    if not Experiment.is_experiment(exp_dir):
        print(
            f"Error: '{exp_dir}' is not an experiment directory "
            "(no experiment.yaml found).\n"
            "Create one with: sleap-pipeline --new <path> --name <name>",
            file=sys.stderr,
        )
        return 1

    exp = Experiment.load(exp_dir)

    # ── Exp-level commands ───────────────────────────────────────────────────
    if args.add_video:
        return _cmd_add_video(exp, args)

    if args.list_videos:
        return _cmd_list_videos(exp)

    if args.aggregate:
        return _cmd_aggregate(exp)

    if args.export_stats:
        from sleap_pipeline.experiment_analyzer import ExperimentAnalyzer
        analyzer = ExperimentAnalyzer(exp)
        pairs = [tuple(p) for p in args.compare_pairs] if args.compare_pairs else None
        try:
            json_p, csv_p = analyzer.export_stats_report(pairs=pairs)
            print(f"Stats report: {json_p}")
            print(f"             {csv_p}")
        except FileNotFoundError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        return 0

    if getattr(args, "zone_use", False):
        from sleap_pipeline.experiment_analyzer import ExperimentAnalyzer
        pairs = [tuple(p) for p in args.compare_pairs] if args.compare_pairs else None
        try:
            written = ExperimentAnalyzer(exp).run_zone_use(pairs=pairs)
        except FileNotFoundError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        for name, path in written.items():
            print(f"{name:<22} {path}")
        return 0

    if args.compare_pairs and not getattr(args, "export_stats", False):
        from sleap_pipeline.experiment_analyzer import ExperimentAnalyzer
        from rich.table import Table
        from rich.console import Console
        analyzer = ExperimentAnalyzer(exp)
        pairs = [tuple(p) for p in args.compare_pairs]
        try:
            result = analyzer.run_comparisons(pairs=pairs)
        except FileNotFoundError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        console = Console()
        for pk, metrics in result.significance.items():
            table = Table(title=f"Comparison: {pk} ({result.test})")
            table.add_column("Metric")
            table.add_column("p (corrected)")
            table.add_column("Effect size")
            table.add_column("Sig")
            for m, sig in metrics.items():
                p_val = result.corrected_p[pk].get(m, float("nan"))
                es = result.effect_sizes[pk].get(m, float("nan"))
                table.add_row(m, f"{p_val:.4f}", f"{es:.3f}", sig)
            console.print(table)
        return 0

    if args.aggregate_assay:
        from sleap_pipeline.experiment_analyzer import ExperimentAnalyzer
        import importlib
        analyzer = ExperimentAnalyzer(exp)
        assay_map = {
            "oft": ("sleap_pipeline.reference.open_field_test", "compute_oft"),
            "epm": ("sleap_pipeline.reference.elevated_plus_maze", "compute_epm"),
            "social": ("sleap_pipeline.reference.social_proximity_bouts", "compute_social_proximity"),
            "locomotion": ("sleap_pipeline.reference.locomotion_advanced", "compute_locomotion"),
        }
        name = args.aggregate_assay.lower()
        if name not in assay_map:
            print(f"Unknown assay '{name}'. Available: {list(assay_map.keys())}")
            return 1
        mod_name, fn_name = assay_map[name]
        try:
            mod = importlib.import_module(mod_name)
        except ImportError as exc:
            print(f"Error importing assay module: {exc}", file=sys.stderr)
            return 1
        fn = getattr(mod, fn_name)
        result = analyzer.run_assay_aggregate(fn, assay_name=name)
        print(f"\nAssay: {result.assay_name}")
        for cond, summary in result.condition_summary.items():
            print(f"  {cond}:")
            for k, v in summary.items():
                print(f"    {k}: {v:.4f}" if isinstance(v, float) else f"    {k}: {v}")
        return 0

    if args.open_notebook:
        return _cmd_open_notebook(exp, args.open_notebook)

    if args.canonical_add_zone:
        exp.add_canonical_zone(args.canonical_add_zone)
        print(f"Added canonical zone: {args.canonical_add_zone}")
        return 0

    if args.canonical_add_object:
        exp.add_canonical_object(args.canonical_add_object)
        print(f"Added canonical object: {args.canonical_add_object}")
        return 0

    if args.figures:
        return _cmd_figures(exp, args)

    if getattr(args, "coupling", None):
        from sleap_pipeline.experiment_analyzer import ExperimentAnalyzer
        try:
            written = ExperimentAnalyzer(exp).run_coupling(args.coupling, args.pyspi)
        except (FileNotFoundError, ImportError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        for name, path in written.items():
            print(f"{name:<22} {path}")
        return 0

    if getattr(args, "tune_linking", None):
        return _cmd_tune_linking(exp, args)

    if args.stitch_qc:
        from sleap_pipeline.stitch_qc import StitchQCReport, QC_FILENAME
        from rich.console import Console
        vid_dir = exp.get_video_dir(args.stitch_qc)
        if vid_dir is None:
            print(f"Video '{args.stitch_qc}' not found in experiment.", file=sys.stderr)
            return 1
        qc_path = vid_dir / "data" / QC_FILENAME
        if not qc_path.exists():
            print(f"No stitch QC report found at {qc_path}. Run Step 5 first.", file=sys.stderr)
            return 1
        try:
            qc = StitchQCReport.load(qc_path)
        except (json.JSONDecodeError, TypeError, OSError) as exc:
            print(f"Error reading QC report: {exc}", file=sys.stderr)
            return 1
        Console().print(qc.to_rich_table())
        return 0

    # ── Video execution ──────────────────────────────────────────────────────
    if args.video:
        return _cmd_run_video(exp, args)

    # ── TUI or interactive menu ──────────────────────────────────────────────
    if not args.no_tui:
        return _launch_exp_menu(exp, args)

    # No action specified
    print(
        "No action specified. Try:\n"
        f"  sleap-pipeline {exp_dir} --list-videos\n"
        f"  sleap-pipeline {exp_dir} --video all\n"
        f"  sleap-pipeline {exp_dir} --add-video <src> --condition ctrl --rep 1",
        file=sys.stderr,
    )
    return 1


# ── Experiment-mode command handlers ────────────────────────────────────────

def _prompt_exp_dir() -> "Path | None":
    """Interactive prompt when no exp_dir given."""
    from rich.prompt import Prompt
    from sleap_pipeline.terminal_ui import console
    from sleap_pipeline.experiment import Experiment

    console.print(
        "\n[bold cyan]SLEAP Pipeline[/bold cyan]\n"
        "  [dim]n[/dim]  Create new experiment\n"
        "  Or enter path to existing experiment directory\n"
    )
    choice = Prompt.ask("Open experiment or 'n' for new").strip()

    if choice.lower() in ("n", "new"):
        path_str = Prompt.ask("New experiment path").strip()
        name = Prompt.ask("Experiment name").strip()
        desc = Prompt.ask("Description (optional)", default="").strip()
        exp_path = Path(path_str).resolve()
        try:
            Experiment.create(exp_path, name=name, description=desc)
            console.print(f"[green]Created experiment at {exp_path}[/green]")
            return exp_path
        except Exception as exc:
            console.print(f"[red]Error: {exc}[/red]")
            return None
    else:
        p = Path(choice).resolve()
        if not p.exists():
            console.print(f"[red]Path not found: {p}[/red]")
            return None
        return p


def _cmd_new(args) -> int:
    """Handle --new flag."""
    from sleap_pipeline.experiment import Experiment
    from sleap_pipeline.terminal_ui import console

    if not args.name:
        print("Error: --name is required with --new", file=sys.stderr)
        return 1

    exp_path = Path(args.new).resolve()
    try:
        Experiment.create(exp_path, name=args.name,
                          description=args.desc or "")
        console.print(
            f"[green]✓[/green] Experiment created: [bold]{args.name}[/bold]\n"
            f"  Path: {exp_path}\n\n"
            f"Next: add videos with:\n"
            f"  sleap-pipeline {exp_path} --add-video <src_dir> "
            f"--condition <cond> --rep <n>")
        return 0
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


def _cmd_add_video(exp, args) -> int:
    """Handle --add-video flag."""
    from sleap_pipeline.terminal_ui import console

    if not args.condition:
        print("Error: --condition is required with --add-video", file=sys.stderr)
        return 1
    if args.rep is None:
        print("Error: --rep is required with --add-video", file=sys.stderr)
        return 1

    src = Path(args.add_video).resolve()
    try:
        vid_id = exp.add_video(
            source_dir=src,
            condition=args.condition,
            replicate=args.rep,
            label=args.label,
        )
        entry = exp.get_video(vid_id)
        console.print(
            f"[green]✓[/green] Added video [bold]{vid_id}[/bold]\n"
            f"  Source:    {src}\n"
            f"  Condition: {entry['condition']}  Rep: {entry['replicate']}\n"
            f"  Dir:       {entry['dir_name']}\n\n"
            f"Run step 1 (ROI) with:\n"
            f"  sleap-pipeline {exp.root} --video {vid_id} --step 1")
        return 0
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


def _cmd_list_videos(exp) -> int:
    """Print video status table."""
    from rich.table import Table
    from sleap_pipeline.terminal_ui import console
    from sleap_pipeline.pipeline_state import PipelineState, STEP_NAMES

    console.print(
        f"\n[bold]Experiment:[/bold] {exp.name}   "
        f"[dim]({len(exp.list_videos())} videos)[/dim]")
    console.print(f"[dim]Root: {exp.root}[/dim]\n")

    table = Table(show_header=True, header_style="bold cyan",
                  box=None, padding=(0, 1))
    table.add_column("ID", style="bold")
    table.add_column("Label")
    table.add_column("Cond")
    table.add_column("Rep")
    table.add_column("FPS")
    table.add_column("ROI")
    table.add_column("Steps")
    table.add_column("Status")

    n_steps = len(STEP_NAMES)
    for v in exp.list_videos():
        vid_dir = exp.get_video_dir(v["id"])
        has_roi = (vid_dir / "analysis_config.json").exists() if vid_dir else False

        n_done = 0
        status_str = "no dir"
        if vid_dir and vid_dir.exists():
            state = PipelineState(vid_dir, video_id=v["id"])
            summ = state.summary()
            n_done = sum(1 for s in summ.values() if s in ("complete", "skipped"))
            resume = state.get_resume_step()
            if n_done == n_steps:
                status_str = "[green]complete[/green]"
            elif any(s == "running" for s in summ.values()):
                status_str = "[yellow]running[/yellow]"
            elif any(s == "failed" for s in summ.values()):
                status_str = "[red]failed[/red]"
            elif not has_roi:
                status_str = "[dim]needs ROI[/dim]"
            else:
                status_str = f"[dim]step {n_done+1}/{n_steps}[/dim]"
        elif not has_roi:
            status_str = "[dim]needs ROI[/dim]"

        fps_str = (f"{v['detected_fps']:.1f}" if v.get("detected_fps")
                   else "[dim]─[/dim]")
        if v.get("fps_override_accepted"):
            fps_str += "[yellow]⚠[/yellow]"

        bar = ("█" * n_done + "░" * (n_steps - n_done))[:n_steps]

        table.add_row(
            v["id"],
            v.get("label", ""),
            v["condition"],
            str(v["replicate"]),
            fps_str,
            "[green]✓[/green]" if has_roi else "[dim]─[/dim]",
            f"{bar} {n_done}/{n_steps}",
            status_str,
        )

    console.print(table)

    # Aggregate staleness
    if exp.aggregate_is_stale():
        n = exp.stale_video_count()
        console.print(
            f"\n[yellow]Aggregate: STALE[/yellow] "
            f"[dim]({n} video(s) newer than last build)[/dim]")
    else:
        console.print("\n[dim]Aggregate: up to date[/dim]")
    return 0


def _cmd_aggregate(exp) -> int:
    """Rebuild aggregate CSVs and experiment notebook."""
    from sleap_pipeline.aggregator import Aggregator
    from sleap_pipeline.notebook_template import build_experiment_notebook
    from sleap_pipeline.terminal_ui import console

    console.print("[cyan]Building aggregate...[/cyan]")
    agg = Aggregator(exp)
    agg.build()

    console.print("[cyan]Rebuilding experiment notebook...[/cyan]")
    nb_path = build_experiment_notebook(exp)
    console.print(
        f"[green]✓[/green] Aggregate complete.\n"
        f"  CSVs: {exp.aggregate_dir}\n"
        f"  Notebook: {nb_path}\n\n"
        f"Open with: sleap-pipeline {exp.root} --open-notebook experiment")
    return 0


def _cmd_open_notebook(exp, target: str) -> int:
    """Open a per-video or experiment notebook."""
    from sleap_pipeline.notebook_launcher import launch_notebook
    from sleap_pipeline.notebook_template import (
        build_experiment_notebook, build_per_video_notebook,
    )

    if target == "experiment":
        nb_path = exp.aggregate_dir / "experiment_notebook.ipynb"
        if not nb_path.exists():
            nb_path = build_experiment_notebook(exp)
    else:
        vid_dir = exp.get_video_dir(target)
        if vid_dir is None:
            print(f"Error: video '{target}' not found in experiment.",
                  file=sys.stderr)
            return 1
        nb_path = vid_dir / "notebook.ipynb"
        if not nb_path.exists():
            nb_path = build_per_video_notebook(exp, target)

    try:
        launch_notebook(nb_path)
        return 0
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


def _cmd_tune_linking(exp, args) -> int:
    """Optuna search over the linking settings; reports, never edits the config."""
    from sleap_pipeline.config import load_with_override
    from sleap_pipeline.tuning import PARAMS, optuna_available, tune_session

    if not optuna_available():
        print("Error: Optuna is not installed: pip install optuna "
              "(or pip install -e .[tuning])", file=sys.stderr)
        return 1
    try:
        videos = exp.resolve_selection(args.tune_linking)
    except Exception as exc:
        print(f"Bad --tune-linking selection '{args.tune_linking}': {exc}", file=sys.stderr)
        return 1
    if not videos:
        print(f"No videos matched '{args.tune_linking}'.", file=sys.stderr)
        return 1
    opts = {"trials": args.trials} if args.trials else {}
    for entry in videos:
        vid_id = entry["id"]
        cfg = load_with_override(exp.shared_config_path(), exp.video_override_path(vid_id))
        try:
            table, path = tune_session(exp.get_video_dir(vid_id), cfg, opts)
        except Exception as exc:
            print(f"{vid_id}: {exc}", file=sys.stderr)
            continue
        best, current = table.iloc[0], table[table["is_current_config"]].iloc[0]
        print(f"{vid_id}: {len(table)} trials -> {path}")
        print(f"  {'setting':<20} {'current':>10} {'best':>10}")
        for name in PARAMS:
            print(f"  {name:<20} {current[name]:>10.4g} {best[name]:>10.4g}")
        for name in ("cost", "packed_joins", "jumps", "duplicate_sec", "lost_sec"):
            print(f"  {name:<20} {current[name]:>10.4g} {best[name]:>10.4g}")
    print("The config was not changed. Adopt settings with --edit-config if they help.")
    return 0


def _cmd_figures(exp, args) -> int:
    """Re-render the standard figure set for the selected videos."""
    from sleap_pipeline.config import load_with_override
    from sleap_pipeline.plots import render_session_figures
    from sleap_pipeline.terminal_ui import console

    try:
        videos = exp.resolve_selection(args.figures)
    except Exception as exc:
        print(f"Bad --figures selection '{args.figures}': {exc}",
              file=sys.stderr)
        return 1
    if not videos:
        print(f"No videos matched '{args.figures}'.", file=sys.stderr)
        return 1

    failed = []
    for entry in videos:
        vid_id = entry["id"]
        vid_dir = exp.get_video_dir(vid_id)
        if vid_dir is None or not vid_dir.exists():
            console.print(f"[yellow]{vid_id}: directory missing[/yellow]")
            failed.append(vid_id)
            continue
        cfg = load_with_override(
            exp.shared_config_path(), exp.video_override_path(vid_id))
        console.print(f"[cyan]{vid_id}: rendering figures...[/cyan]")
        try:
            written = render_session_figures(vid_dir, cfg,
                                             make_gif=args.gif)
        except Exception as exc:
            console.print(f"[red]{vid_id}: {exc}[/red]")
            failed.append(vid_id)
            continue
        if not written:
            failed.append(vid_id)
        else:
            console.print(
                f"  [green]{len(written)} figures[/green] -> "
                f"{vid_dir / 'plots'}")

    if failed:
        console.print(
            f"[yellow]No figures for: {', '.join(failed)} "
            f"(run steps 1-5 first)[/yellow]")
        return 3
    return 0


def _cmd_run_video(exp, args) -> int:
    """Route --video selection to dispatcher or single-video headless."""
    from sleap_pipeline.terminal_ui import console

    selection = args.video

    # Resolve step range
    from_step = args.from_step or (args.step if args.step else None)
    to_step = args.to_step or (args.step if args.step else None)

    # Single video + step flags → headless single-step run
    if selection not in ("all",) and "," not in selection and "=" not in selection:
        # Might be single vid ID
        vids = exp.resolve_selection(selection)
        if len(vids) == 1 and (args.step or args.from_step or args.to_step):
            return _run_single_video_headless(
                exp, vids[0]["id"], args,
                from_step=from_step, to_step=to_step)

    # Batch: use dispatcher
    from sleap_pipeline.dispatcher import dispatch

    cfg = exp._data.get("experiment", {})
    max_parallel = (
        args.max_parallel
        or cfg.get("max_parallel_videos", 2)
    )

    console.print(
        f"[cyan]Dispatching: {selection} "
        f"(max_parallel={max_parallel}, serial={args.serial})[/cyan]")

    report = dispatch(
        exp,
        selection=selection,
        max_parallel=max_parallel,
        serial=args.serial,
        from_step=from_step,
        to_step=to_step,
        force=args.force,
    )

    # Auto-aggregate if batch touched ≥2 videos
    if len(report.succeeded) >= 2:
        console.print("\n[dim]Auto-aggregating...[/dim]")
        _cmd_aggregate(exp)

    if not report.all_ok:
        console.print(f"\n[red]{report.summary()}[/red]")
        return 3
    return 0


def _run_single_video_headless(exp, vid_id: str, args,
                                from_step=None, to_step=None) -> int:
    """Run pipeline steps for a single video using the existing step machinery."""
    from sleap_pipeline.config import load_with_override, ConfigManager
    from sleap_pipeline.terminal_ui import console

    entry = exp.get_video(vid_id)
    if entry is None:
        print(f"Error: video '{vid_id}' not found.", file=sys.stderr)
        return 1

    vid_dir = exp.get_video_dir(vid_id)
    source_dir = Path(entry["source_dir"])
    vid_dir.mkdir(parents=True, exist_ok=True)
    dirs = make_output_dirs(vid_dir)

    log_file = dirs["logs"] / "pipeline.log"
    logger = get_logger("sleap_pipeline", log_file)
    logging.getLogger().handlers = logger.handlers
    logging.getLogger().setLevel(logging.INFO)

    state = PipelineState(vid_dir, session_id=entry["label"],
                          video_id=vid_id)
    cfg = load_with_override(
        exp.shared_config_path(), exp.video_override_path(vid_id))

    config_mgr = ConfigManager(vid_dir, state=state)

    fstep = from_step or 1
    tstep = to_step or len(VALID_STEP_NUMS)

    return _run_pipeline(
        state, cfg, config_mgr,
        source_dir.parent, source_dir, vid_dir, dirs,
        fstep, tstep, args.force,
        canonical=exp.canonical)


def _launch_exp_menu(exp, args) -> int:
    """Rich-based interactive experiment menu."""
    from rich.prompt import Prompt
    from sleap_pipeline.terminal_ui import console

    while True:
        console.print(
            f"\n[bold cyan]Experiment:[/bold cyan] {exp.name}\n"
            f"  [dim]{exp.root}[/dim]\n"
        )
        console.print(
            "  [bold]1[/bold] Run pipeline\n"
            "  [bold]2[/bold] Add video\n"
            "  [bold]3[/bold] Set/edit ROI for a video\n"
            "  [bold]4[/bold] View status\n"
            "  [bold]5[/bold] Aggregate + build experiment notebook\n"
            "  [bold]6[/bold] Open notebook\n"
            "  [bold]7[/bold] Exit\n"
        )
        choice = Prompt.ask("Choice", choices=["1","2","3","4","5","6","7"],
                            default="7").strip()

        if choice == "1":
            sel = Prompt.ask("Video selection (all | vid01 | cond=ctrl)",
                             default="all")
            args.video = sel
            args.serial = False
            args.max_parallel = None
            _cmd_run_video(exp, args)
        elif choice == "2":
            src = Prompt.ask("Source directory").strip()
            cond = Prompt.ask("Condition").strip()
            rep_str = Prompt.ask("Replicate number").strip()
            label = Prompt.ask("Label (optional, Enter to skip)", default="").strip()
            args.add_video = src
            args.condition = cond
            args.rep = int(rep_str)
            args.label = label or None
            _cmd_add_video(exp, args)
        elif choice == "3":
            vid_id = Prompt.ask("Video ID for ROI selection").strip()
            args.video = vid_id
            args.step = 1
            args.from_step = None
            args.to_step = None
            _cmd_run_video(exp, args)
        elif choice == "4":
            _cmd_list_videos(exp)
        elif choice == "5":
            _cmd_aggregate(exp)
        elif choice == "6":
            target = Prompt.ask(
                "Notebook (video ID or 'experiment')",
                default="experiment").strip()
            _cmd_open_notebook(exp, target)
        elif choice == "7":
            break

    return 0


def _launch_tui(main_dir, video_folder, video_folder_name,
                output_dir, dirs, cfg, state, config_mgr,
                is_new_config=False) -> int:
    """Launch the interactive Textual TUI (single-video session mode)."""
    from sleap_pipeline.tui.app import PipelineApp

    app = PipelineApp(
        main_dir=main_dir,
        video_folder=video_folder,
        video_folder_name=video_folder_name,
        output_dir=output_dir,
        dirs=dirs,
        cfg=cfg,
        state=state,
        config_mgr=config_mgr,
        is_new_config=is_new_config,
    )
    app.run()
    return 0


def _run_pipeline(state, cfg, config_mgr, main_dir, video_folder, output_dir,
                  dirs, from_step, to_step, force, canonical=None) -> int:
    """Execute pipeline steps in sequence (direct / headless mode)."""
    from sleap_pipeline.terminal_ui import (
        step_start_panel, step_complete_panel, step_skip_panel,
        step_fail_panel, pipeline_finished_panel,
    )

    ctx = _PipelineContext(
        cfg=cfg, main_dir=main_dir, video_folder=video_folder,
        output_dir=output_dir, dirs=dirs, canonical=canonical)

    run_mgr = RunManager(output_dir)

    valid_steps = [s for s in VALID_STEP_NUMS
                   if from_step <= s <= to_step]

    # Steps that are never auto-marked complete (multi-session review)
    # Correction is a review session; it stays re-openable rather than
    # being marked complete after one visit.
    _never_auto_complete = {6}

    for step_num in valid_steps:
        step_name = STEP_NUM_TO_NAME[step_num]
        status = state.get_status(step_name)

        # Multi-session steps always run without --force
        if (status == "complete" and not force
                and step_num not in _never_auto_complete):
            step_skip_panel(step_num)
            logging.info(f"Step {step_num}: {step_name} — already complete, skipping")
            continue

        # ── Pre-execution cleanup ──────────────────────────────────
        # Force rerun: archive + clear output so internal checks see no files
        if force and status == "complete":
            archived = run_mgr.prepare_for_rerun(step_num)
            if archived:
                logging.info(f"Step {step_num}: previous output archived ({archived})")
            state.invalidate_downstream(step_num)

        # Crash recovery: clear partial/corrupted output
        if state.needs_cleanup(step_name):
            crashed_id = run_mgr.clean_crashed_output(step_num)
            if crashed_id:
                logging.info(f"Step {step_num}: crashed output archived ({crashed_id})")
            state.clear_cleanup_flag(step_name)

        # Check prerequisites
        missing = state.validate_prerequisites(step_name)
        if missing and not force:
            logging.error(
                f"Step {step_num}: prerequisites not met: "
                f"{', '.join(missing)}")
            return 1

        # Validate config for this step (hard block)
        cfg_errors = validate_step_config(step_num, cfg)
        if cfg_errors:
            logging.error(
                f"Step {step_num}: config validation failed:")
            for err in cfg_errors:
                logging.error(f"  - {err}")
            logging.error(
                "Fix the config and retry. Edit with: "
                "sleap-pipeline --init-config  or edit "
                f"{config_mgr.base_config_path}")
            return 1

        step_start_panel(step_num, step_name)
        state.mark_running(step_name)
        t0 = time.time()

        try:
            outputs = run_step(ctx, state, step_num)
            elapsed = time.time() - t0
            if step_num in _never_auto_complete:
                # Keep step pending so it can be re-opened without --force
                state.reset_step(step_name)
                logging.info(
                    f"Step {step_num}: review session ended "
                    f"({elapsed:.1f}s). Step remains pending for "
                    f"future sessions.")
            else:
                state.mark_complete(
                    step_name,
                    outputs=outputs,
                    config_snapshot=config_mgr.active_snapshot_id,
                    config_hash=config_mgr.active_config_hash,
                    config_values=get_step_config_values(step_num, cfg),
                )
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

    def __init__(self, cfg, main_dir, video_folder, output_dir, dirs,
                 canonical=None):
        self.cfg = cfg
        self.main_dir = main_dir
        self.video_folder = video_folder
        self.output_dir = output_dir
        self.dirs = dirs
        self.canonical = canonical or {}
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
        vid_id=ctx.video_folder.name,
        canonical=ctx.canonical,
        pipeline_cfg=ctx.cfg)
    ctx._load_analysis_config()
    return [str(cfg_path)]


def _step02(ctx: _PipelineContext, state: PipelineState, **kw):
    from sleap_pipeline.steps import step02_merge_crop
    ctx._load_analysis_config()
    ac = ctx.analysis_config or {}
    crop = ac.get("crop_region")
    ocr = ac.get("ocr_region")
    merged = step02_merge_crop.run(
        ctx.video_folder, ctx.output_dir, ctx.cfg,
        crop_region=crop,
        ocr_region=ocr)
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
    """Stitch chunks and link fragments (expansion and metrics are Step 7)."""
    from sleap_pipeline.steps import step05_stitch_merge
    step05_stitch_merge.run(ctx.output_dir, ctx.cfg, state=state)
    return ["stitched_shortened_tracks.slp", "track_quality.csv"]


def _step08(ctx: _PipelineContext, state: PipelineState, **kw):
    """Generate per-video notebook."""
    from sleap_pipeline.steps import step08_notebook
    exp = getattr(ctx, "exp", None)
    vid_id = getattr(ctx, "vid_id", "")
    nb = step08_notebook.run(ctx.output_dir, ctx.cfg, state=state,
                             exp=exp, vid_id=vid_id)
    return [str(nb)]


def _step06(ctx: _PipelineContext, state: PipelineState, **kw):
    """Interactive track correction in DIPLOMAT's editors.

    ``diplomat.correction_mode: tweak`` (default) edits Step 5's linked
    tracks; ``interact`` edits the raw .dipui and needs Step 5 again.
    """
    from sleap_pipeline.steps import step06_correction

    changes_made, updated = step06_correction.run(
        output_dir=ctx.output_dir,
        cfg=ctx.cfg,
    )

    if changes_made:
        # Everything derived from the corrected tracks is stale.
        ctx.shortened_tracks = None
        ctx.full_tracks = None
        # Mark it stale in the state file, not just in this process. Without
        # this, declining the prompt below (or a failed regeneration) leaves
        # step05 recorded as complete while full_length_tracks.h5 and the
        # metric CSVs on disk no longer match the corrected tracks -- and
        # nothing downstream would stop you analysing them.
        state.invalidate_downstream(6)
        mode = str((ctx.cfg.get("diplomat", {}) or {}).get("correction_mode", "tweak"))
        _prompt_regenerate_post_edit(ctx, state, relink=(mode == "interact"))

    return [f"corrected {len(updated)} file(s)" if changes_made
            else "no changes"]


def _prompt_regenerate_post_edit(ctx: _PipelineContext, state: PipelineState,
                                 relink: bool = False):
    """Ask whether to regenerate what the corrected tracks feed.

    tweak edits the linked tracks, so only Step 7 (expand + metrics) re-runs;
    re-linking them in Step 5 could undo the edit. interact edits the raw
    predictions, which Step 5 must link first.
    """
    from sleap_pipeline.terminal_ui import console
    from rich.panel import Panel
    steps = [5, 7] if relink else [7]
    label = " + ".join(f"Step {n}" for n in steps)
    console.print()
    console.print(Panel(
        "[bold yellow]Tracks were modified during correction.[/bold yellow]\n"
        "Full-length tracks and metric CSVs are now stale.\n\n"
        "[bold]Options:[/bold]\n"
        f"  [green]y[/green] Regenerate now  (re-runs {label})\n"
        f"  [dim]n[/dim] Skip for now    (later: --from-step {steps[0]} --to-step 7 --force)",
        title="Track Correction — Post-Edit", border_style="yellow", width=74))

    try:
        answer = input(f"\nRun {label} now? [y/N]: ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        answer = "n"

    if answer in ("y", "yes"):
        logging.info(f"Regenerating {label} post-edit...")
        try:
            from sleap_pipeline.steps import step05_stitch_merge, step07_expand_metrics
            if relink:
                step05_stitch_merge.run(ctx.output_dir, ctx.cfg, state=state)
            step07_expand_metrics.run(ctx.output_dir, ctx.cfg, state=state)
            console.print(f"\n[green]{label} post-edit complete.[/green]")
        except Exception as exc:
            logging.error(f"Post-edit regeneration failed: {exc}")
            console.print(f"\n[red]Regeneration failed: {exc}[/red]")
    else:
        logging.info("Skipping post-edit regeneration (user deferred).")
        console.print(f"\n[dim]Skipped. Regenerate later with --from-step "
                      f"{steps[0]} --to-step 7 --force[/dim]")


# Register step functions
def _step07(ctx: _PipelineContext, state: PipelineState, **kw):
    """Expand corrected tracks to the original timeline, then derive metrics.

    Split from Step 5 so correction sits between the algorithmic quality work
    and everything computed from it. Running before correction produced metric
    CSVs describing tracks nobody had fixed yet.
    """
    from sleap_pipeline.steps import step07_expand_metrics

    step07_expand_metrics.run(ctx.output_dir, ctx.cfg, state=state)
    ctx.full_tracks = None
    return ["expanded to full timeline + metrics"]


STEP_FUNCS = {
    1: _step01, 2: _step02, 3: _step03, 4: _step04,
    5: _step05, 6: _step06, 7: _step07, 8: _step08,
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
                          f"[dim]\u2014 not yet computed, run Step 5 first[/dim]")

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
        description="End-to-end multi-animal pose tracking pipeline with SLEAP",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Experiment mode (multi-video):
  sleap-pipeline                            # interactive: prompt new/existing
  sleap-pipeline <exp_dir>                  # open experiment TUI
  sleap-pipeline --new <path> --name <n>    # create new experiment
  sleap-pipeline <exp> --list-videos        # show video status table
  sleap-pipeline <exp> --add-video <src> --condition ctrl --rep 1
  sleap-pipeline <exp> --video all          # run all videos (parallel)
  sleap-pipeline <exp> --video vid01        # run single video headless
  sleap-pipeline <exp> --aggregate          # rebuild aggregate CSVs + notebook
  sleap-pipeline <exp> --open-notebook vid01
  sleap-pipeline <exp> --open-notebook experiment
  sleap-pipeline <exp> --figures all        # re-render figures for every video
  sleap-pipeline <exp> --figures vid01      # ...or just one

Utility:
  sleap-pipeline --check-deps | --init-config | --build-ext | --version
""")

    # Positional: optional experiment directory
    p.add_argument("exp_dir", nargs="?",
                   help="Experiment directory (contains experiment.yaml)")

    # Experiment creation
    p.add_argument("--new", metavar="PATH",
                   help="Create a new experiment at PATH")
    p.add_argument("--name", metavar="NAME",
                   help="Experiment name (used with --new)")
    p.add_argument("--desc", metavar="TEXT",
                   help="Experiment description (used with --new)")

    # Video management
    p.add_argument("--add-video", metavar="SRC_DIR",
                   help="Register a new video source directory")
    p.add_argument("--condition", metavar="COND",
                   help="Condition label for --add-video")
    p.add_argument("--rep", type=int, metavar="N",
                   help="Replicate number for --add-video")
    p.add_argument("--label", metavar="LABEL",
                   help="Optional label for --add-video")

    # Execution
    p.add_argument("--video", metavar="SELECTION",
                   help="Video selection: all | vid01 | vid01,vid02 | cond=ctrl")
    p.add_argument("--step", type=int, metavar="N",
                   help="Run only step N")
    p.add_argument("--from-step", type=int, metavar="N",
                   help="Start from step N")
    p.add_argument("--to-step", type=int, metavar="N",
                   help="Run through step N")
    p.add_argument("--force", action="store_true",
                   help="Overwrite existing results")
    p.add_argument("--serial", action="store_true",
                   help="Disable parallel video execution")
    p.add_argument("--max-parallel", type=int, metavar="N",
                   help="Max parallel video workers (default from config)")

    # Aggregation + notebooks
    p.add_argument("--aggregate", action="store_true",
                   help="Rebuild aggregate CSVs and experiment notebook")
    p.add_argument("--open-notebook", metavar="TARGET",
                   help="Open notebook: vid01 or 'experiment'")

    # Aggregate analysis
    grp_agg = p.add_argument_group("aggregate analysis")
    grp_agg.add_argument(
        "--compare", nargs=2, metavar=("COND_A", "COND_B"), action="append",
        dest="compare_pairs",
        help="Compare two conditions (can be repeated). Requires --aggregate run first.",
    )
    grp_agg.add_argument(
        "--export-stats", action="store_true",
        help="Export stats_report.json and stats_report.csv to aggregate/.",
    )
    grp_agg.add_argument(
        "--zone-use", action="store_true",
        help="Zone and object use per animal across conditions, with group "
             "statistics, into aggregate/zone_use/.",
    )
    grp_agg.add_argument(
        "--coupling", metavar="SELECTION",
        help="Leader/follower measures per pair of animals (trail following, "
             "lagged velocity correlation) for the selected videos.",
    )
    grp_agg.add_argument(
        "--pyspi", metavar="CONFIG", default=None,
        help="With --coupling, also every pairwise statistic in this pyspi "
             "set (fast, sonnet, fabfour, full). Needs: pip install pyspi.",
    )
    grp_agg.add_argument(
        "--tune-linking", metavar="SELECTION",
        help="Search the Step 5 linking settings with Optuna for the selected "
             "videos and report the best; the config is not changed.",
    )
    grp_agg.add_argument(
        "--trials", type=int, default=None,
        help="With --tune-linking, the number of trials (default: tuning.trials).",
    )
    grp_agg.add_argument(
        "--aggregate-assay", metavar="ASSAY_NAME",
        help="Run a named reference assay across all videos and print condition summary.",
    )
    p.add_argument("--list-videos", action="store_true",
                   help="Show video status table")

    # Canonical list management
    p.add_argument("--canonical-add-zone", metavar="NAME",
                   help="Append a zone name to experiment canonical list")
    p.add_argument("--canonical-add-object", metavar="NAME",
                   help="Append an object name to experiment canonical list")

    # Config
    p.add_argument("--config", metavar="PATH",
                   help="Config file path")
    p.add_argument("--edit-config", action="store_true",
                   help="Open config editor (TUI)")

    # Status / info
    p.add_argument("--list-steps", action="store_true",
                   help="Show step status for a single-video session (legacy)")
    p.add_argument("--validate", action="store_true",
                   help="Check prerequisites without running")
    p.add_argument("--list-variables", action="store_true",
                   help="List available metric columns")
    p.add_argument("--audit-report", action="store_true",
                   help="Generate provenance audit report")
    p.add_argument("--stitch-qc", metavar="VID_ID",
                   help="Print saved stitching QC report for a video.")
    p.add_argument("--figures", metavar="SELECTION",
                   help="Re-render the standard figure set for the selected "
                        "videos (same selection syntax as --video) without "
                        "re-running the pipeline.")
    p.add_argument("--gif", action="store_true",
                   help="With --figures, also write the animated occupancy "
                        "GIF (slow).")

    # Utility
    p.add_argument("--init-config", action="store_true",
                   help="Copy default config to current directory")
    p.add_argument("--check-deps", action="store_true",
                   help="Check dependency status and exit")
    p.add_argument("--build-ext", action="store_true",
                   help="Build optional Cython acceleration extensions")
    p.add_argument("--list-blocks", action="store_true",
                   help="List user notebook blocks (~/.sleap_pipeline/blocks/)")
    p.add_argument("--open-blocks-dir", action="store_true",
                   help="Open the notebook blocks directory in file explorer")
    p.add_argument("--list-reference", action="store_true",
                   help="List shipped reference analysis scripts with citations")
    p.add_argument("--add-block", metavar="NAME",
                   help="Copy a reference script to your blocks library")
    p.add_argument("--overwrite-block", action="store_true",
                   help="Allow --add-block to overwrite an existing block")
    p.add_argument("--no-tui", action="store_true",
                   help="Force headless mode")
    p.add_argument("--version", action="version",
                   version=f"%(prog)s {__version__}")

    return p.parse_args(argv)


def _generate_audit_report(output_dir: Path, state: PipelineState,
                           config_mgr: ConfigManager) -> int:
    """Generate a human-readable audit/provenance report."""
    from sleap_pipeline.terminal_ui import console
    from sleap_pipeline.pipeline_state import STEP_NUM_TO_NAME, VALID_STEP_NUMS

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_path = output_dir / f"audit_report_{stamp}.txt"

    lines: list = []

    def w(text: str = "") -> None:
        lines.append(text)

    sep = "=" * 72

    w(f"SLEAP Pipeline — Audit Report")
    w(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    w(f"Session:   {state.session_id}")
    w(f"Pipeline:  v{__version__}")
    w(f"Output:    {output_dir}")
    w()

    # ── Configuration History ──────────────────────────────────────────
    w(sep)
    w("CONFIGURATION HISTORY")
    w(sep)
    snapshots = config_mgr.list_snapshots()
    active_id = config_mgr.active_snapshot_id
    w(f"  Active snapshot: {active_id or '(none)'}")
    w(f"  Base config:     {config_mgr.base_config_path}")
    w()

    if snapshots:
        for i, snap in enumerate(snapshots, 1):
            marker = " <- active" if snap["active"] else ""
            w(f"  {i}. {snap['id']}  ({snap['timestamp']})"
              f"  hash:{snap['hash'][:12]}{marker}")

        # Show diffs between consecutive snapshots
        if len(snapshots) > 1:
            w()
            w("  Changes between snapshots:")
            import yaml
            prev_cfg = None
            for snap in snapshots:
                with open(snap["path"]) as fh:
                    cur_cfg = yaml.safe_load(fh) or {}
                if prev_cfg is not None:
                    diffs = _diff_configs(prev_cfg, cur_cfg)
                    if diffs:
                        prev_idx = snapshots.index(snap)
                        prev_snap = snapshots[prev_idx - 1]
                        w(f"    {prev_snap['id']} -> {snap['id']}:")
                        for d in diffs:
                            w(f"      {d}")
                    else:
                        w(f"    {snapshots[snapshots.index(snap)-1]['id']}"
                          f" -> {snap['id']}: (no changes)")
                prev_cfg = cur_cfg
    else:
        w("  No config snapshots found.")
    w()

    # ── Step Provenance ────────────────────────────────────────────────
    w(sep)
    w("STEP PROVENANCE")
    w(sep)
    all_info = state.all_steps_info()
    from sleap_pipeline.terminal_ui import STEP_SHORT_NAMES

    for step_num in VALID_STEP_NUMS:
        step_name = STEP_NUM_TO_NAME[step_num]
        info = all_info.get(step_name, {})
        short = STEP_SHORT_NAMES.get(step_num, step_name)
        status = info.get("status", "pending")

        w(f"Step {step_num}: {short}")
        w(f"  Status:    {status}")

        if status == "complete":
            w(f"  Completed: {info.get('completed_at', '?')}")
            snap = info.get("config_snapshot")
            if snap:
                w(f"  Config:    {snap}  "
                  f"(hash:{info.get('config_hash', '?')[:12]})")
            if info.get("pipeline_version"):
                w(f"  Pipeline:  v{info['pipeline_version']}")
            if info.get("platform"):
                w(f"  Platform:  {info['platform']}")
            if info.get("inputs"):
                w(f"  Inputs:    {', '.join(info['inputs'])}")
            if info.get("outputs"):
                w(f"  Outputs:   {', '.join(info['outputs'])}")
            vals = info.get("config_values_used", {})
            if vals:
                w(f"  Parameters used:")
                max_key = max(len(k) for k in vals) if vals else 0
                for k, v in sorted(vals.items()):
                    w(f"    {k:<{max_key}} = {v!r}")
        elif status == "failed":
            w(f"  Failed:    {info.get('failed_at', '?')}")
            w(f"  Error:     {info.get('error', '?')}")
        elif status == "skipped":
            reason = info.get("reason", "")
            if reason:
                w(f"  Reason:    {reason}")
        w()

    # ── Config Consistency Check ───────────────────────────────────────
    w(sep)
    w("CONFIG CONSISTENCY CHECK")
    w(sep)

    # Group completed steps by config snapshot
    config_groups: dict = {}
    for step_num in VALID_STEP_NUMS:
        step_name = STEP_NUM_TO_NAME[step_num]
        info = all_info.get(step_name, {})
        if info.get("status") == "complete":
            snap = info.get("config_snapshot", "(unknown)")
            config_groups.setdefault(snap, []).append(step_num)

    if len(config_groups) <= 1:
        if config_groups:
            snap_id = list(config_groups.keys())[0]
            steps = list(config_groups.values())[0]
            w(f"  All completed steps ({_format_step_range(steps)}) "
              f"used config: {snap_id}")
            w("  No consistency issues detected.")
        else:
            w("  No completed steps to check.")
    else:
        w("  WARNING: Steps were run under different config snapshots:")
        w()
        for snap_id, steps in sorted(config_groups.items(),
                                      key=lambda x: min(x[1])):
            w(f"    Steps {_format_step_range(steps)}: {snap_id}")

        # Check if differing configs affect the steps that used them
        snap_ids = list(config_groups.keys())
        if len(snap_ids) >= 2 and all(
            s != "(unknown)" for s in snap_ids
        ):
            w()
            w("  Parameter differences between configs used:")
            import yaml
            snap_cfgs = {}
            for sid in snap_ids:
                path = config_mgr._snap_dir / f"{sid}.yaml"
                if path.exists():
                    with open(path) as fh:
                        snap_cfgs[sid] = yaml.safe_load(fh) or {}
            if len(snap_cfgs) >= 2:
                all_sids = sorted(snap_cfgs.keys())
                diffs = _diff_configs(
                    snap_cfgs[all_sids[0]], snap_cfgs[all_sids[-1]])
                if diffs:
                    for d in diffs:
                        w(f"    {d}")
                else:
                    w("    (no parameter differences found)")
    w()
    w(sep)
    w(f"End of audit report.")

    report_text = "\n".join(lines)
    with open(report_path, "w", encoding="utf-8") as fh:
        fh.write(report_text)

    console.print(f"[green]Audit report written to:[/green] {report_path}")
    return 0


def _diff_configs(a: dict, b: dict, prefix: str = "") -> list:
    """Return a list of human-readable differences between two config dicts."""
    diffs = []
    all_keys = set(list(a.keys()) + list(b.keys()))
    for key in sorted(all_keys):
        path = f"{prefix}{key}" if not prefix else f"{prefix}.{key}"
        va = a.get(key)
        vb = b.get(key)
        if isinstance(va, dict) and isinstance(vb, dict):
            diffs.extend(_diff_configs(va, vb, path))
        elif va != vb:
            diffs.append(f"{path}: {va!r} -> {vb!r}")
    return diffs


def _format_step_range(steps: list) -> str:
    """Format [1,2,3,5] as '1-3, 5'."""
    if not steps:
        return ""
    steps = sorted(steps)
    ranges = []
    start = steps[0]
    end = steps[0]
    for s in steps[1:]:
        if s == end + 1:
            end = s
        else:
            ranges.append(f"{start}-{end}" if start != end else str(start))
            start = end = s
    ranges.append(f"{start}-{end}" if start != end else str(start))
    return ", ".join(ranges)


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

    def _version_of(module_name: str, dist_name: str = None):
        """Import a package and report its version.

        Not every package exposes ``__version__`` any more — rich 15 dropped
        it — so fall back to installed-distribution metadata rather than
        reporting a present package as missing.
        """
        import importlib
        import importlib.metadata as md

        mod = importlib.import_module(module_name)
        version = getattr(mod, "__version__", None)
        if version:
            return version
        return md.version(dist_name or module_name)

    # Core Python packages
    _check("numpy", lambda: __import__("numpy").__version__)
    _check("scipy", lambda: __import__("scipy").__version__)
    _check("pandas", lambda: __import__("pandas").__version__)
    _check("opencv", lambda: __import__("cv2").__version__)
    _check("h5py", lambda: __import__("h5py").__version__)
    _check("shapely", lambda: __import__("shapely").__version__)
    _check("matplotlib", lambda: __import__("matplotlib").__version__)
    _check("rich", lambda: _version_of("rich"))
    _check("textual", lambda: _version_of("textual"))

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

    # External tools.
    # Probe the same binary the pipeline uses: utils prefers the one bundled
    # with imageio-ffmpeg and only falls back to PATH, so checking bare
    # "ffmpeg" alone reports a working install as missing.
    try:
        import subprocess
        from sleap_pipeline.utils import FFMPEG_EXE
        result = subprocess.run(
            [FFMPEG_EXE, "-version"],
            capture_output=True, text=True, timeout=10)
        if result.returncode == 0:
            ver_line = result.stdout.split("\n")[0] if result.stdout else "OK"
            bundled = FFMPEG_EXE != "ffmpeg"
            deps_row_ok(
                table, "FFmpeg",
                ver_line.strip() + ("  (imageio-ffmpeg)" if bundled else ""))
        else:
            deps_row_fail(table, "FFmpeg", "ffmpeg.org/download.html")
    except (FileNotFoundError, OSError, subprocess.TimeoutExpired):
        deps_row_fail(table, "FFmpeg", "ffmpeg.org/download.html")

    # Tracking backend
    try:
        import diplomat
        from pathlib import Path as _Path
        vendored = (_Path(diplomat.__file__).parent.parent
                    == _Path(__file__).parent.parent)
        deps_row_ok(
            table, "DIPLOMAT",
            f"{diplomat.__version__}" + ("  (vendored)" if vendored else
                                         "  (external install!)"))
    except Exception:
        deps_row_fail(table, "DIPLOMAT", 'pip install -e ".[sleap]"')

    deps_table_print(table)
    return 0


def _build_ext() -> int:
    """Build optional Cython extensions with user prompting."""
    from sleap_pipeline.argos.build_ext import prompt_and_build
    success = prompt_and_build()
    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())
