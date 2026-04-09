"""Main Textual application for the SLEAP pipeline interactive TUI."""

import logging
import time
import traceback
from pathlib import Path

from textual import work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.worker import WorkerState
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.widgets import Footer, Header, RichLog, Static

from sleap_pipeline import __version__
from sleap_pipeline.config import ConfigManager
from sleap_pipeline.config_validator import (
    validate_step_config, get_step_config_values,
)
from sleap_pipeline.pipeline_state import (
    STEP_NAMES, STEP_NUM_TO_NAME, VALID_STEP_NUMS, PipelineState,
)
from sleap_pipeline.run_manager import RunManager
from sleap_pipeline.terminal_ui import STEP_SHORT_NAMES, format_duration
from sleap_pipeline.tui.command_history import CommandHistory
from sleap_pipeline.tui.commands import (
    Command, parse, format_runs_list, format_configs_list,
)
from sleap_pipeline.tui.config_editor import (
    parse_config_command, coerce_value,
    validate_value, format_help, format_section_help,
    CONFIG_METADATA, render_config_markup,
)
from sleap_pipeline.tui.widgets import (
    HelpPanel, HistoryInput, MonitorPanel, ProgressDisplay, StatusSidebar,
)

# Optional psutil for system resource monitoring
try:
    import psutil as _psutil
    _PSUTIL_OK = True
except ImportError:
    _PSUTIL_OK = False

# Steps that launch napari and must run on the main thread (not a worker).
_GUI_STEPS = {1, 8}

# Steps that are never auto-marked "complete" — always available for re-runs.
_NEVER_AUTO_COMPLETE = {8}


# ── Logging handler that writes to a RichLog widget ────────────────────────

class _TUILogHandler(logging.Handler):
    """Routes log records into a Textual RichLog widget."""

    def __init__(self, log_widget: RichLog):
        super().__init__()
        self._log = log_widget

    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = self.format(record)
            self._log.write(msg)
        except Exception:
            pass


# ── System stats helper ────────────────────────────────────────────────────

def _build_sys_stats(proc, current_step: str | None,
                     step_t0: float | None) -> str:
    """Build a compact Rich markup string for the sys-stats panel."""
    if not _PSUTIL_OK:
        return (
            "[dim]Install [bold]psutil[/bold] for resource monitoring.[/dim]"
        )

    try:
        # Process CPU (includes children spawned by the pipeline)
        cpu_proc = proc.cpu_percent(interval=None)
        try:
            children = proc.children(recursive=True)
            cpu_kids = sum(
                c.cpu_percent(interval=None)
                for c in children
                if c.is_running()
            )
        except (_psutil.NoSuchProcess, _psutil.AccessDenied):
            cpu_kids = 0.0
        cpu_total = cpu_proc + cpu_kids

        # Memory
        rss_mb = proc.memory_info().rss / (1024 * 1024)
        vm = _psutil.virtual_memory()
        sys_used_gb = (vm.total - vm.available) / 1024 ** 3
        sys_total_gb = vm.total / 1024 ** 3

        lines = [
            f"[bold dim]CPU[/bold dim] {cpu_total:5.1f}%  "
            f"[bold dim]RAM[/bold dim] {rss_mb:.0f} MB proc  "
            f"{sys_used_gb:.1f}/{sys_total_gb:.1f} GB sys"
        ]

        # GPU — NVIDIA only via pynvml (optional transitive dep from sleap-nn)
        try:
            import pynvml  # type: ignore
            pynvml.nvmlInit()
            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            util = pynvml.nvmlDeviceGetUtilizationRates(handle)
            mi = pynvml.nvmlDeviceGetMemoryInfo(handle)
            vram_used = mi.used / 1024 ** 3
            vram_total = mi.total / 1024 ** 3
            lines.append(
                f"[bold dim]GPU[/bold dim] {util.gpu:3d}%  "
                f"[bold dim]VRAM[/bold dim] {vram_used:.1f}/{vram_total:.1f} GB"
            )
        except Exception:
            pass

        # Active step + elapsed
        if current_step and step_t0 is not None:
            elapsed = time.time() - step_t0
            short = STEP_SHORT_NAMES.get(
                _step_name_to_num(current_step), current_step)
            lines.append(
                f"[bold dim]Step[/bold dim] [yellow]{short}[/yellow]  "
                f"[dim]{format_duration(elapsed)} elapsed[/dim]"
            )
        else:
            lines.append("[dim]Idle[/dim]")

        return "\n".join(lines)

    except Exception as exc:
        return f"[dim]Stats error: {exc}[/dim]"


def _step_name_to_num(step_name: str) -> int:
    """Reverse-map step name string to step number (best-effort)."""
    for num, name in STEP_NUM_TO_NAME.items():
        if name == step_name:
            return num
    return 0


# ── CSS ────────────────────────────────────────────────────────────────────

APP_CSS = """\
/* ── Left: step-status sidebar ──────────────────────────── */
#sidebar {
    width: 40;
    dock: left;
    border-right: solid $primary-background;
    padding: 1;
}

#sidebar-scroll {
    height: 1fr;
}

/* ── Middle: monitor dock (raw output + sys stats) ────────── */
#monitor-panel {
    width: 52;
    border-right: solid $primary-background;
}

#sys-stats {
    height: auto;
    max-height: 6;
    padding: 0 1;
    border-bottom: solid $primary-background;
    color: $text-muted;
}

#raw-log {
    height: 1fr;
    padding: 0 1;
}

/* ── Right: command log ────────────────────────────────────── */
#main-area {
    width: 1fr;
}

#log-view {
    height: 1fr;
    border: solid $primary-background;
    padding: 0 1;
}

#progress-bar {
    height: auto;
    max-height: 4;
    padding: 0 1;
}

/* ── Bottom: command input ─────────────────────────────────── */
#command-input {
    dock: bottom;
    height: 6;
    padding: 0 1;
}

#help-panel {
    padding: 1;
}
"""


class PipelineApp(App):
    """Interactive terminal UI for the SLEAP tracking pipeline."""

    TITLE = "SLEAP Pipeline"
    CSS = APP_CSS

    BINDINGS = [
        Binding("f1", "show_help", "Help", show=True),
        Binding("f5", "refresh_status", "Refresh", show=True),
        Binding("ctrl+c", "cancel_step", "Stop", show=True),
        Binding("ctrl+q", "quit_app", "Quit", show=True),
    ]

    def __init__(self, main_dir: Path, video_folder: Path,
                 video_folder_name: str, output_dir: Path,
                 dirs: dict, cfg: dict, state: PipelineState,
                 config_mgr: ConfigManager = None,
                 is_new_config: bool = False, **kwargs):
        super().__init__(**kwargs)
        self.main_dir = main_dir
        self.video_folder = video_folder
        self.video_folder_name = video_folder_name
        self.output_dir = output_dir
        self.dirs = dirs
        self.cfg = cfg
        self.state = state
        self.config_mgr = config_mgr
        self._is_new_config = is_new_config
        self.run_manager = RunManager(output_dir)
        self._cancel_requested = False
        self._current_step_name = None
        self._step_t0: float | None = None
        # Config editor state
        self._config_mode = False
        self._config_changed_keys: set = set()
        self._config_pre_edit: dict = {}
        # Pipeline context — created lazily
        self._ctx = None
        # Persistent command history (per session directory)
        self._history = CommandHistory(output_dir)
        # psutil process handle for resource monitoring
        self._psutil_proc = _psutil.Process() if _PSUTIL_OK else None

    @property
    def _pipeline_busy(self) -> bool:
        """True if a pipeline worker is actively running."""
        return any(
            w.group == "pipeline" and w.state in (WorkerState.PENDING, WorkerState.RUNNING)
            for w in self.workers
        )

    def compose(self) -> ComposeResult:
        yield Header()
        with Horizontal():
            # Left: step-status sidebar
            with Vertical(id="sidebar"):
                with VerticalScroll(id="sidebar-scroll"):
                    yield StatusSidebar(self.state, self.run_manager,
                                        id="status")
            # Middle: monitor dock
            yield MonitorPanel(id="monitor-panel")
            # Right: structured command log + progress bar
            with Vertical(id="main-area"):
                yield RichLog(id="log-view", highlight=True, markup=True,
                              wrap=True, max_lines=2000)
                yield ProgressDisplay(id="progress-bar")
        yield HistoryInput(
            self._history,
            placeholder="Type a command (help for options)...",
            id="command-input",
        )
        yield Footer()

    def _build_subtitle(self) -> str:
        """Build the subtitle showing session info and active config."""
        parts = [f"v{__version__}", self.video_folder_name]
        if self.config_mgr:
            snap_id = self.config_mgr.active_snapshot_id
            if snap_id:
                parts.append(f"Config: {snap_id}")
        hist_n = len(self._history)
        if hist_n:
            parts.append(f"{hist_n} cmd{'s' if hist_n != 1 else ''} in history")
        return "  |  ".join(parts)

    def on_mount(self) -> None:
        self.sub_title = self._build_subtitle()

        log_view = self.query_one("#log-view", RichLog)
        raw_log = self.query_one("#raw-log", RichLog)

        # Remove pre-existing console/stream handlers to avoid escape
        # sequences corrupting the Textual-controlled terminal.
        # Keep only FileHandlers.
        for lg in (logging.getLogger(), logging.getLogger("sleap_pipeline")):
            for h in lg.handlers[:]:
                if not isinstance(h, logging.FileHandler):
                    lg.removeHandler(h)

        # Lower the root logger so DEBUG messages reach the raw handler.
        logging.getLogger().setLevel(logging.DEBUG)

        # Main log: INFO+ with timestamp — human-readable progress
        main_handler = _TUILogHandler(log_view)
        main_handler.setLevel(logging.INFO)
        main_handler.setFormatter(logging.Formatter(
            "%(asctime)s | %(levelname)s | %(message)s",
            datefmt="%H:%M:%S"))
        logging.getLogger().addHandler(main_handler)

        # Raw log: DEBUG+ with compact format — verbose diagnostics
        raw_handler = _TUILogHandler(raw_log)
        raw_handler.setLevel(logging.DEBUG)
        raw_handler.setFormatter(logging.Formatter(
            "%(levelname).1s [dim]%(name)s[/dim] %(message)s"))
        logging.getLogger().addHandler(raw_handler)

        # Prime psutil CPU sampler (first call always returns 0.0)
        if self._psutil_proc:
            try:
                self._psutil_proc.cpu_percent(interval=None)
            except Exception:
                pass

        # Live system stats — updated every 2 s
        self.set_interval(2.0, self._update_sys_stats)

        # Welcome message in main log
        log_view.write(
            f"[bold cyan]SLEAP Pipeline v{__version__}[/bold cyan]  "
            f"Session: [bold]{self.video_folder_name}[/bold]")
        log_view.write(f"Output: {self.output_dir}")
        if self.config_mgr:
            snap = self.config_mgr.active_snapshot_id
            log_view.write(
                f"Config: [cyan]{snap or 'defaults'}[/cyan]")
        log_view.write("")

        # Raw log header
        hist_n = len(self._history)
        raw_log.write(
            f"[bold dim]Monitor — {self.video_folder_name}[/bold dim]  "
            f"[dim]{hist_n} command(s) in history[/dim]")
        raw_log.write("[dim]─── Verbose output appears here ───[/dim]")
        raw_log.write("")

        # First-run prompt
        if self._is_new_config:
            log_view.write(
                "[bold yellow]First run detected.[/bold yellow]  "
                "A default config has been created.")
            log_view.write(
                "Please type [bold]config[/bold] to review and edit it "
                "(especially model paths) before running any steps.")
            log_view.write("")

        log_view.write(
            "[dim]Type [bold]help[/bold] for available commands, "
            "or [bold]run 1-10[/bold] to start the full pipeline.[/dim]")
        log_view.write("")

        self.query_one("#command-input", HistoryInput).focus()

    # ── System stats timer ─────────────────────────────────────────────

    def _update_sys_stats(self) -> None:
        """Refresh the sys-stats header in the monitor panel (main thread)."""
        try:
            markup = _build_sys_stats(
                self._psutil_proc,
                self._current_step_name,
                self._step_t0,
            )
            self.query_one("#monitor-panel", MonitorPanel).update_stats(markup)
        except Exception:
            pass

    def _write_raw(self, text: str) -> None:
        """Write a line to the monitor raw log (must run on main thread)."""
        try:
            self.query_one("#monitor-panel", MonitorPanel).write_raw(text)
        except Exception:
            pass

    # ── Command handling ───────────────────────────────────────────────

    def on_input_submitted(self, event) -> None:
        """Handle command input."""
        text = event.value.strip()
        event.input.value = ""
        if not text:
            return

        # Push to persistent history before dispatching
        self._history.push(text)

        log_view = self.query_one("#log-view", RichLog)
        log_view.write(f"[bold]> {text}[/bold]")

        # Also echo to raw log so the monitor shows what was run
        self.call_from_thread if False else None  # no-op guard
        self._write_raw(f"[bold dim]>[/bold dim] {text}")

        # Config-editing mode has its own command parser
        if self._config_mode:
            self._dispatch_config_cmd(text)
            return

        cmd = parse(text)
        if cmd is None:
            log_view.write(
                f"[red]Unknown command: {text}[/red]  "
                f"(type [bold]help[/bold] for options)")
            return

        self._dispatch(cmd)

    def _dispatch(self, cmd: Command) -> None:
        log_view = self.query_one("#log-view", RichLog)

        if cmd.action == "quit":
            self.exit()

        elif cmd.action == "help":
            log_view.write(HelpPanel.HELP_TEXT)

        elif cmd.action == "status":
            self._refresh_sidebar()
            log_view.write("[green]Status refreshed.[/green]")

        elif cmd.action == "config":
            if self.config_mgr:
                self._open_config()
            else:
                log_view.write("[red]Config manager not available.[/red]")

        elif cmd.action == "configs":
            if self.config_mgr:
                msg = format_configs_list(self.config_mgr)
                log_view.write(msg)
            else:
                log_view.write("[red]Config manager not available.[/red]")

        elif cmd.action == "use_config":
            if self.config_mgr:
                try:
                    self.cfg = self.config_mgr.switch_to(cmd.run_id)
                    if self._ctx:
                        self._ctx.cfg = self.cfg
                    log_view.write(
                        f"[green]Switched to config: {cmd.run_id}[/green]")
                    self.sub_title = self._build_subtitle()
                except FileNotFoundError:
                    log_view.write(
                        f"[red]Config snapshot not found: {cmd.run_id}[/red]\n"
                        f"[dim]Use 'configs' to list available snapshots.[/dim]")
            else:
                log_view.write("[red]Config manager not available.[/red]")

        elif cmd.action == "runs":
            step_num = cmd.steps[0]
            msg = format_runs_list(self.run_manager, step_num)
            log_view.write(msg)

        elif cmd.action == "use":
            step_num = cmd.steps[0]
            ok = self.run_manager.restore_run(step_num, cmd.run_id)
            if ok:
                log_view.write(
                    f"[green]Restored run {cmd.run_id} for "
                    f"step {step_num}.[/green]")
                self.state.reset_step(STEP_NUM_TO_NAME[step_num])
                self.state.mark_complete(STEP_NUM_TO_NAME[step_num])
                reset = self.state.invalidate_downstream(step_num)
                if reset:
                    log_view.write(
                        f"[yellow]Downstream steps reset: "
                        f"{', '.join(reset)}[/yellow]")
                self._refresh_sidebar()
            else:
                log_view.write(
                    f"[red]Could not restore run {cmd.run_id}.[/red]")

        elif cmd.action == "remove":
            for step_num in cmd.steps:
                run_id = self.run_manager.remove_step_output(step_num)
                if run_id:
                    self.state.reset_step(STEP_NUM_TO_NAME[step_num])
                    log_view.write(
                        f"[yellow]Step {step_num} output archived "
                        f"as {run_id}.[/yellow]")
                else:
                    log_view.write(
                        f"[dim]Step {step_num}: no output to remove.[/dim]")
            self._refresh_sidebar()

        elif cmd.action == "done":
            for step_num in cmd.steps:
                step_name = STEP_NUM_TO_NAME[step_num]
                complete_kwargs = dict(outputs=["user marked done"])
                if self.config_mgr:
                    complete_kwargs.update(
                        config_snapshot=(
                            self.config_mgr.active_snapshot_id),
                        config_hash=(
                            self.config_mgr.active_config_hash),
                        config_values=get_step_config_values(
                            step_num, self.cfg),
                    )
                self.state.mark_complete(step_name, **complete_kwargs)
                log_view.write(
                    f"[green]Step {step_num} marked complete.[/green]")
            self._refresh_sidebar()

        elif cmd.action in ("run", "repeat"):
            if self._pipeline_busy:
                log_view.write(
                    "[yellow]A step is already running. "
                    "Wait or press Ctrl+C to stop.[/yellow]")
                return
            if cmd.action == "repeat":
                for s in cmd.steps:
                    self.run_manager.prepare_for_rerun(s)
                    self.state.reset_step(STEP_NUM_TO_NAME[s])
                    self.state.invalidate_downstream(s)
                self._refresh_sidebar()
            force = cmd.force or cmd.action == "repeat"
            if any(s in _GUI_STEPS for s in cmd.steps):
                self._run_steps_with_gui(cmd.steps, force)
            else:
                self._run_steps(cmd.steps, force)

    # ── Step execution (background worker) ─────────────────────────────

    @work(thread=True, exclusive=True, group="pipeline")
    def _run_steps(self, steps: list, force: bool) -> None:
        """Execute pipeline steps in a background thread."""
        from sleap_pipeline.cli import _PipelineContext, run_step

        self._cancel_requested = False

        try:
            log_view = self.query_one("#log-view", RichLog)
            progress = self.query_one("#progress-bar", ProgressDisplay)

            if self._ctx is None:
                self._ctx = _PipelineContext(
                    cfg=self.cfg, main_dir=self.main_dir,
                    video_folder=self.video_folder,
                    output_dir=self.output_dir, dirs=self.dirs)

            ctx = self._ctx

            for step_num in steps:
                if self._cancel_requested:
                    self.call_from_thread(
                        log_view.write,
                        "[yellow]Cancelled by user.[/yellow]")
                    break

                step_name = STEP_NUM_TO_NAME[step_num]
                status = self.state.get_status(step_name)
                short = STEP_SHORT_NAMES.get(step_num, step_name)

                if status == "complete" and not force:
                    self.call_from_thread(
                        log_view.write,
                        f"[dim]Step {step_num} ({short}): already complete, "
                        f"skipping[/dim]")
                    continue

                # Pre-execution cleanup
                if force and status == "complete":
                    self.run_manager.prepare_for_rerun(step_num)
                    self.state.invalidate_downstream(step_num)
                if self.state.needs_cleanup(step_name):
                    self.run_manager.clean_crashed_output(step_num)
                    self.state.clear_cleanup_flag(step_name)

                # Prerequisites
                missing = self.state.validate_prerequisites(step_name)
                if missing and not force:
                    self.call_from_thread(
                        log_view.write,
                        f"[red]Step {step_num}: prerequisites not met: "
                        f"{', '.join(missing)}[/red]")
                    break

                # Config validation (hard block)
                cfg_errors = validate_step_config(step_num, self.cfg)
                if cfg_errors:
                    self.call_from_thread(
                        log_view.write,
                        f"[red]Step {step_num}: config validation failed:[/red]")
                    for err in cfg_errors:
                        self.call_from_thread(
                            log_view.write,
                            f"[red]  - {err}[/red]")
                    self.call_from_thread(
                        log_view.write,
                        "[yellow]Fix the config (type 'config') and retry.[/yellow]")
                    break

                self.call_from_thread(
                    log_view.write,
                    f"\n[bold cyan]Step {step_num}: {short}[/bold cyan]")
                self.call_from_thread(
                    self._write_raw,
                    f"\n[bold cyan]─── Step {step_num}: {short} ───[/bold cyan]")
                self._current_step_name = step_name
                self._step_t0 = time.time()
                self.state.mark_running(step_name)
                self.call_from_thread(self._refresh_sidebar)

                t0 = self._step_t0
                try:
                    kwargs = {}
                    if step_num == 4:
                        kwargs["progress_callback"] = \
                            lambda line: self._on_sleap_line(line, progress)

                    outputs = run_step(ctx, self.state, step_num, **kwargs)
                    elapsed = time.time() - t0

                    complete_kwargs = dict(outputs=outputs)
                    if self.config_mgr:
                        complete_kwargs.update(
                            config_snapshot=self.config_mgr.active_snapshot_id,
                            config_hash=self.config_mgr.active_config_hash,
                            config_values=get_step_config_values(
                                step_num, self.cfg),
                        )
                    self.state.mark_complete(step_name, **complete_kwargs)

                    self.call_from_thread(
                        log_view.write,
                        f"[green]\u2713 Step {step_num} ({short}) completed in "
                        f"{format_duration(elapsed)}[/green]")
                    self.call_from_thread(
                        self._write_raw,
                        f"[green]\u2713 Step {step_num} done in "
                        f"{format_duration(elapsed)}[/green]")

                except Exception as exc:
                    elapsed = time.time() - t0
                    self.state.mark_failed(step_name, str(exc))
                    self.call_from_thread(
                        log_view.write,
                        f"[red]\u2717 Step {step_num} ({short}) FAILED after "
                        f"{format_duration(elapsed)}: {exc}[/red]")
                    self.call_from_thread(
                        self._write_raw,
                        f"[red]\u2717 FAILED: {exc}[/red]")
                    logging.error(traceback.format_exc())
                    break
                finally:
                    self._step_t0 = None
                    self.call_from_thread(progress.hide)
                    self.call_from_thread(self._refresh_sidebar)
        finally:
            self._current_step_name = None
            self._step_t0 = None

    def _run_steps_with_gui(self, steps: list, force: bool) -> None:
        """Run a step list that contains napari GUI steps.

        Suspends the TUI so napari can own the main thread / Qt event loop.
        Non-GUI steps in the same batch also run synchronously while suspended.
        """
        from sleap_pipeline.cli import _PipelineContext, run_step

        if self._ctx is None:
            self._ctx = _PipelineContext(
                cfg=self.cfg, main_dir=self.main_dir,
                video_folder=self.video_folder,
                output_dir=self.output_dir, dirs=self.dirs)
        ctx = self._ctx
        log_view = self.query_one("#log-view", RichLog)

        log_view.write(
            "[dim]Suspending TUI for napari GUI step(s)…[/dim]")

        with self.suspend():
            for step_num in steps:
                step_name = STEP_NUM_TO_NAME[step_num]
                status = self.state.get_status(step_name)
                short = STEP_SHORT_NAMES.get(step_num, step_name)

                if status == "complete" and not force:
                    print(f"  Step {step_num} ({short}): already complete, "
                          f"skipping")
                    continue

                if force and status == "complete":
                    self.run_manager.prepare_for_rerun(step_num)
                    self.state.invalidate_downstream(step_num)
                if self.state.needs_cleanup(step_name):
                    self.run_manager.clean_crashed_output(step_num)
                    self.state.clear_cleanup_flag(step_name)

                missing = self.state.validate_prerequisites(step_name)
                if missing and not force:
                    print(f"  Step {step_num}: prerequisites not met: "
                          f"{', '.join(missing)}")
                    break

                cfg_errors = validate_step_config(step_num, self.cfg)
                if cfg_errors:
                    print(f"  Step {step_num}: config validation failed:")
                    for err in cfg_errors:
                        print(f"    - {err}")
                    break

                print(f"\n  Step {step_num}: {short}")
                self._current_step_name = step_name
                self._step_t0 = time.time()
                self.state.mark_running(step_name)
                t0 = self._step_t0

                try:
                    outputs = run_step(ctx, self.state, step_num)
                    elapsed = time.time() - t0
                    if step_num in _NEVER_AUTO_COMPLETE:
                        self.state.reset_step(step_name)
                        print(
                            f"  \u2713 Step {step_num} ({short}) session "
                            f"ended ({format_duration(elapsed)}).  "
                            f"Run again any time; type 'done {step_num}'"
                            f" when satisfied.")
                    else:
                        complete_kwargs = dict(outputs=outputs)
                        if self.config_mgr:
                            complete_kwargs.update(
                                config_snapshot=(
                                    self.config_mgr.active_snapshot_id),
                                config_hash=(
                                    self.config_mgr.active_config_hash),
                                config_values=get_step_config_values(
                                    step_num, self.cfg),
                            )
                        self.state.mark_complete(
                            step_name, **complete_kwargs)
                        print(
                            f"  \u2713 Step {step_num} ({short}) completed"
                            f" in {format_duration(elapsed)}")
                except Exception as exc:
                    elapsed = time.time() - t0
                    self.state.mark_failed(step_name, str(exc))
                    print(f"  \u2717 Step {step_num} ({short}) FAILED after "
                          f"{format_duration(elapsed)}: {exc}")
                    logging.error(traceback.format_exc())
                    break
                finally:
                    self._current_step_name = None
                    self._step_t0 = None

        self._refresh_sidebar()
        log_view.write("[dim]TUI resumed.[/dim]")

    def _on_sleap_line(self, line: str, progress: ProgressDisplay) -> None:
        """Callback for SLEAP inference progress lines.

        Progress bars go to the progress widget; all other lines go to
        the raw monitor log (verbose) rather than the main log view.
        """
        import re

        # tqdm progress line — show in progress bar widget
        if "|" in line:
            match = re.search(r"(\d+)/(\d+)", line)
            if match:
                current = int(match.group(1))
                total = int(match.group(2))
                self.call_from_thread(
                    progress.show_progress, "SLEAP Inference",
                    current, total)
                return

        # All other SLEAP output → monitor raw log
        if line.strip():
            self.call_from_thread(
                self._write_raw, f"[dim]{line.rstrip()}[/dim]")

    # ── Config editor ──────────────────────────────────────────────────

    def _open_config(self) -> None:
        """Enter inline config-editing mode."""
        import copy

        log_view = self.query_one("#log-view", RichLog)

        if self._pipeline_busy:
            log_view.write(
                "[yellow]Cannot edit config while a step is running.[/yellow]")
            return

        self.config_mgr.ensure_base_config()
        self._config_mode = True
        self._config_changed_keys = set()
        self._config_pre_edit = copy.deepcopy(self.cfg)

        status = self.query_one("#status", StatusSidebar)
        status.update(render_config_markup(self.cfg, self._config_changed_keys))

        cmd_input = self.query_one("#command-input", HistoryInput)
        cmd_input.placeholder = "section.key: value | section.key | done"

        log_view.write(
            "\n[bold cyan]Config Editor[/bold cyan]\n\n"
            "[dim]The sidebar shows all config sections and values.\n\n"
            "Commands:[/dim]\n"
            "  [bold]section.key: value[/bold]   set a value\n"
            "  [bold]section.key: default[/bold] reset to default\n"
            "  [bold]section.key[/bold]           show help for key\n"
            "  [bold]section[/bold]               list keys in section\n"
            "  [bold]done[/bold]                  save and exit\n")

    def _dispatch_config_cmd(self, text: str) -> None:
        """Handle input while in config-editing mode."""
        from sleap_pipeline.config import DEFAULTS, _cfg_get

        log_view = self.query_one("#log-view", RichLog)
        cmd = parse_config_command(text)

        if cmd is None:
            log_view.write(
                f"[red]Invalid: {text}[/red]\n"
                "[dim]Use  section.key: value  |  section.key  |  done[/dim]")
            return

        if cmd.action == "exit":
            self._exit_config_mode()
            return

        if cmd.action == "help_section":
            log_view.write(format_section_help(cmd.key))
            return

        if cmd.action == "help":
            log_view.write(format_help(cmd.key, self.cfg))
            return

        if "." not in cmd.key:
            log_view.write(f"[red]Invalid key: {cmd.key}[/red]")
            return
        section, subkey = cmd.key.split(".", 1)
        if section not in self.cfg or not isinstance(
            self.cfg.get(section), dict
        ):
            log_view.write(f"[red]Unknown section: {section}[/red]")
            return
        if subkey not in self.cfg[section]:
            log_view.write(f"[red]Unknown key: {cmd.key}[/red]")
            return

        if cmd.action == "reset":
            default_val = DEFAULTS.get(section, {}).get(subkey)
            self.cfg[section][subkey] = default_val
            self._config_changed_keys.add(cmd.key)
            log_view.write(
                f"[green]{cmd.key} reset to default: {default_val!r}[/green]")
            self._refresh_config_panel()
            return

        if cmd.action == "set":
            current = self.cfg[section][subkey]
            meta = CONFIG_METADATA.get(cmd.key, {})
            type_hint = meta.get("type")
            if not type_hint:
                if isinstance(current, bool):
                    type_hint = "bool"
                elif isinstance(current, int):
                    type_hint = "int"
                elif isinstance(current, float):
                    type_hint = "float"
                elif isinstance(current, list):
                    type_hint = "list"
                else:
                    type_hint = "str"

            value, err = coerce_value(cmd.value, current, type_hint)
            if err:
                log_view.write(f"[red]{err}[/red]")
                return

            val_err = validate_value(cmd.key, value)
            if val_err:
                log_view.write(f"[yellow]{val_err}[/yellow]")

            self.cfg[section][subkey] = value
            self._config_changed_keys.add(cmd.key)
            log_view.write(f"[green]{cmd.key} = {value!r}[/green]")
            self._refresh_config_panel()

    def _exit_config_mode(self) -> None:
        """Leave config-editing mode, save changes, restore sidebar."""
        from sleap_pipeline.config import _cfg_get

        log_view = self.query_one("#log-view", RichLog)

        if self._config_changed_keys:
            self.config_mgr.write_base_config(self.cfg)
            snap_id = self.config_mgr.snapshot_if_changed()

            log_view.write("\n[bold cyan]Config changes saved:[/bold cyan]")
            for key in sorted(self._config_changed_keys):
                old = _cfg_get(self._config_pre_edit, key)
                new = _cfg_get(self.cfg, key)
                log_view.write(f"  {key}: {old!r} -> {new!r}")
            if snap_id:
                log_view.write(
                    f"[green]Snapshot: {snap_id}[/green]")

            if self._ctx:
                self._ctx.cfg = self.cfg
            self.sub_title = self._build_subtitle()
        else:
            log_view.write("[dim]No config changes made.[/dim]")

        self.query_one("#status", StatusSidebar).refresh_status()

        cmd_input = self.query_one("#command-input", HistoryInput)
        cmd_input.placeholder = "Type a command (help for options)..."

        self._config_mode = False
        self._config_changed_keys = set()
        self._config_pre_edit = {}

    def _refresh_config_panel(self) -> None:
        """Re-render the config editor sidebar after a value change."""
        try:
            status = self.query_one("#status", StatusSidebar)
            status.update(
                render_config_markup(self.cfg, self._config_changed_keys))
        except Exception:
            pass

    def _refresh_sidebar(self) -> None:
        sidebar = self.query_one("#status", StatusSidebar)
        sidebar.refresh_status()

    def action_show_help(self) -> None:
        log_view = self.query_one("#log-view", RichLog)
        log_view.write(HelpPanel.HELP_TEXT)

    def action_refresh_status(self) -> None:
        self._refresh_sidebar()
        log_view = self.query_one("#log-view", RichLog)
        log_view.write("[green]Status refreshed.[/green]")

    def action_cancel_step(self) -> None:
        if self._pipeline_busy:
            self._cancel_requested = True
            if self._current_step_name:
                self.state.mark_failed(
                    self._current_step_name, "Cancelled by user")
                self._current_step_name = None
                self._step_t0 = None
            self.workers.cancel_group(self, "pipeline")
            log_view = self.query_one("#log-view", RichLog)
            log_view.write("[yellow]Cancelled.[/yellow]")
            self._refresh_sidebar()
        else:
            self.exit()

    def action_quit_app(self) -> None:
        self.exit()
