"""Custom Textual widgets for the pipeline TUI."""

from textual.app import ComposeResult
from textual.containers import VerticalScroll, Vertical
from textual.events import Key
from textual.reactive import reactive
from textual.widget import Widget
from textual.widgets import Static, ProgressBar, Input, RichLog

from rich.table import Table
from rich.text import Text

from sleap_pipeline.pipeline_state import STEP_NAMES, VALID_STEP_NUMS
from sleap_pipeline.terminal_ui import STEP_SHORT_NAMES


# ── Status icons and colours ───────────────────────────────────────────────

_ICON = {
    "complete": ("\u2713", "green"),
    "failed":   ("\u2717", "red"),
    "running":  ("\u25b6", "yellow"),
    "skipped":  ("\u2013", "dim"),
    "pending":  ("\u00b7", "dim"),
}


class StatusSidebar(Static):
    """Displays a styled table of all 7 pipeline steps with status icons."""

    run_counts: reactive[dict] = reactive(dict, always_update=True)

    def __init__(self, state, run_manager=None, **kwargs):
        super().__init__(**kwargs)
        self._state = state
        self._run_manager = run_manager

    def on_mount(self) -> None:
        self.refresh_status()

    def refresh_status(self) -> None:
        """Rebuild the status table from current pipeline state."""
        table = Table(
            show_header=True, header_style="bold",
            border_style="dim", expand=True, padding=(0, 1))
        table.add_column("#", width=3, justify="right", style="dim")
        table.add_column("Step", ratio=1)
        table.add_column("", width=2, justify="center")
        table.add_column("Status", width=9, justify="center")

        for step_num, name in zip(VALID_STEP_NUMS, STEP_NAMES):
            status = self._state.get_status(name)
            icon, colour = _ICON.get(status, ("?", "white"))
            short = STEP_SHORT_NAMES.get(step_num, name)
            table.add_row(
                str(step_num),
                short,
                f"[{colour}]{icon}[/{colour}]",
                f"[{colour}]{status}[/{colour}]",
            )

        # Run counts summary
        if self._run_manager:
            counts = self._run_manager.run_counts()
            if counts:
                table.add_section()
                for step_num, count in sorted(counts.items()):
                    table.add_row(
                        "", f"[dim]step{step_num:02d}: {count} run(s)[/dim]",
                        "", "")

        self.update(table)


class ProgressDisplay(Static):
    """Progress bar for long-running operations (e.g. SLEAP inference)."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._visible = False

    def show_progress(self, label: str, current: int, total: int) -> None:
        """Update the progress display."""
        if total <= 0:
            return
        pct = current / total * 100
        bar_width = 30
        filled = int(bar_width * current / total)
        bar = "\u2588" * filled + "\u2591" * (bar_width - filled)
        self.update(
            f"[bold]{label}[/bold]\n"
            f"  [{bar}] {pct:5.1f}%  {current}/{total}")
        if not self._visible:
            self._visible = True
            self.display = True

    def hide(self) -> None:
        """Hide the progress display."""
        self._visible = False
        self.display = False
        self.update("")

    def on_mount(self) -> None:
        self.display = False


class HelpPanel(Static):
    """Static help text showing available commands."""

    HELP_TEXT = """\
[bold cyan]Available Commands[/bold cyan]

[bold]run <N>[/bold]              Run step N
[bold]run <N>-<M>[/bold]          Run steps N through M
[bold]repeat <N>[/bold]           Rerun step N (archives previous output)
[bold]done <N>[/bold]             Mark step N complete (for review steps)
[bold]remove <N>[/bold]           Archive and remove step N output
[bold]status[/bold]               Refresh the status panel
[bold]config[/bold]               Open inline config editor
[bold]configs[/bold]              List config snapshots
[bold]use config:<id>[/bold]      Switch to a specific config snapshot
[bold]runs <N>[/bold]             List all archived runs for step N
[bold]use <N>:<run_id>[/bold]     Restore a specific archived run
[bold]help[/bold]                 Show this help
[bold]quit[/bold]                 Exit the TUI

[dim]Step 7 (Visualization) stays pending across sessions.[/dim]
[dim]Run it as many times as needed; type 'done 7' when satisfied.[/dim]
[dim]Config is auto-snapshotted on edit. Snapshots are immutable.[/dim]
[dim]Keyboard: F1=Help  F5=Refresh  Ctrl+C=Stop  Ctrl+Q=Quit[/dim]"""

    def on_mount(self) -> None:
        self.update(self.HELP_TEXT)


# ── History-aware command input ────────────────────────────────────────────

class HistoryInput(Input):
    """Command input with ↑/↓ history navigation.

    Delegates history storage to a :class:`CommandHistory` instance
    injected at construction.  Arrow keys navigate history; all other
    keys behave identically to the stock Textual ``Input``.
    """

    def __init__(self, history, **kwargs):
        super().__init__(**kwargs)
        self._history = history

    def on_key(self, event: Key) -> None:
        if event.key == "up":
            event.prevent_default()
            event.stop()
            new_text = self._history.navigate_up(self.value)
            self.value = new_text
            self.cursor_position = len(new_text)
        elif event.key == "down":
            event.prevent_default()
            event.stop()
            new_text = self._history.navigate_down()
            self.value = new_text
            self.cursor_position = len(new_text)


# ── Monitor panel (raw output + system stats) ──────────────────────────────

class MonitorPanel(Widget):
    """Middle dock showing live system resource usage and raw step output.

    Layout::

        ┌─────────────────────────────────┐
        │  sys-stats  (2-4 lines)         │
        ├─────────────────────────────────┤
        │  raw-log  (verbose, scrollable) │
        └─────────────────────────────────┘

    ``sys-stats`` is refreshed every 2 s by the app's stats timer.
    ``raw-log`` receives all Python logging at DEBUG level plus any
    subprocess output routed by the step runner.
    """

    def compose(self) -> ComposeResult:
        yield Static("", id="sys-stats")
        yield RichLog(
            id="raw-log",
            highlight=False,
            markup=True,
            wrap=True,
            max_lines=5000,
        )

    def write_raw(self, text: str) -> None:
        """Append a line to the raw output log (call from main thread)."""
        self.query_one("#raw-log", RichLog).write(text)

    def update_stats(self, markup: str) -> None:
        """Refresh the system-stats header (call from main thread)."""
        self.query_one("#sys-stats", Static).update(markup)
