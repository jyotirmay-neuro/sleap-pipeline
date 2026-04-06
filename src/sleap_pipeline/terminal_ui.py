"""Rich terminal UI helpers for both interactive (TUI) and direct modes.

Provides styled console output, progress tracking, and formatting utilities
shared across the pipeline. Console output uses rich styling; file logging
remains plain text.
"""

import re
import time
from collections import deque
from typing import Optional

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text
from rich.progress import (
    Progress, BarColumn, TextColumn, TimeElapsedColumn,
    SpinnerColumn, TaskID,
)
from rich.live import Live
from rich.layout import Layout

# Shared console — stderr so stdout can be piped cleanly
console = Console(stderr=True)

# ── Formatting helpers ──────────────────────────────────────────────────────


def format_duration(seconds: float) -> str:
    """Format elapsed seconds as a human-friendly string."""
    if seconds < 60:
        return f"{seconds:.1f}s"
    m, s = divmod(int(seconds), 60)
    if m < 60:
        return f"{m}m {s}s"
    h, m = divmod(m, 60)
    return f"{h}h {m:02d}m {s:02d}s"


# ── Pipeline banner / panels ───────────────────────────────────────────────


def pipeline_banner(version: str, session: str, output_dir, from_step: int,
                    to_step: int) -> None:
    """Print a styled startup banner for direct (non-TUI) mode."""
    grid = Table.grid(padding=(0, 2))
    grid.add_column(style="bold cyan", justify="right")
    grid.add_column()
    grid.add_row("Version", f"v{version}")
    grid.add_row("Session", session)
    grid.add_row("Output", str(output_dir))
    grid.add_row("Steps", f"{from_step} \u2192 {to_step}")
    console.print(Panel(grid, title="[bold]SLEAP Pipeline[/bold]",
                        border_style="cyan", padding=(1, 2)))


STEP_SHORT_NAMES = {
    1: "ROI Selection", 2: "Merge+Crop", 3: "Motion Detect",
    4: "SLEAP Inference", 5: "Stitch+Merge",
    6: "Reconstruct", 7: "Metrics+Plots", 8: "Track Review",
    9: "Labelled Video", 10: "Notebook",
}


def step_start_panel(step_num: int, step_name: str) -> None:
    """Print a styled panel when a step begins."""
    short = STEP_SHORT_NAMES.get(step_num, step_name)
    console.print()
    console.print(Panel(
        f"[bold white]Step {step_num}:[/bold white] {short}",
        border_style="cyan", width=60))


def step_complete_panel(step_num: int, elapsed: float) -> None:
    """Print a completion line with elapsed time."""
    short = STEP_SHORT_NAMES.get(step_num, "")
    console.print(
        f"  [green]\u2713[/green] Step {step_num} ({short}) "
        f"completed in [bold]{format_duration(elapsed)}[/bold]")


def step_skip_panel(step_num: int) -> None:
    """Print a skip notice."""
    short = STEP_SHORT_NAMES.get(step_num, "")
    console.print(f"  [dim]\u2013 Step {step_num} ({short}) already complete, skipping[/dim]")


def step_fail_panel(step_num: int, error: str, elapsed: float) -> None:
    """Print a failure notice."""
    short = STEP_SHORT_NAMES.get(step_num, "")
    console.print(
        f"  [red]\u2717 Step {step_num} ({short}) FAILED "
        f"after {format_duration(elapsed)}[/red]")
    console.print(f"    [red]{error}[/red]")


def pipeline_finished_panel() -> None:
    """Print a success banner at pipeline completion."""
    console.print()
    console.print(Panel(
        "[bold green]\u2713 Pipeline finished successfully[/bold green]",
        border_style="green", width=60))


# ── Status table ───────────────────────────────────────────────────────────

_STATUS_STYLE = {
    "complete": ("[green]\u2713[/green]", "[green]complete[/green]"),
    "failed":   ("[red]\u2717[/red]",     "[bold red]FAILED[/bold red]"),
    "running":  ("[yellow]\u25b6[/yellow]", "[yellow]running[/yellow]"),
    "skipped":  ("[dim]\u2013[/dim]",     "[dim]skipped[/dim]"),
    "pending":  ("[dim]\u00b7[/dim]",     "[dim]pending[/dim]"),
}


def print_status_table(state) -> None:
    """Render a rich Table showing all pipeline steps and their status."""
    from sleap_pipeline.pipeline_state import STEP_NAMES, VALID_STEP_NUMS

    table = Table(title="Pipeline Status", show_header=True,
                  header_style="bold", border_style="dim",
                  title_style="bold cyan")
    table.add_column("#", style="dim", width=4, justify="right")
    table.add_column("Step", min_width=28)
    table.add_column("", width=3, justify="center")  # icon
    table.add_column("Status", width=12, justify="center")

    for step_num, name in zip(VALID_STEP_NUMS, STEP_NAMES):
        status = state.get_status(name)
        icon, styled = _STATUS_STYLE.get(status, ("?", status))
        short = STEP_SHORT_NAMES.get(step_num, name)
        table.add_row(str(step_num), short, icon, styled)

    console.print(table)


# ── Dependency check table ─────────────────────────────────────────────────


def deps_table_start(version: str) -> Table:
    """Create and return a dependency check table."""
    table = Table(title=f"sleap-pipeline v{version} \u2014 Dependencies",
                  show_header=True, header_style="bold",
                  border_style="dim", title_style="bold cyan")
    table.add_column("", width=3, justify="center")
    table.add_column("Package", min_width=25)
    table.add_column("Version / Info", min_width=20)
    return table


def deps_row_ok(table: Table, name: str, version: str) -> None:
    table.add_row("[green]\u2713[/green]", name, version)


def deps_row_fail(table: Table, name: str, hint: str = "") -> None:
    info = f"[red]NOT FOUND[/red]"
    if hint:
        info += f"  [dim]{hint}[/dim]"
    table.add_row("[red]\u2717[/red]", name, info)


def deps_row_info(table: Table, name: str, info: str) -> None:
    table.add_row("[dim]\u2013[/dim]", name, f"[dim]{info}[/dim]")


def deps_table_print(table: Table) -> None:
    console.print()
    console.print(table)
    console.print()


# ── SLEAP progress tracker (direct mode) ───────────────────────────────────

# Matches tqdm-style output: "450/1000" with "|" separator
_TQDM_RE = re.compile(r"(\d+)/(\d+)")


class SleapProgressTracker:
    """Live progress display for SLEAP inference subprocess output.

    Parses tqdm-style progress lines and shows a progress bar plus
    the most recent log lines in a panel below.
    """

    def __init__(self, chunk_label: str = "", max_lines: int = 6):
        self._label = chunk_label
        self._lines: deque = deque(maxlen=max_lines)
        self._current = 0
        self._total = 0
        self._progress = Progress(
            SpinnerColumn(),
            TextColumn("[bold]{task.description}"),
            BarColumn(bar_width=30),
            TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
            TextColumn("{task.completed}/{task.total}"),
            TimeElapsedColumn(),
        )
        self._task_id: Optional[TaskID] = None
        self._live: Optional[Live] = None

    def start(self) -> None:
        self._task_id = self._progress.add_task(
            self._label or "SLEAP", total=0)
        self._layout = Layout()
        self._layout.split_column(
            Layout(self._progress, name="progress", size=1),
            Layout(Text("Waiting for output..."), name="log", size=8),
        )
        self._live = Live(self._layout, console=console, refresh_per_second=4)
        self._live.start()

    def stop(self) -> None:
        if self._live:
            self._live.stop()
            self._live = None

    def feed_line(self, line: str) -> None:
        """Parse a line of SLEAP output and update the display."""
        if not line.strip():
            return

        # Check for tqdm progress pattern
        if "|" in line:
            match = _TQDM_RE.search(line)
            if match:
                self._current = int(match.group(1))
                self._total = int(match.group(2))
                if self._task_id is not None:
                    self._progress.update(
                        self._task_id,
                        completed=self._current,
                        total=self._total)
                self._update_live()
                return

        # Regular log line
        self._lines.append(line.strip())
        self._update_live()

    def _update_live(self) -> None:
        if not self._live:
            return
        log_text = Text("\n".join(self._lines)) if self._lines else Text(
            "Waiting for output...", style="dim")
        self._layout["log"].update(
            Panel(log_text, title="Recent Output", border_style="dim",
                  height=8))

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *args):
        self.stop()
