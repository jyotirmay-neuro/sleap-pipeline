"""Command parser for the pipeline TUI.

Parses user input from the command bar and returns structured Command
objects for the app to dispatch.
"""

import os
import platform
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

from sleap_pipeline.config import CONFIG_FILENAME, DEFAULTS, ConfigManager
from sleap_pipeline.pipeline_state import STEP_NAMES
from sleap_pipeline.run_manager import RunManager


@dataclass
class Command:
    action: str          # run, repeat, remove, status, config, configs,
                         # use, use_config, runs, help, quit
    steps: List[int] = field(default_factory=list)  # step numbers
    force: bool = False
    run_id: str = ""     # for 'use' command (step run) or snapshot id
    raw: str = ""        # original input


def parse(text: str) -> Optional[Command]:
    """Parse user input into a Command.

    Returns None if input is empty or unparseable.
    """
    text = text.strip()
    if not text:
        return None

    parts = text.split()
    action = parts[0].lower()

    # quit / exit / q
    if action in ("quit", "exit", "q"):
        return Command(action="quit", raw=text)

    # help
    if action in ("help", "h", "?"):
        return Command(action="help", raw=text)

    # status
    if action == "status":
        return Command(action="status", raw=text)

    # config / edit — open base config in editor
    if action in ("config", "edit"):
        return Command(action="config", raw=text)

    # configs — list available config snapshots
    if action == "configs":
        return Command(action="configs", raw=text)

    # run <N> or run <N>-<M> or run <N> --force
    if action == "run" and len(parts) >= 2:
        force = "--force" in parts
        step_arg = parts[1]
        steps = _parse_step_range(step_arg)
        if steps:
            return Command(action="run", steps=steps, force=force, raw=text)

    # repeat <N>  (alias for run <N> --force with archive)
    if action == "repeat" and len(parts) >= 2:
        steps = _parse_step_range(parts[1])
        if steps:
            return Command(action="repeat", steps=steps, force=True, raw=text)

    # remove <N>
    if action == "remove" and len(parts) >= 2:
        steps = _parse_step_range(parts[1])
        if steps:
            return Command(action="remove", steps=steps, raw=text)

    # runs <N>
    if action == "runs" and len(parts) >= 2:
        try:
            step_num = int(parts[1])
            if 1 <= step_num <= 11:
                return Command(action="runs", steps=[step_num], raw=text)
        except ValueError:
            pass

    # done <N>  — manually mark a multi-session step as complete
    if action == "done" and len(parts) >= 2:
        steps = _parse_step_range(parts[1])
        if steps:
            return Command(action="done", steps=steps, raw=text)

    # use config:<snapshot_id>  — switch to a specific config snapshot
    if action == "use" and len(parts) >= 2:
        cfg_match = re.match(r"config:(.+)", parts[1])
        if cfg_match:
            snap_id = cfg_match.group(1)
            return Command(action="use_config", run_id=snap_id, raw=text)

        # use <N>:<run_id>  — restore a step's archived run
        match = re.match(r"(\d+):(.+)", parts[1])
        if match:
            step_num = int(match.group(1))
            run_id = match.group(2)
            if 1 <= step_num <= 11:
                return Command(action="use", steps=[step_num],
                               run_id=run_id, raw=text)

    return None  # Unparseable


def _parse_step_range(s: str) -> List[int]:
    """Parse '4', '4-8', or similar into a list of step numbers."""
    # Range: 4-8
    m = re.match(r"(\d+)\s*[-–]\s*(\d+)", s)
    if m:
        a, b = int(m.group(1)), int(m.group(2))
        if 1 <= a <= 11 and 1 <= b <= 11 and a <= b:
            return list(range(a, b + 1))
        return []

    # Single: 4
    try:
        n = int(s)
        if 1 <= n <= 11:
            return [n]
    except ValueError:
        pass
    return []


def open_config(config_mgr: ConfigManager) -> str:
    """Open the session base config in the system editor.

    Returns a status message.
    """
    cfg_path = config_mgr.base_config_path

    # Ensure base config exists
    config_mgr.ensure_base_config()

    msg = ""

    # Open in system editor
    try:
        if platform.system() == "Windows":
            # Use 'cmd /c start' instead of os.startfile() to avoid
            # ShellExecuteW sending escape sequences that corrupt the
            # Textual TUI terminal.
            subprocess.Popen(
                ["cmd", "/c", "start", "", str(cfg_path)],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
        elif platform.system() == "Darwin":
            subprocess.Popen(["open", str(cfg_path)])
        else:
            editor = os.environ.get("EDITOR", "nano")
            subprocess.Popen([editor, str(cfg_path)])
        msg = (f"Opened {cfg_path.name} in editor.\n"
               f"[dim]Path: {cfg_path}[/dim]\n"
               f"[dim]Save the file, then it will be snapshotted "
               f"automatically.[/dim]")
    except Exception as exc:
        msg = f"Could not open editor: {exc}\nConfig is at: {cfg_path}"

    return msg


def format_runs_list(run_manager: RunManager, step_num: int) -> str:
    """Format a list of archived runs for a step."""
    runs = run_manager.list_runs(step_num)
    if not runs:
        return f"No archived runs for step {step_num}."

    lines = [f"Archived runs for step {step_num}:"]
    for i, r in enumerate(runs, 1):
        ts = r.get("timestamp", "?")[:19]
        run_id = r.get("run_id", "?")
        n_files = len(r.get("files", []))
        tag = " [crashed]" if r.get("crashed") else ""
        lines.append(f"  {i}. {run_id}  ({ts})  [{n_files} file(s)]{tag}")
    lines.append(f"\nRestore with: use {step_num}:<run_id>")
    return "\n".join(lines)


def format_configs_list(config_mgr: ConfigManager) -> str:
    """Format a list of available config snapshots."""
    snapshots = config_mgr.list_snapshots()
    if not snapshots:
        return "No config snapshots found."

    lines = ["[bold cyan]Config Snapshots[/bold cyan]"]
    lines.append(f"  Base config: {config_mgr.base_config_path}")
    lines.append(f"  Snapshots in: {config_mgr._snap_dir}")
    lines.append("")

    for i, snap in enumerate(snapshots, 1):
        marker = " [green]<- active[/green]" if snap["active"] else ""
        lines.append(
            f"  {i}. {snap['id']}  ({snap['timestamp']})  "
            f"hash:{snap['hash'][:12]}{marker}")

    lines.append("")
    lines.append("[dim]Switch with: use config:<snapshot_id>[/dim]")
    lines.append("[dim]WARNING: Do not edit snapshot files manually.[/dim]")
    return "\n".join(lines)
