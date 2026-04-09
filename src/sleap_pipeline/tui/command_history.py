"""Persistent command history for the pipeline TUI.

History is stored per session in <output_dir>/command_history.json so
it survives across multiple runs of the same video/folder.
"""

import json
from pathlib import Path

HISTORY_FILENAME = "command_history.json"
MAX_HISTORY = 200


class CommandHistory:
    """Per-session persistent command history with up/down navigation.

    Usage::

        history = CommandHistory(output_dir)
        history.push("run 1-5")          # after a command is executed
        text = history.navigate_up("")   # arrow-up pressed
        text = history.navigate_down()   # arrow-down pressed
    """

    def __init__(self, session_dir: Path) -> None:
        self._path = session_dir / HISTORY_FILENAME
        self._entries: list[str] = []
        self._cursor: int = -1   # -1 = live prompt (not navigating)
        self._draft: str = ""    # saved current input when navigating up
        self._load()

    # ── Persistence ────────────────────────────────────────────────────

    def _load(self) -> None:
        if not self._path.exists():
            return
        try:
            data = json.loads(self._path.read_text(encoding="utf-8"))
            self._entries = data.get("history", [])[-MAX_HISTORY:]
        except Exception:
            self._entries = []

    def _save(self) -> None:
        try:
            self._path.write_text(
                json.dumps({"history": self._entries}, indent=2),
                encoding="utf-8",
            )
        except Exception:
            pass

    # ── Mutation ───────────────────────────────────────────────────────

    def push(self, text: str) -> None:
        """Add an executed command to history and persist to disk."""
        text = text.strip()
        if not text:
            return
        # Skip duplicate of the most recent entry
        if self._entries and self._entries[-1] == text:
            self._cursor = -1
            self._draft = ""
            return
        self._entries.append(text)
        if len(self._entries) > MAX_HISTORY:
            self._entries = self._entries[-MAX_HISTORY:]
        self._cursor = -1
        self._draft = ""
        self._save()

    # ── Navigation ─────────────────────────────────────────────────────

    def navigate_up(self, current_text: str) -> str:
        """Return the previous (older) command.  Call on ↑ key press."""
        if not self._entries:
            return current_text
        if self._cursor == -1:
            # First ↑: save draft and jump to the most recent entry
            self._draft = current_text
            self._cursor = len(self._entries) - 1
        elif self._cursor > 0:
            self._cursor -= 1
        return self._entries[self._cursor]

    def navigate_down(self) -> str:
        """Return the next (newer) command.  Call on ↓ key press."""
        if self._cursor == -1:
            return ""
        self._cursor += 1
        if self._cursor >= len(self._entries):
            self._cursor = -1
            return self._draft
        return self._entries[self._cursor]

    def reset_cursor(self) -> None:
        """Reset navigation position (e.g. when the user clears input)."""
        self._cursor = -1
        self._draft = ""

    # ── Introspection ──────────────────────────────────────────────────

    def __len__(self) -> int:
        return len(self._entries)
