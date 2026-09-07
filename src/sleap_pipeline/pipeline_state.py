"""Pipeline state management, resume/crash recovery, and provenance ledger.

Each step's completion record includes provenance fields (config snapshot,
pipeline version, config values used) so that ``pipeline_state.json``
serves as the single audit trail for the entire session.
"""

import json
import logging
import platform
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional


# Canonical step names in execution order (7 steps)
STEP_NAMES: List[str] = [
    "step01_roi_selection",
    "step02_merge_crop",
    "step03_motion_detect",
    "step04_sleap_inference",
    # Algorithmic quality work, left on the motion-shortened timeline.
    "step05_stitch_merge",      # stitch fragments + interpolate short gaps
    # Manual work, on that same timeline, so the reviewer sees the frames and
    # identities the data actually has.
    "step06_correction",        # DIPLOMAT interactive correction + re-tracking
    # Everything derived, once the tracks are as good as they will get.
    "step07_expand_metrics",    # expand to original timeline + metric CSVs
    "step08_notebook",          # per-video Jupyter notebook
]

# Steps renamed when correction moved between the quality work and the
# expansion. Old pipeline_state.json files are keyed by name, so they are
# remapped on load rather than being silently treated as never-run.
_RENAMED_STEPS = {
    "step07_correction": "step06_correction",
    "step06_notebook": "step08_notebook",
}

# Map step number -> step name
STEP_NUM_TO_NAME: Dict[int, str] = {
    i + 1: name for i, name in enumerate(STEP_NAMES)
}

# Valid step numbers (for iteration)
VALID_STEP_NUMS: List[int] = list(range(1, len(STEP_NAMES) + 1))

VALID_STATUSES = {"pending", "running", "complete", "failed", "skipped"}

STATE_FILENAME = "pipeline_state.json"


class PipelineState:
    """Track pipeline step completion for resume and crash recovery.

    Persists state as a JSON file in the session output directory.
    """

    def __init__(self, session_dir: Path, session_id: str = "",
                 video_id: str = "") -> None:
        self.session_dir = session_dir
        self.state_path = session_dir / STATE_FILENAME
        self.session_id = session_id or session_dir.name
        self._video_id = video_id
        self._data: dict = {}
        self._load_or_init()

    def _load_or_init(self) -> None:
        if self.state_path.exists():
            with open(self.state_path) as fh:
                self._data = json.load(fh)
            self._migrate_renamed_steps()
            # Recover any steps left in "running" state (crash detection)
            for name, info in self._data.get("steps", {}).items():
                if info.get("status") == "running":
                    logging.warning(
                        f"Step '{name}' was left in 'running' state "
                        f"(probable crash). Marking as 'failed'.")
                    info["status"] = "failed"
                    info["error"] = "Interrupted (crash or forced exit)"
                    info["needs_cleanup"] = True
            self._save()
            logging.info(f"Pipeline state loaded from {self.state_path.name}")
        else:
            self._data = {
                "session_id": self.session_id,
                "started_at": datetime.now().isoformat(),
                "steps": {
                    name: {"status": "pending"}
                    for name in STEP_NAMES
                },
            }
            if self._video_id:
                self._data["video_id"] = self._video_id
            self._save()

    def _migrate_renamed_steps(self) -> None:
        """Carry recorded status across the step renames.

        State files key steps by name, so a rename would otherwise read as
        "never run" and silently offer to redo completed work. Any step missing
        after the remap is added as pending, which is what a genuinely new step
        should be.
        """
        steps = self._data.setdefault("steps", {})
        for old_name, new_name in _RENAMED_STEPS.items():
            if old_name in steps and new_name not in steps:
                steps[new_name] = steps.pop(old_name)
                logging.info(f"Pipeline state: '{old_name}' -> '{new_name}'")
            else:
                steps.pop(old_name, None)

        for name in STEP_NAMES:
            steps.setdefault(name, {"status": "pending"})

    def _save(self) -> None:
        self.session_dir.mkdir(parents=True, exist_ok=True)
        with open(self.state_path, "w") as fh:
            json.dump(self._data, fh, indent=2)

    # ── Step status ─────────────────────────────────────────────────────────

    def get_status(self, step_name: str) -> str:
        return self._data["steps"].get(step_name, {}).get("status", "pending")

    def mark_running(self, step_name: str) -> None:
        self._data["steps"].setdefault(step_name, {})
        self._data["steps"][step_name]["status"] = "running"
        self._data["steps"][step_name]["started_at"] = datetime.now().isoformat()
        self._save()

    def mark_complete(
        self,
        step_name: str,
        outputs: Optional[List[str]] = None,
        config_snapshot: Optional[str] = None,
        config_hash: Optional[str] = None,
        config_values: Optional[Dict[str, object]] = None,
        inputs: Optional[List[str]] = None,
    ) -> None:
        info = self._data["steps"].setdefault(step_name, {})
        info["status"] = "complete"
        info["completed_at"] = datetime.now().isoformat()
        if outputs:
            info["outputs"] = outputs
        # Provenance fields
        if config_snapshot:
            info["config_snapshot"] = config_snapshot
        if config_hash:
            info["config_hash"] = config_hash
        if config_values is not None:
            info["config_values_used"] = config_values
        if inputs:
            info["inputs"] = inputs
        from sleap_pipeline import __version__
        info["pipeline_version"] = __version__
        info["platform"] = platform.platform()
        info["python_version"] = sys.version.split()[0]
        self._save()

    def mark_failed(self, step_name: str, error: str = "") -> None:
        info = self._data["steps"].setdefault(step_name, {})
        info["status"] = "failed"
        info["error"] = error
        info["failed_at"] = datetime.now().isoformat()
        self._save()

    def mark_skipped(self, step_name: str, reason: str = "") -> None:
        info = self._data["steps"].setdefault(step_name, {})
        info["status"] = "skipped"
        if reason:
            info["reason"] = reason
        self._save()

    def reset_step(self, step_name: str) -> None:
        self._data["steps"][step_name] = {"status": "pending"}
        self._save()

    def needs_cleanup(self, step_name: str) -> bool:
        """True if a step crashed and its partial output should be cleared."""
        return bool(
            self._data["steps"].get(step_name, {}).get("needs_cleanup"))

    def clear_cleanup_flag(self, step_name: str) -> None:
        """Remove the needs_cleanup flag after output has been cleared."""
        info = self._data["steps"].get(step_name, {})
        info.pop("needs_cleanup", None)
        self._save()

    def invalidate_downstream(self, step_num: int) -> List[str]:
        """Reset all steps after *step_num* to 'pending'.

        Called when a step's output changes (rerun or restore) so that
        downstream steps re-run with fresh upstream data.
        Returns the list of step names that were reset.
        """
        reset_names: List[str] = []
        for i, name in enumerate(STEP_NAMES):
            if i + 1 <= step_num:
                continue
            status = self.get_status(name)
            if status in ("complete", "failed"):
                self._data["steps"][name] = {"status": "pending"}
                reset_names.append(name)
        if reset_names:
            self._save()
            logging.info(
                f"Invalidated downstream steps: "
                f"{', '.join(reset_names)}")
        return reset_names

    # ── Queries ─────────────────────────────────────────────────────────────

    def is_complete(self, step_name: str) -> bool:
        return self.get_status(step_name) == "complete"

    def get_resume_step(self) -> Optional[str]:
        """Return the first step that is not complete or skipped."""
        for name in STEP_NAMES:
            status = self.get_status(name)
            if status not in ("complete", "skipped"):
                return name
        return None

    def summary(self) -> Dict[str, str]:
        """Return {step_name: status} for all steps."""
        return {
            name: self.get_status(name) for name in STEP_NAMES
        }

    def print_status(self) -> None:
        """Print a formatted status table (rich on console, plain in log)."""
        from sleap_pipeline.terminal_ui import print_status_table
        print_status_table(self)
        # Also log plain text for the file handler
        for step_num, name in zip(VALID_STEP_NUMS, STEP_NAMES):
            status = self.get_status(name)
            logging.info(f"  Step {step_num:02d}: {name:30s}  ({status})")

    # ── Prerequisites ───────────────────────────────────────────────────────

    def validate_prerequisites(self, step_name: str) -> List[str]:
        """Return list of missing prerequisite steps (not complete/skipped).

        Each step requires all previous steps to be complete or skipped.
        """
        missing = []
        for name in STEP_NAMES:
            if name == step_name:
                break
            status = self.get_status(name)
            if status not in ("complete", "skipped"):
                missing.append(name)
        return missing

    # ── Metadata ────────────────────────────────────────────────────────────

    def set_metadata(self, key: str, value) -> None:
        self._data[key] = value
        self._save()

    def get_metadata(self, key: str, default=None):
        return self._data.get(key, default)

    # ── Provenance queries ─────────────────────────────────────────────────

    def get_step_info(self, step_name: str) -> dict:
        """Return the full info dict for a step (status + provenance)."""
        return dict(self._data["steps"].get(step_name, {}))

    def all_steps_info(self) -> Dict[str, dict]:
        """Return {step_name: info_dict} for all steps."""
        return {
            name: self.get_step_info(name) for name in STEP_NAMES
        }
