"""Output versioning and run management.

Tracks multiple runs per pipeline step, allowing users to rerun steps
without losing previous output and switch between run results.

Archive layout::

    archive/
    ├── step04/
    │   ├── run_001/
    │   │   └── sleap_predictions/chunk_*.predictions.slp
    │   ├── run_002_crashed/
    │   │   └── ...
    │   └── run_003/
    └── step07/
        └── run_001/

Key entry points:

- :meth:`prepare_for_rerun` — archive + delete before a fresh rerun
- :meth:`clean_crashed_output` — archive (tagged) + delete after a crash
- :meth:`restore_run` — swap an older run back into the root paths
"""

import json
import logging
import shutil
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

from sleap_pipeline.pipeline_state import STEP_NAMES

# Output file patterns produced by each step (relative to output_dir)
STEP_OUTPUTS: Dict[int, List[str]] = {
    1:  ["analysis_config.json"],
    2:  ["videos/merged.mp4", "videos/merged_cropped.mp4",
         "data/timestamp_data.csv", "data/video_metadata.json"],
    3:  ["videos/motion_shortened_*", "data/frame_remap.json"],
    4:  ["sleap_predictions/chunk_*.predictions.slp",
         "logs/chunk_*_sleap.log"],
    5:  ["data/stitched_shortened_tracks.slp"],
    6:  ["data/full_length_tracks.slp"],
    7:  ["data/metrics_perframe.csv", "data/metrics_rolling.csv",
         "data/metrics_cumulative.csv", "data/session_summary.csv",
         "data/interanimal_metrics.csv", "data/zone_transitions.csv",
         "plots/"],
    8:  ["data/stitched_shortened_tracks.slp",
         "data/stitched_shortened_tracks_backup.slp"],
    9:  ["videos/labelled_shortened.mp4", "videos/labelled_full.mp4"],
    10: [],  # notebook name varies — handled specially
}

MANIFEST_FILENAME = "run_manifest.json"
_MANIFEST_VERSION = 2


class RunManager:
    """Manage versioned output runs for each pipeline step.

    Each time a step is rerun, existing output is archived to a
    sequentially-numbered subfolder under ``archive/<stepNN>/``.
    The manifest (``run_manifest.json``) tracks all runs per step.
    """

    def __init__(self, output_dir: Path) -> None:
        self.output_dir = output_dir
        self.archive_dir = output_dir / "archive"
        self.manifest_path = output_dir / MANIFEST_FILENAME
        self._manifest: dict = self._load_manifest()
        self._migrate_if_needed()

    # ── Manifest I/O ───────────────────────────────────────────────────

    def _load_manifest(self) -> dict:
        if self.manifest_path.exists():
            with open(self.manifest_path) as fh:
                return json.load(fh)
        return {"version": _MANIFEST_VERSION, "steps": {}}

    def _save_manifest(self) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._manifest["version"] = _MANIFEST_VERSION
        with open(self.manifest_path, "w") as fh:
            json.dump(self._manifest, fh, indent=2)

    def _migrate_if_needed(self) -> None:
        """Migrate from v1 (flat ``runs/`` dir) to v2 (``archive/stepNN/run_NNN/``)."""
        old_runs_dir = self.output_dir / "runs"
        manifest_version = self._manifest.get("version", 1)

        if manifest_version >= _MANIFEST_VERSION and not old_runs_dir.exists():
            return

        migrated = False

        if manifest_version < _MANIFEST_VERSION:
            old_steps = self._manifest.get("steps", {})
            new_steps: Dict[str, dict] = {}
            for step_key, runs_or_info in old_steps.items():
                if isinstance(runs_or_info, list):
                    # v1: bare list of run dicts
                    new_steps[step_key] = {
                        "next_run_num": len(runs_or_info) + 1,
                        "runs": [],
                    }
                    for i, old_run in enumerate(runs_or_info, 1):
                        run_id = f"run_{i:03d}"
                        new_steps[step_key]["runs"].append({
                            "run_num": i,
                            "run_id": run_id,
                            "timestamp": old_run.get("timestamp", ""),
                            "files": old_run.get("files", []),
                            "crashed": False,
                        })
                        # Move archive dir if present
                        old_dir = old_runs_dir / old_run.get("run_id", "")
                        new_dir = self.archive_dir / step_key / run_id
                        if old_dir.exists() and not new_dir.exists():
                            new_dir.parent.mkdir(parents=True, exist_ok=True)
                            shutil.move(str(old_dir), str(new_dir))
                            migrated = True
                elif isinstance(runs_or_info, dict):
                    new_steps[step_key] = runs_or_info
            self._manifest["steps"] = new_steps
            self._save_manifest()

        # Clean up empty old runs/ directory
        if old_runs_dir.exists():
            try:
                if not any(old_runs_dir.iterdir()):
                    old_runs_dir.rmdir()
            except OSError:
                pass

        if migrated:
            logging.info("Migrated run archive from runs/ to archive/ format.")

    # ── Internal helpers ───────────────────────────────────────────────

    def _step_info(self, step_key: str) -> dict:
        return self._manifest["steps"].setdefault(
            step_key, {"next_run_num": 1, "runs": []})

    def _next_run_num(self, step_key: str) -> int:
        info = self._step_info(step_key)
        num = info.get("next_run_num", 1)
        info["next_run_num"] = num + 1
        return num

    def _delete_output_files(self, step_num: int) -> None:
        """Delete current output files for a step from standard paths."""
        for f in self._collect_output_files(step_num):
            if f.is_dir():
                shutil.rmtree(f, ignore_errors=True)
            elif f.exists():
                f.unlink(missing_ok=True)

    def _collect_output_files(self, step_num: int) -> List[Path]:
        """Collect existing output files for *step_num* using glob patterns."""
        patterns = STEP_OUTPUTS.get(step_num, [])
        files: List[Path] = []

        # Notebook name varies
        if step_num == 10:
            files.extend(self.output_dir.glob("analysis_*.ipynb"))
            return files

        for pattern in patterns:
            if pattern.endswith("/"):
                d = self.output_dir / pattern.rstrip("/")
                if d.is_dir():
                    files.append(d)
            elif "*" in pattern:
                files.extend(self.output_dir.glob(pattern))
            else:
                p = self.output_dir / pattern
                if p.exists():
                    files.append(p)

        return files

    # ── Public API ─────────────────────────────────────────────────────

    def archive_step_output(self, step_num: int,
                            crashed: bool = False) -> Optional[str]:
        """Archive current output files for *step_num*.

        Returns the run_id, or ``None`` if there is nothing to archive.
        If *crashed* is True the archive directory is tagged ``_crashed``.

        .. note:: This method copies but does **not** delete the root files.
           Use :meth:`prepare_for_rerun` or :meth:`clean_crashed_output`
           for the full archive-and-clear cycle.
        """
        files = self._collect_output_files(step_num)
        if not files:
            return None

        step_key = f"step{step_num:02d}"
        run_num = self._next_run_num(step_key)
        suffix = "_crashed" if crashed else ""
        run_id = f"run_{run_num:03d}{suffix}"
        archive_path = self.archive_dir / step_key / run_id
        archive_path.mkdir(parents=True, exist_ok=True)

        for src in files:
            rel = src.relative_to(self.output_dir)
            dst = archive_path / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            if src.is_dir():
                shutil.copytree(src, dst, dirs_exist_ok=True)
            else:
                shutil.copy2(src, dst)

        step_info = self._step_info(step_key)
        step_info["runs"].append({
            "run_num": run_num,
            "run_id": run_id,
            "timestamp": datetime.now().isoformat(),
            "files": [str(f.relative_to(self.output_dir)) for f in files],
            "crashed": crashed,
        })
        self._save_manifest()

        tag = " (crashed)" if crashed else ""
        logging.info(
            f"Step {step_num} output archived → "
            f"archive/{step_key}/{run_id}/{tag}")
        return run_id

    def prepare_for_rerun(self, step_num: int) -> Optional[str]:
        """Archive existing output and clear standard paths for a fresh rerun.

        This is the primary entry point for reruns.  It archives first,
        then deletes root-path copies so that step-internal file-existence
        checks will see no stale files.

        Returns the archive run_id, or ``None`` if nothing to archive.
        """
        run_id = self.archive_step_output(step_num)
        self._delete_output_files(step_num)
        return run_id

    def clean_crashed_output(self, step_num: int) -> Optional[str]:
        """Archive partial output from a crashed step, then clear root paths.

        Same as :meth:`prepare_for_rerun` but the archive directory is
        tagged ``_crashed`` so the user can distinguish clean from partial.
        """
        run_id = self.archive_step_output(step_num, crashed=True)
        self._delete_output_files(step_num)
        return run_id

    def remove_step_output(self, step_num: int) -> Optional[str]:
        """Archive and remove current output for *step_num*.

        Alias for :meth:`prepare_for_rerun` (backward-compatible name).
        """
        return self.prepare_for_rerun(step_num)

    def list_runs(self, step_num: int) -> List[dict]:
        """Return all recorded runs for *step_num*."""
        step_key = f"step{step_num:02d}"
        info = self._manifest["steps"].get(step_key, {})
        return info.get("runs", []) if isinstance(info, dict) else info

    def restore_run(self, step_num: int, run_id: str) -> bool:
        """Restore an archived run's files to the standard output paths.

        Archives and clears the current output first, then copies the
        specified run's files back into root.
        """
        step_key = f"step{step_num:02d}"
        info = self._manifest["steps"].get(step_key, {})
        runs = info.get("runs", []) if isinstance(info, dict) else info
        target_run = None
        for r in runs:
            if r["run_id"] == run_id:
                target_run = r
                break

        if target_run is None:
            logging.error(f"Run '{run_id}' not found for step {step_num}.")
            return False

        archive_path = self.archive_dir / step_key / run_id
        if not archive_path.exists():
            logging.error(f"Archive directory not found: {archive_path}")
            return False

        # Archive + clear current output first
        self.prepare_for_rerun(step_num)

        # Copy archived files back to standard paths
        for rel_path_str in target_run.get("files", []):
            src = archive_path / rel_path_str
            dst = self.output_dir / rel_path_str
            if not src.exists():
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            if src.is_dir():
                shutil.copytree(src, dst, dirs_exist_ok=True)
            else:
                shutil.copy2(src, dst)

        logging.info(f"Restored run {run_id} for step {step_num}.")
        return True

    def run_count(self, step_num: int) -> int:
        """Return the number of archived runs for *step_num*."""
        return len(self.list_runs(step_num))

    def run_counts(self) -> Dict[int, int]:
        """Return ``{step_num: count}`` for all steps with archived runs."""
        counts = {}
        for key, step_info in self._manifest["steps"].items():
            runs = (step_info.get("runs", [])
                    if isinstance(step_info, dict) else step_info)
            if runs:
                num = int(key.replace("step", ""))
                counts[num] = len(runs)
        return counts
