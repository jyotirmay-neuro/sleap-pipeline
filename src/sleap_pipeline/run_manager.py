"""Output versioning and run management.

Tracks multiple runs per pipeline step, allowing users to rerun steps
without losing previous output and switch between run results.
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


class RunManager:
    """Manage versioned output runs for each pipeline step.

    Each time a step is rerun, existing output is archived to a
    timestamped subfolder under ``runs/``.  The manifest tracks all
    runs and which one is currently active (i.e., whose files live at
    the standard output paths).
    """

    def __init__(self, output_dir: Path) -> None:
        self.output_dir = output_dir
        self.runs_dir = output_dir / "runs"
        self.manifest_path = output_dir / MANIFEST_FILENAME
        self._manifest: dict = self._load_manifest()

    # ── Manifest I/O ───────────────────────────────────────────────────

    def _load_manifest(self) -> dict:
        if self.manifest_path.exists():
            with open(self.manifest_path) as fh:
                return json.load(fh)
        return {"steps": {}}

    def _save_manifest(self) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        with open(self.manifest_path, "w") as fh:
            json.dump(self._manifest, fh, indent=2)

    # ── Public API ─────────────────────────────────────────────────────

    def archive_step_output(self, step_num: int) -> Optional[str]:
        """Archive current output files for *step_num* before a rerun.

        Returns the run_id of the archived run, or None if nothing to
        archive.
        """
        files = self._collect_output_files(step_num)
        if not files:
            return None

        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        step_key = f"step{step_num:02d}"
        run_id = f"{step_key}_{ts}"
        archive_dir = self.runs_dir / run_id
        archive_dir.mkdir(parents=True, exist_ok=True)

        for src in files:
            rel = src.relative_to(self.output_dir)
            dst = archive_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            if src.is_dir():
                shutil.copytree(src, dst, dirs_exist_ok=True)
            else:
                shutil.copy2(src, dst)

        # Record in manifest
        runs = self._manifest["steps"].setdefault(step_key, [])
        runs.append({
            "run_id": run_id,
            "timestamp": datetime.now().isoformat(),
            "files": [str(f.relative_to(self.output_dir)) for f in files],
            "active": False,
        })
        # Mark the most recent standard-path output as "active" implicitly
        self._save_manifest()

        logging.info(f"Archived step {step_num} output to runs/{run_id}/")
        return run_id

    def list_runs(self, step_num: int) -> List[dict]:
        """Return all recorded runs for *step_num*."""
        step_key = f"step{step_num:02d}"
        return self._manifest["steps"].get(step_key, [])

    def restore_run(self, step_num: int, run_id: str) -> bool:
        """Restore an archived run's files to the standard output paths.

        Archives the current output first (if any), then copies the
        specified run's files back.
        """
        step_key = f"step{step_num:02d}"
        runs = self._manifest["steps"].get(step_key, [])
        target_run = None
        for r in runs:
            if r["run_id"] == run_id:
                target_run = r
                break

        if target_run is None:
            logging.error(f"Run '{run_id}' not found for step {step_num}.")
            return False

        archive_dir = self.runs_dir / run_id
        if not archive_dir.exists():
            logging.error(f"Archive directory not found: {archive_dir}")
            return False

        # Archive current output first
        self.archive_step_output(step_num)

        # Copy archived files back to standard paths
        for rel_path_str in target_run.get("files", []):
            src = archive_dir / rel_path_str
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

    def remove_step_output(self, step_num: int) -> Optional[str]:
        """Archive and remove current output for *step_num*.

        Returns the archive run_id, or None if nothing to remove.
        """
        run_id = self.archive_step_output(step_num)
        if run_id is None:
            return None

        # Delete the standard-path copies
        files = self._collect_output_files(step_num)
        for f in files:
            if f.is_dir():
                shutil.rmtree(f, ignore_errors=True)
            elif f.exists():
                f.unlink(missing_ok=True)

        logging.info(f"Removed step {step_num} output (archived as {run_id}).")
        return run_id

    def run_count(self, step_num: int) -> int:
        """Return the number of archived runs for *step_num*."""
        step_key = f"step{step_num:02d}"
        return len(self._manifest["steps"].get(step_key, []))

    def run_counts(self) -> Dict[int, int]:
        """Return {step_num: count} for all steps with archived runs."""
        counts = {}
        for key, runs in self._manifest["steps"].items():
            if runs:
                num = int(key.replace("step", ""))
                counts[num] = len(runs)
        return counts

    # ── Internals ──────────────────────────────────────────────────────

    def _collect_output_files(self, step_num: int) -> List[Path]:
        """Collect existing output files for *step_num* using glob patterns."""
        patterns = STEP_OUTPUTS.get(step_num, [])
        files: List[Path] = []

        # Handle step 11 specially (notebook name varies)
        if step_num == 11:
            for nb in self.output_dir.glob("analysis_*.ipynb"):
                files.append(nb)
            return files

        for pattern in patterns:
            if pattern.endswith("/"):
                # Directory pattern (e.g. "plots/")
                d = self.output_dir / pattern.rstrip("/")
                if d.is_dir():
                    files.append(d)
            elif "*" in pattern:
                # Glob pattern
                files.extend(self.output_dir.glob(pattern))
            else:
                # Exact file
                p = self.output_dir / pattern
                if p.exists():
                    files.append(p)

        return files
