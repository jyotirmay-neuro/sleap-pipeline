"""Experiment registry — multi-video experiment management.

An experiment is a directory containing:
- ``experiment.yaml``  — authoritative metadata, video registry, canonical lists
- ``config/``          — shared pipeline_config.yaml
- ``videos/``          — per-video output subdirectories
- ``aggregate/``       — cross-video metrics and notebook
- ``logs/``            — dispatcher log

Usage::

    exp = Experiment.create(Path("/data/my_exp"), name="dose-response-2026")
    exp = Experiment.load(Path("/data/my_exp"))
    vid = exp.add_video(source_dir=Path("/raw/sess01"),
                        condition="ctrl", replicate=1, label="sess01")
    for v in exp.list_videos():
        print(v["id"], v["condition"], v["dir_name"])
"""

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from sleap_pipeline import __version__

logger = logging.getLogger(__name__)

EXPERIMENT_FILENAME = "experiment.yaml"
AGGREGATE_META_FILENAME = ".aggregate_meta.json"


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _deep_merge(base: dict, override: dict) -> dict:
    result = base.copy()
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(result.get(k), dict):
            result[k] = _deep_merge(result[k], v)
        else:
            result[k] = v
    return result


class ExperimentError(Exception):
    pass


class Experiment:
    """Load, create, and mutate experiment metadata.

    All writes go through :meth:`_save`, which holds a file lock for the
    full read-modify-write cycle.  Use :meth:`load` or :meth:`create` as
    entry points.
    """

    SCHEMA_VERSION = 1

    def __init__(self, root: Path, data: dict) -> None:
        self.root = root
        self._data = data

    # ── Construction ────────────────────────────────────────────────────────

    @classmethod
    def create(
        cls,
        root: Path,
        name: str,
        description: str = "",
        expected_fps: float = 25.0,
        fps_tolerance: float = 0.5,
        accustomisation_sec: float = 0.0,
        exp_duration_sec: Optional[float] = None,
        conditions: Optional[List[str]] = None,
        zones: Optional[List[str]] = None,
        objects: Optional[List[str]] = None,
        skeleton_nodes: Optional[List[str]] = None,
    ) -> "Experiment":
        """Scaffold a new experiment directory and write ``experiment.yaml``."""
        root = root.resolve()
        yaml_path = root / EXPERIMENT_FILENAME
        if yaml_path.exists():
            raise ExperimentError(
                f"Experiment already exists at {root}. Use Experiment.load().")

        root.mkdir(parents=True, exist_ok=True)
        (root / "config").mkdir(exist_ok=True)
        (root / "videos").mkdir(exist_ok=True)
        (root / "aggregate").mkdir(exist_ok=True)
        (root / "logs").mkdir(exist_ok=True)

        data: dict = {
            "schema_version": cls.SCHEMA_VERSION,
            "name": name,
            "description": description,
            "created_at": _utcnow(),
            "pipeline_version": __version__,
            "canonical": {
                "zones": zones or [],
                "objects": objects or [],
                "skeleton_nodes": skeleton_nodes or [],
            },
            "expected": {
                "fps": expected_fps,
                "fps_tolerance": fps_tolerance,
            },
            "conditions": conditions or [],
            "defaults": {
                "accustomisation_sec": accustomisation_sec,
                "exp_duration_sec": exp_duration_sec,
            },
            "videos": [],
            "aggregate": {
                "last_built_at": None,
                "videos_at_build": [],
            },
        }
        exp = cls(root, data)
        exp._save()
        logger.info(f"Experiment created: {name} at {root}")
        return exp

    @classmethod
    def load(cls, root: Path) -> "Experiment":
        """Load an existing experiment from *root*."""
        root = root.resolve()
        yaml_path = root / EXPERIMENT_FILENAME
        if not yaml_path.exists():
            raise ExperimentError(
                f"No experiment.yaml found at {root}. "
                "Use Experiment.create() or --new flag.")
        with open(yaml_path, encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
        exp = cls(root, data)
        logger.info(f"Experiment loaded: {data.get('name', '?')} from {root}")
        return exp

    @classmethod
    def is_experiment(cls, path: Path) -> bool:
        """Return True if *path* contains a valid experiment.yaml."""
        return (path / EXPERIMENT_FILENAME).exists()

    # ── Properties ──────────────────────────────────────────────────────────

    @property
    def name(self) -> str:
        return self._data.get("name", "")

    @property
    def yaml_path(self) -> Path:
        return self.root / EXPERIMENT_FILENAME

    @property
    def config_dir(self) -> Path:
        return self.root / "config"

    @property
    def videos_dir(self) -> Path:
        return self.root / "videos"

    @property
    def aggregate_dir(self) -> Path:
        return self.root / "aggregate"

    @property
    def logs_dir(self) -> Path:
        return self.root / "logs"

    @property
    def canonical(self) -> dict:
        return self._data.get("canonical", {})

    @property
    def canonical_zones(self) -> List[str]:
        return list(self._data.get("canonical", {}).get("zones", []))

    @property
    def canonical_objects(self) -> List[str]:
        return list(self._data.get("canonical", {}).get("objects", []))

    @property
    def conditions(self) -> List[str]:
        return list(self._data.get("conditions", []))

    @property
    def analysis_comparison_pairs(self) -> list:
        return list(self._data.get("analysis", {}).get("comparison_pairs", []))

    @property
    def analysis_stat_test(self) -> str:
        return self._data.get("analysis", {}).get("stat_test", "mann_whitney")

    @property
    def analysis_alpha(self) -> float:
        return float(self._data.get("analysis", {}).get("alpha", 0.05))

    @property
    def analysis_effect_size(self) -> str:
        return self._data.get("analysis", {}).get("effect_size", "cohens_d")

    @property
    def analysis_mc_correction(self) -> str:
        return self._data.get("analysis", {}).get(
            "multiple_comparison_correction", "bonferroni")

    @property
    def expected_n_animals(self) -> dict:
        return dict(self._data.get("expected", {}).get(
            "n_animals_per_condition", {}))

    @property
    def expected_fps(self) -> Optional[float]:
        return self._data.get("expected", {}).get("fps")

    @property
    def fps_tolerance(self) -> float:
        return self._data.get("expected", {}).get("fps_tolerance", 0.5)

    @property
    def defaults(self) -> dict:
        return self._data.get("defaults", {})

    # ── Video registry ───────────────────────────────────────────────────────

    def add_video(
        self,
        source_dir: Path,
        condition: str,
        replicate: int,
        label: Optional[str] = None,
    ) -> str:
        """Register a new video in the experiment.

        Creates the per-video output directory and writes ``source.json``.
        Returns the video registry entry dict.
        """
        source_dir = source_dir.resolve()
        if not source_dir.exists():
            raise ExperimentError(f"Source directory not found: {source_dir}")

        # Condition: append if unknown, with log warning
        if condition not in self._data.get("conditions", []):
            logger.warning(
                f"Condition '{condition}' not in declared conditions "
                f"{self._data.get('conditions', [])}. Appending.")
            self._data.setdefault("conditions", []).append(condition)

        # Stable video ID
        vid_id = self._next_vid_id()

        # Directory name: vid01__[label__]cond__repNN
        label_part = f"__{label}" if label else ""
        dir_name = (
            f"{vid_id}__{label or source_dir.name}__{condition}__rep{replicate:02d}"
        )

        vid_dir = self.videos_dir / dir_name
        vid_dir.mkdir(parents=True, exist_ok=True)
        (vid_dir / "data").mkdir(exist_ok=True)
        (vid_dir / "videos").mkdir(exist_ok=True)
        (vid_dir / "sleap_predictions").mkdir(exist_ok=True)
        (vid_dir / "logs").mkdir(exist_ok=True)

        # source.json
        source_meta = {
            "source_dir": str(source_dir),
            "added_at": _utcnow(),
            "label": label or source_dir.name,
        }
        with open(vid_dir / "source.json", "w", encoding="utf-8") as fh:
            json.dump(source_meta, fh, indent=2)

        entry: dict = {
            "id": vid_id,
            "dir_name": dir_name,
            "label": label or source_dir.name,
            "source_dir": str(source_dir),
            "condition": condition,
            "replicate": replicate,
            "added_at": _utcnow(),
            "accustomisation_sec": None,   # None = inherit from defaults
            "exp_duration_sec": None,
            "detected_fps": None,
            "fps_override_accepted": False,
        }
        self._data.setdefault("videos", []).append(entry)
        self._save()
        logger.info(f"Added video {vid_id} ({condition} rep{replicate}) -> {dir_name}")
        return vid_id

    def list_videos(self) -> List[dict]:
        """Return all registered video entries (copies)."""
        return [dict(v) for v in self._data.get("videos", [])]

    def get_video(self, vid_id: str) -> Optional[dict]:
        """Return a video entry by ID, or None."""
        for v in self._data.get("videos", []):
            if v["id"] == vid_id:
                return dict(v)
        return None

    def get_video_dir(self, vid_id: str) -> Optional[Path]:
        """Return the per-video output directory path, or None."""
        entry = self.get_video(vid_id)
        if entry is None:
            return None
        return self.videos_dir / entry["dir_name"]

    def update_video(self, vid_id: str, **kwargs: Any) -> None:
        """Update fields on a video entry and save."""
        for v in self._data.get("videos", []):
            if v["id"] == vid_id:
                v.update(kwargs)
                self._save()
                return
        raise ExperimentError(f"Video '{vid_id}' not found.")

    def remove_video(self, vid_id: str, delete_dir: bool = False) -> None:
        """Remove a video from the registry (and optionally its directory)."""
        videos = self._data.get("videos", [])
        entry = next((v for v in videos if v["id"] == vid_id), None)
        if entry is None:
            raise ExperimentError(f"Video '{vid_id}' not found.")
        self._data["videos"] = [v for v in videos if v["id"] != vid_id]
        if delete_dir:
            vid_dir = self.videos_dir / entry["dir_name"]
            if vid_dir.exists():
                import shutil
                shutil.rmtree(vid_dir)
                logger.info(f"Deleted video directory: {vid_dir}")
        self._save()
        logger.info(f"Removed video {vid_id} from registry.")

    # ── Condition / canonical management ────────────────────────────────────

    def add_canonical_zone(self, name: str) -> None:
        zones = self._data.setdefault("canonical", {}).setdefault("zones", [])
        if name not in zones:
            zones.append(name)
            self._save()
            logger.info(f"Added canonical zone: {name}")

    def add_canonical_object(self, name: str) -> None:
        objects = self._data.setdefault("canonical", {}).setdefault("objects", [])
        if name not in objects:
            objects.append(name)
            self._save()
            logger.info(f"Added canonical object: {name}")

    def add_condition(self, name: str) -> None:
        conditions = self._data.setdefault("conditions", [])
        if name not in conditions:
            conditions.append(name)
            self._save()
            logger.info(f"Added condition: {name}")

    def set_analysis_config(
        self,
        comparison_pairs: list | None = None,
        stat_test: str | None = None,
        alpha: float | None = None,
        effect_size: str | None = None,
        multiple_comparison_correction: str | None = None,
    ) -> None:
        """Update the analysis section of experiment.yaml."""
        current = self._data.setdefault("analysis", {})
        if comparison_pairs is not None:
            current["comparison_pairs"] = comparison_pairs
        if stat_test is not None:
            current["stat_test"] = stat_test
        if alpha is not None:
            current["alpha"] = float(alpha)
        if effect_size is not None:
            current["effect_size"] = effect_size
        if multiple_comparison_correction is not None:
            current["multiple_comparison_correction"] = multiple_comparison_correction
        self._save()

    # ── Aggregate staleness ──────────────────────────────────────────────────

    def aggregate_is_stale(self) -> bool:
        """Return True if any video completed after last aggregate build."""
        agg = self._data.get("aggregate", {})
        last_built = agg.get("last_built_at")
        if last_built is None:
            return bool(self._data.get("videos"))

        # Check aggregate meta file for more precise info
        meta_path = self.aggregate_dir / AGGREGATE_META_FILENAME
        if meta_path.exists():
            with open(meta_path, encoding="utf-8") as fh:
                meta = json.load(fh)
            built_ids = set(meta.get("videos_at_build", []))
            current_ids = {v["id"] for v in self._data.get("videos", [])}
            if built_ids != current_ids:
                return True
        return False

    def stale_video_count(self) -> int:
        """Number of videos added/updated after last aggregate build."""
        agg = self._data.get("aggregate", {})
        built_ids = set(agg.get("videos_at_build", []))
        current_ids = {v["id"] for v in self._data.get("videos", [])}
        return len(current_ids - built_ids)

    def mark_aggregate_built(self, video_ids: List[str]) -> None:
        """Record that the aggregate was just built for *video_ids*."""
        agg = self._data.setdefault("aggregate", {})
        agg["last_built_at"] = _utcnow()
        agg["videos_at_build"] = list(video_ids)
        self._save()

        # Also write .aggregate_meta.json
        meta_path = self.aggregate_dir / AGGREGATE_META_FILENAME
        self.aggregate_dir.mkdir(exist_ok=True)
        with open(meta_path, "w", encoding="utf-8") as fh:
            json.dump({
                "last_built_at": agg["last_built_at"],
                "videos_at_build": video_ids,
            }, fh, indent=2)

    # ── Config helpers ───────────────────────────────────────────────────────

    def shared_config_path(self) -> Path:
        return self.config_dir / "pipeline_config.yaml"

    def video_override_path(self, vid_id: str) -> Optional[Path]:
        vid_dir = self.get_video_dir(vid_id)
        if vid_dir is None:
            return None
        p = vid_dir / "config_override.yaml"
        return p if p.exists() else None

    # ── Video selection resolution ───────────────────────────────────────────

    def resolve_selection(self, selection: str) -> List[dict]:
        """Resolve a --video selection string to a list of video entries.

        Formats:
        - ``all``               → all videos
        - ``vid01``             → single video
        - ``vid01,vid02``       → explicit list
        - ``cond=ctrl``         → filter by condition
        - ``rep=1``             → filter by replicate
        - ``cond=ctrl,rep=1``   → combined filter (AND)
        """
        all_videos = self.list_videos()
        if selection == "all":
            return all_videos

        # Parse filter expressions vs explicit IDs
        parts = [p.strip() for p in selection.split(",")]
        filters: Dict[str, str] = {}
        ids: List[str] = []
        for part in parts:
            if "=" in part:
                k, v = part.split("=", 1)
                filters[k.strip()] = v.strip()
            else:
                ids.append(part)

        if ids and not filters:
            # Explicit ID list
            result = [v for v in all_videos if v["id"] in ids]
            missing = set(ids) - {v["id"] for v in result}
            if missing:
                raise ExperimentError(
                    f"Video IDs not found: {', '.join(sorted(missing))}")
            return result

        if filters:
            result = []
            for v in all_videos:
                match = True
                if "cond" in filters and v["condition"] != filters["cond"]:
                    match = False
                if "rep" in filters and str(v["replicate"]) != filters["rep"]:
                    match = False
                if match:
                    result.append(v)
            return result

        raise ExperimentError(f"Cannot parse video selection: '{selection}'")

    # ── Internals ────────────────────────────────────────────────────────────

    def _next_vid_id(self) -> str:
        """Return next zero-padded video ID (vid01, vid02, ...)."""
        existing_ids = {v["id"] for v in self._data.get("videos", [])}
        # Also scan filesystem for any dirs we might have missed
        if self.videos_dir.exists():
            for d in self.videos_dir.iterdir():
                if d.is_dir() and d.name.startswith("vid"):
                    part = d.name.split("__")[0]
                    existing_ids.add(part)
        n = 1
        while True:
            vid_id = f"vid{n:02d}"
            if vid_id not in existing_ids:
                return vid_id
            n += 1

    def _save(self) -> None:
        """Write experiment.yaml with a file lock (lock file is separate)."""
        lock_path = self.yaml_path.with_suffix(".lock")
        try:
            import portalocker
            lock_path.parent.mkdir(parents=True, exist_ok=True)
            with portalocker.Lock(str(lock_path), timeout=10,
                                  flags=portalocker.LOCK_EX):
                self._write_yaml()
        except ImportError:
            logger.debug(
                "portalocker not installed; experiment.yaml write is not "
                "file-locked. Install portalocker for parallel-safe writes.")
            self._write_yaml()

    def _write_yaml(self) -> None:
        self.yaml_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.yaml_path, "w", encoding="utf-8") as fh:
            yaml.dump(
                self._data, fh,
                default_flow_style=False,
                sort_keys=False,
                allow_unicode=True,
            )

    def __repr__(self) -> str:
        n = len(self._data.get("videos", []))
        return f"<Experiment '{self.name}' videos={n} root={self.root}>"
