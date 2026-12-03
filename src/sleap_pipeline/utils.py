"""Shared utility functions: sorting, logging, directory setup, helpers."""

import json as _json
import logging
import re
import shutil
import subprocess
import warnings
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

try:
    import imageio_ffmpeg
    FFMPEG_EXE = imageio_ffmpeg.get_ffmpeg_exe()
except Exception:
    FFMPEG_EXE = "ffmpeg"


def natural_sort_key(s) -> list:
    """Sort key that handles embedded numbers naturally (e.g. 2 before 10)."""
    return [int(p) if p.isdigit() else p.lower()
            for p in re.split(r"(\d+)", str(s))]


def get_logger(name: str, log_file: Path, level=logging.INFO) -> logging.Logger:
    """Create a logger that writes to *log_file* (plain) and stderr (rich)."""
    logger = logging.getLogger(name)
    logger.setLevel(level)
    if not logger.handlers:
        # File handler — plain text, unchanged format
        file_fmt = logging.Formatter(
            "%(asctime)s | %(levelname)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S")
        fh = logging.FileHandler(log_file)
        fh.setFormatter(file_fmt)
        logger.addHandler(fh)

        # Console handler — rich styling
        from rich.logging import RichHandler
        from sleap_pipeline.terminal_ui import console
        rh = RichHandler(
            console=console, show_time=True, show_path=False,
            markup=False, rich_tracebacks=True, level=level)
        logger.addHandler(rh)
    return logger


def setup_worker_logging(pipeline_log_file: Path,
                         session_log_file: Optional[Path] = None) -> None:
    """Configure logging for a subprocess worker (dual file + stderr)."""
    fmt = "%(asctime)s | PID:%(process)d | %(levelname)s | %(message)s"
    root = logging.getLogger()
    for h in root.handlers[:]:
        root.removeHandler(h)
    root.setLevel(logging.INFO)
    formatter = logging.Formatter(fmt)
    for log_path in filter(None, [pipeline_log_file, session_log_file]):
        log_path.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(str(log_path))
        fh.setFormatter(formatter)
        root.addHandler(fh)
    sh = logging.StreamHandler()
    sh.setFormatter(formatter)
    root.addHandler(sh)


def make_output_dirs(base: Path) -> dict:
    """Create the standard output directory tree and return a name->Path mapping."""
    dirs = {
        "data": base / "data",
        "videos": base / "videos",
        "plots": base / "plots",
        "traj": base / "plots" / "trajectories",
        "heatmaps": base / "plots" / "heatmaps",
        "ethogram": base / "plots" / "ethogram",
        "velocity": base / "plots" / "velocity",
        "interanimal": base / "plots" / "interanimal",
        "cumulative": base / "plots" / "cumulative",
        "rolling": base / "plots" / "rolling",
        "custom": base / "plots" / "custom",
        "config": base / "config",
        "logs": base / "logs",
        "sleap_predictions": base / "sleap_predictions",
    }
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    return dirs


def node_idx(node_names: list, name: str, fallback: int = 0) -> int:
    """Return the index of *name* in *node_names*, or *fallback* if absent."""
    try:
        return node_names.index(name)
    except (ValueError, AttributeError):
        return fallback


def count_video_frames(path: Path) -> int:
    """Return the number of frames in a video file (0 on failure)."""
    cap = cv2.VideoCapture(str(path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return max(n, 0)


def pick_frame_rate(rates: dict, name: str = "") -> Optional[float]:
    """Choose between ffprobe's ``r_frame_rate`` and ``avg_frame_rate``.

    ``r_frame_rate`` is the nominal rate and normally right, but a stream-copy
    concat can leave a timebase artefact there: one merge of 20 fps chunks read
    r_frame_rate 59.94 while avg_frame_rate (frames over duration) read 19.97,
    which would have tripled every velocity. When the two differ by more than
    5 %, the average is used.
    """
    nominal, measured = rates.get("r_frame_rate"), rates.get("avg_frame_rate")
    if nominal and measured and abs(nominal - measured) > 0.05 * measured:
        logging.warning(f"FPS: r_frame_rate {nominal:.4f} disagrees with "
                        f"avg_frame_rate {measured:.4f}; using the average  [{name}]")
        return measured
    for key in ("r_frame_rate", "avg_frame_rate"):
        if rates.get(key):
            logging.debug(f"FPS (ffprobe {key}): {rates[key]:.4f}  [{name}]")
            return rates[key]
    return None


def probe_fps(video_path: Path, fallback: float = 30.0) -> float:
    """Return the true recorded FPS of *video_path*.

    Resolution order: ffprobe r_frame_rate → ffprobe avg_frame_rate →
    cv2.CAP_PROP_FPS → *fallback*.  The config fallback is used only when
    all detection methods fail.
    """
    ffprobe = shutil.which("ffprobe")
    if ffprobe:
        try:
            result = subprocess.run(
                [ffprobe, "-v", "error", "-select_streams", "v:0",
                 "-show_entries", "stream=r_frame_rate,avg_frame_rate",
                 "-print_format", "json", str(video_path)],
                capture_output=True, text=True, timeout=15)
            if result.returncode == 0:
                streams = _json.loads(result.stdout).get("streams", [{}])
                rates = {}
                for key in ("r_frame_rate", "avg_frame_rate"):
                    raw = (streams[0].get(key, "") if streams else "")
                    if "/" in raw:
                        num, den = raw.split("/")
                        if int(den) != 0:
                            fps = float(num) / float(den)
                            if 1.0 < fps < 1000.0:
                                rates[key] = fps
                fps = pick_frame_rate(rates, Path(video_path).name)
                if fps is not None:
                    return fps
        except Exception as exc:
            logging.debug(f"ffprobe failed ({exc}), falling back to cv2")
    try:
        cap = cv2.VideoCapture(str(video_path))
        fps = cap.get(cv2.CAP_PROP_FPS)
        cap.release()
        if fps and 1.0 < fps < 1000.0:
            logging.debug(f"FPS (cv2): {fps:.4f}  [{Path(video_path).name}]")
            return fps
    except Exception:
        pass
    logging.warning(
        f"Could not detect FPS from {Path(video_path).name} — using fallback {fallback}")
    return fallback


def extract_arena_frame(video_path: Path, frame_index: int,
                        transform) -> Optional[np.ndarray]:
    """Read a single frame from *video_path*, crop via *transform*, return RGB."""
    cap = cv2.VideoCapture(str(video_path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    ret, frame = cap.read()
    cap.release()
    if not ret:
        logging.warning(f"Could not read frame {frame_index} from {video_path}")
        return None
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return transform.crop_image(rgb)


def collect_ordered_files(root_dir: Path, suffix: str) -> List[Path]:
    """Collect files with *suffix* from numbered subdirectories, sorted naturally."""
    files: List[Path] = []
    subdirs = [p for p in root_dir.iterdir() if p.is_dir()]
    for sub in sorted(subdirs, key=lambda p: int(p.name) if p.name.isdigit() else 0):
        chunk_files = [
            f for f in sub.iterdir()
            if f.is_file() and f.name.endswith(suffix)
        ]
        chunk_files = sorted(chunk_files, key=lambda p: natural_sort_key(p.stem))
        files.extend(chunk_files)
    return files
