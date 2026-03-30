"""
sleap_pipeline_lib.py  — Part 1: config, style, coord transform, utilities,
                          ROI selector, video merger, chunk merger, stitcher,
                          interpolation.
"""
import sys, os, re, json, yaml, logging, traceback, subprocess, warnings, shutil
from pathlib import Path
from typing import Optional, List, Tuple, Dict, Any
from dataclasses import dataclass, field
from datetime import datetime
from collections import deque

import numpy as np
import pandas as pd
import cv2
import h5py
import sleap_io

try:
    import imageio_ffmpeg
    _FFMPEG_EXE = imageio_ffmpeg.get_ffmpeg_exe()
except Exception:
    _FFMPEG_EXE = "ffmpeg"

from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from scipy.interpolate import interp1d
from shapely.geometry import Point, Polygon
from shapely.prepared import prep

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize

try:
    import imageio
    _IMAGEIO_OK = True
except ImportError:
    _IMAGEIO_OK = False

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

# ── defaults ──────────────────────────────────────────────────────────────────
_DEFAULTS: dict = {
    "tracking": {"max_real_animals": 6, "node_head": "head",
                 "node_thorax": "thorax", "fps_fallback": 30.0},
    "chunk_matching": {"max_link_dist": 80.0},
    "stitching": {"max_stitch_gap": 150, "stitch_dist_thresh": 100.0,
                  "heading_weight": 50.0, "no_link_cost": 150.0},
    "interpolation": {"max_interp_frames": 15},
    "metrics": {"freeze_vel_thresh": 1.0, "heading_dist_thresh": 20.0,
                "orientation_angle": 45.0, "bin_size_min": 20,
                "interaction_vicinity_px": 50.0, "zone_boundary_width_px": 20.0,
                "accustomisation_sec": 0.0},
    "trajectory_similarity": {"downsample": 10, "sliding_window_min": 20,
                               "trail_spatial_kernel_px": 30.0,
                               "trail_min_overlap_frac": 0.3},
    "arena": {"no_crop": False, "padding_px": 100, "reference_frame_index": 0},
    "video_merge": {"keep_audio": False, "min_size_bytes": 1_000_000},
    "labelled_video": {"trail_length_frames": 60, "node_radius_px": 3,
                       "edge_width_px": 1, "node_alpha": 180,
                       "trail_alpha_max": 200, "trail_alpha_min": 10,
                       "output_codec": "mp4v", "arena_crop": True},
    "plot_style": {"dpi": 300, "fig_width": 10, "fig_height": 8,
                   "font_family": "sans-serif", "font_size_axis_label": 11,
                   "font_size_tick": 9, "font_size_legend": 8,
                   "line_width_track": 1.0, "line_width_zone": 1.5,
                   "line_width_object": 1.5, "track_alpha": 0.8,
                   "zone_line_alpha": 0.9, "object_line_alpha": 0.9,
                   "trajectory_cmap": "viridis", "heatmap_cmap": "hot",
                   "scatter_point_size": 1.0, "scatter_alpha": 0.03,
                   "background_frame_alpha": 0.5,
                   "gif_fps": 10, "gif_window_min": 5},
    "colours": {
        "tracks":  ["#e6194b","#3cb44b","#4363d8","#f58231","#911eb4",
                    "#42d4f4","#f032e6","#bfef45","#fabed4","#469990"],
        "zones":   ["#1f77b4","#ff7f0e","#2ca02c","#d62728","#9467bd",
                    "#8c564b","#e377c2","#7f7f7f","#bcbd22","#17becf"],
        "objects": ["#d62728","#9467bd","#8c564b","#e377c2","#17becf",
                    "#1f77b4","#ff7f0e","#2ca02c","#bcbd22","#7f7f7f"],
    },
    "output": {"video_extensions": ["mp4","avi","mov","mkv"]},
}

def _deep_merge(base: dict, override: dict) -> dict:
    result = base.copy()
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(result.get(k), dict):
            result[k] = _deep_merge(result[k], v)
        else:
            result[k] = v
    return result

def load_config(script_dir: Optional[Path] = None) -> dict:
    search = [d for d in [script_dir, Path.cwd(), Path(__file__).parent] if d]
    for d in search:
        c = (d if d.is_dir() else d.parent) / "post_sleap_config.yaml"
        if c.exists():
            with open(c) as fh:
                user = yaml.safe_load(fh) or {}
            logging.info(f"Config loaded from {c}")
            return _deep_merge(_DEFAULTS, user)
    logging.warning("post_sleap_config.yaml not found; using built-in defaults.")
    return _DEFAULTS.copy()

def archive_config(script_dir: Path, session_output_dir: Path) -> None:
    cfg_out = session_output_dir / "config"
    cfg_out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    dest  = cfg_out / f"post_sleap_config_{stamp}.yaml"
    for d in [script_dir, Path.cwd(), Path(__file__).parent]:
        src = (d if d.is_dir() else d.parent) / "post_sleap_config.yaml"
        if src.exists():
            shutil.copy2(src, dest)
            return
    with open(dest, "w") as fh:
        yaml.dump(_DEFAULTS, fh, default_flow_style=False)

# ── PlotStyle ─────────────────────────────────────────────────────────────────
@dataclass
class PlotStyle:
    dpi: int = 300
    fig_width: float = 10.0
    fig_height: float = 8.0
    font_family: str = "sans-serif"
    font_size_axis_label: int = 11
    font_size_tick: int = 9
    font_size_legend: int = 8
    line_width_track: float = 1.0
    line_width_zone: float = 1.5
    line_width_object: float = 1.5
    track_alpha: float = 0.8
    zone_line_alpha: float = 0.9
    object_line_alpha: float = 0.9
    trajectory_cmap: str = "viridis"
    heatmap_cmap: str = "hot"
    scatter_point_size: float = 1.0
    scatter_alpha: float = 0.03
    background_frame_alpha: float = 0.5
    gif_fps: int = 10
    gif_window_min: int = 5

    @classmethod
    def from_config(cls, cfg: dict) -> "PlotStyle":
        ps = cfg.get("plot_style", {})
        kwargs = {}
        for f in cls.__dataclass_fields__:
            if f in ps:
                kwargs[f] = ps[f]
        return cls(**kwargs)

    def apply(self) -> None:
        plt.rcParams.update({
            "font.family":       self.font_family,
            "axes.labelsize":    self.font_size_axis_label,
            "xtick.labelsize":   self.font_size_tick,
            "ytick.labelsize":   self.font_size_tick,
            "legend.fontsize":   self.font_size_legend,
            "figure.dpi":        self.dpi,
            "savefig.dpi":       self.dpi,
            "lines.linewidth":   self.line_width_track,
            "axes.spines.top":   False,
            "axes.spines.right": False,
        })

# ── CoordTransform ────────────────────────────────────────────────────────────
class CoordTransform:
    """
    Arena crop coordinate mapping.
    When no_crop=False:  x_disp = x_orig - crop_x0,  y_disp = y_orig - crop_y0.
    When no_crop=True:   identity — raw SLEAP pixel coordinates unchanged.
    CSVs and HDF5 always store ORIGINAL image coordinates.
    """
    def __init__(self, no_crop: bool, crop_x0: int=0, crop_y0: int=0,
                 crop_x1: Optional[int]=None, crop_y1: Optional[int]=None,
                 img_w: int=0, img_h: int=0) -> None:
        self.no_crop  = no_crop
        self.crop_x0  = crop_x0
        self.crop_y0  = crop_y0
        self.crop_x1  = crop_x1 if crop_x1 is not None else img_w
        self.crop_y1  = crop_y1 if crop_y1 is not None else img_h
        self.img_w    = img_w
        self.img_h    = img_h

    @property
    def display_width(self) -> int:
        # When no_crop, the display canvas is the full image width
        if self.no_crop:
            return self.img_w if self.img_w > 0 else self.crop_x1
        return self.crop_x1 - self.crop_x0

    @property
    def display_height(self) -> int:
        if self.no_crop:
            return self.img_h if self.img_h > 0 else self.crop_y1
        return self.crop_y1 - self.crop_y0

    def to_display(self, x: np.ndarray, y: np.ndarray
                   ) -> Tuple[np.ndarray, np.ndarray]:
        if self.no_crop:
            return x, y
        return x - self.crop_x0, y - self.crop_y0

    def crop_image(self, img: np.ndarray) -> np.ndarray:
        if self.no_crop:
            return img
        return img[self.crop_y0:self.crop_y1, self.crop_x0:self.crop_x1]

    @classmethod
    def from_zone_polygons(cls, zones: List[dict], padding: int,
                           img_w: int, img_h: int,
                           no_crop: bool) -> "CoordTransform":
        if no_crop or not zones:
            return cls(no_crop=True, img_w=img_w, img_h=img_h)
        all_pts = []
        for z in zones:
            c = np.array(z["coordinates"])[:, ::-1]   # (row,col)→(x,y)
            all_pts.append(c)
        pts = np.vstack(all_pts)
        x0 = max(0,     int(pts[:, 0].min()) - padding)
        y0 = max(0,     int(pts[:, 1].min()) - padding)
        x1 = min(img_w, int(pts[:, 0].max()) + padding)
        y1 = min(img_h, int(pts[:, 1].max()) + padding)
        return cls(no_crop=False,
                   crop_x0=x0, crop_y0=y0, crop_x1=x1, crop_y1=y1,
                   img_w=img_w, img_h=img_h)

# ── Utilities ─────────────────────────────────────────────────────────────────
def natural_sort_key(s) -> list:
    return [int(p) if p.isdigit() else p.lower()
            for p in re.split(r"(\d+)", str(s))]

def get_logger(name: str, log_file: Path, level=logging.INFO) -> logging.Logger:
    fmt    = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s",
                               datefmt="%Y-%m-%d %H:%M:%S")
    logger = logging.getLogger(name)
    logger.setLevel(level)
    if not logger.handlers:
        for h in [logging.FileHandler(log_file), logging.StreamHandler()]:
            h.setFormatter(fmt)
            logger.addHandler(h)
    return logger

def setup_worker_logging(pipeline_log_file: Path,
                         session_log_file: Optional[Path] = None) -> None:
    """
    Configure logging for a subprocess worker.

    Writes to two destinations:
      1. pipeline_log_file — the central .pipeline/sleap_analysis_logs/<id>.log
      2. session_log_file  — the session's own logs/<id>.log  (if provided)

    Both files are created so the user can find logs either from the central
    pipeline directory or from within the session folder itself.
    """
    fmt = "%(asctime)s | PID:%(process)d | %(levelname)s | %(message)s"

    # Force-reset the root logger so any inherited handlers from the parent
    # process are cleared before we attach our own.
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

    # Also mirror to stderr so progress is visible in the terminal
    sh = logging.StreamHandler()
    sh.setFormatter(formatter)
    root.addHandler(sh)

def make_output_dirs(base: Path) -> dict:
    dirs = {
        "data":        base / "data",
        "videos":      base / "videos",
        "plots":       base / "plots",
        "traj":        base / "plots" / "trajectories",
        "heatmaps":    base / "plots" / "heatmaps",
        "ethogram":    base / "plots" / "ethogram",
        "velocity":    base / "plots" / "velocity",
        "interanimal": base / "plots" / "interanimal",
        "config":      base / "config",
        "logs":        base / "logs",
    }
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    return dirs

def _node_idx(node_names: list, name: str, fallback: int=0) -> int:
    try:
        return node_names.index(name)
    except (ValueError, AttributeError):
        return fallback

# ── RoiSelector ───────────────────────────────────────────────────────────────
class RoiSelector:
    def __init__(self, vid_id: str, video_path: Path, output_dir: Path) -> None:
        self.vid_id      = vid_id
        self.video_path  = video_path
        self.output_dir  = output_dir
        self.config_path = output_dir / "analysis_config.json"

    def run(self) -> None:
        if self.config_path.exists():
            print(f"[{self.vid_id}] ROI config exists — skipping.")
            return
        import napari
        print(f"[{self.vid_id}] Opening Napari for ROI selection …")
        fps, frame = self._read_first_frame()
        viewer = napari.Viewer(title=f"Mark ROIs: {self.vid_id}")
        viewer.add_image(frame, name="video_frame")
        zones_layer   = viewer.add_shapes(name="Zones",   shape_type="polygon",
                                          edge_color="blue",  face_color=[0,0,1,0.1])
        objects_layer = viewer.add_shapes(name="Objects", shape_type="ellipse",
                                          edge_color="red",   face_color=[1,0,0,0.1])
        print(f"\n>>> ACTION REQUIRED: {self.vid_id} <<<")
        print("1. In 'Zones' layer, draw polygons for arena zones.")
        print("2. In 'Objects' layer, draw ellipses for objects.")
        print("3. Close Napari when done.\n")
        napari.run()
        self._save_config(zones_layer.data, objects_layer.data, fps)

    def _read_first_frame(self) -> Tuple[float, np.ndarray]:
        cap = cv2.VideoCapture(str(self.video_path))
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not fps or np.isnan(fps) or fps <= 0:
            fps = 30.0
        ret, frame = cap.read()
        cap.release()
        if not ret:
            raise RuntimeError(f"Could not read video: {self.video_path}")
        return fps, cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    def _save_config(self, zone_data, obj_data, fps) -> None:
        print(f"\n--- Naming ROIs for {self.vid_id} ---")
        zones = []
        for i, z in enumerate(zone_data):
            name = input(f"  Name for Zone {i+1}: ").strip()
            zones.append({"name": name, "coordinates": z.tolist()})
        objects = []
        for i, o in enumerate(obj_data):
            name = input(f"  Name for Object {i+1}: ").strip()
            objects.append({"name": name, "coordinates": o.tolist()})
        cfg = {"fps": fps, "zones": zones, "objects": objects}
        with open(self.config_path, "w") as fh:
            json.dump(cfg, fh, indent=4)
        print(f"Config saved → {self.config_path}\n")

# ── VideoMerger ───────────────────────────────────────────────────────────────
class VideoMerger:
    def __init__(self, output_dir: Path, source_slp_files: List[Path],
                 cfg: dict) -> None:
        self.output_dir       = output_dir
        self.source_slp_files = source_slp_files
        self.cfg              = cfg.get("video_merge", {})
        self.merged_path      = output_dir / "videos" / "merged_video.mp4"
        self.merged_path.parent.mkdir(parents=True, exist_ok=True)

    def merge(self) -> Path:
        min_sz = self.cfg.get("min_size_bytes", 1_000_000)
        if self.merged_path.exists() and self.merged_path.stat().st_size > min_sz:
            logging.info(f"Video merge: {self.merged_path.name} already exists — skipping.")
            return self.merged_path
        video_paths = self._resolve_video_paths()
        if not video_paths:
            raise RuntimeError("VideoMerger: could not resolve any source video paths.")
        logging.info(f"Video merge: concatenating {len(video_paths)} chunk(s)")
        concat_list = self.output_dir / "_ffmpeg_concat_list.txt"
        with open(concat_list, "w", encoding="utf-8") as fh:
            for vp in video_paths:
                fh.write(f"file '{vp.as_posix()}'\n")
        # Attempt 1: stream-copy
        ok = self._run_ffmpeg(concat_list, stream_copy=True)
        if ok and self._validate(video_paths):
            logging.info("Video merge complete (stream-copy).")
            return self.merged_path
        # Attempt 2: full re-encode
        logging.warning("Stream-copy failed validation — retrying with full re-encode.")
        if self.merged_path.exists():
            self.merged_path.unlink()
        ok = self._run_ffmpeg(concat_list, stream_copy=False)
        if ok and self._validate(video_paths):
            logging.info("Video merge complete (re-encode).")
            return self.merged_path
        raise RuntimeError(
            f"FFmpeg merge failed on both passes. "
            f"See {self.output_dir / '_ffmpeg_merge.log'}")

    def _run_ffmpeg(self, concat_list: Path, stream_copy: bool) -> bool:
        keep_audio = self.cfg.get("keep_audio", False)
        # Write FFmpeg log into the session's logs/ folder, not the root
        log_file   = self.output_dir / "logs" / "_ffmpeg_merge.log"
        log_file.parent.mkdir(parents=True, exist_ok=True)
        cmd = [_FFMPEG_EXE, "-f", "concat", "-safe", "0",
               "-i", str(concat_list)]
        cmd += ["-c:v", "copy"] if stream_copy else ["-c:v", "libx264", "-crf", "18", "-preset", "fast"]
        cmd += (["-c:a", "aac", "-b:a", "128k"] if keep_audio else ["-an"])
        cmd += ["-y", "-loglevel", "warning", str(self.merged_path)]
        logging.info(f"FFmpeg: {' '.join(cmd)}")
        with open(log_file, "w") as lf:
            result = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, text=True)
        return result.returncode == 0

    def _validate(self, source_paths: List[Path]) -> bool:
        out_f = _count_video_frames(self.merged_path)
        if out_f == 0:
            return False
        src_f = sum(_count_video_frames(p) for p in source_paths)
        ratio = out_f / max(src_f, 1)
        if ratio < 0.95:
            logging.warning(f"Validation: expected ~{src_f}, got {out_f} ({ratio:.1%})")
            return False
        logging.info(f"Validation OK: {out_f} frames (expected ~{src_f})")
        return True

    def _resolve_video_paths(self) -> List[Path]:
        paths = []
        for slp in self.source_slp_files:
            p = self._resolve_one(slp)
            if p: paths.append(p)
            else: logging.warning(f"VideoMerger: no video found for {slp.name}")
        return paths

    def _resolve_one(self, slp_file: Path) -> Optional[Path]:
        try:
            labels = sleap_io.load_slp(str(slp_file))
            if labels.videos:
                rec = Path(labels.videos[0].filename)
                if rec.exists():
                    return rec
                stem = rec.stem
                # The batch script mirrors the source tree under
                # <vid_folder>_sleap_analysed/.  The source videos live in the
                # sibling folder whose name is derived by stripping _sleap_analysed:
                #   *_sleap_analysed/13/53.predictions.slp
                #   → sibling source folder: main_dir/<vid_folder>/
                # We build search_roots from most-specific to widest so that the
                # first match is always the correct file.
                analysed_root = self.output_dir          # *_sleap_analysed/
                source_root   = analysed_root.parent / \
                    analysed_root.name.replace("_sleap_analysed", "")
                # Relative sub-folder of this slp within the analysed tree
                try:
                    rel_sub = slp_file.parent.relative_to(analysed_root)
                    source_subdir = source_root / rel_sub   # e.g. main/vid/13/
                except ValueError:
                    source_subdir = source_root

                search_roots = [
                    source_subdir,          # exact mirrored sub-folder
                    source_root,            # whole source vid_folder (rglob)
                    slp_file.parent,        # same folder as .slp (unlikely)
                    analysed_root,          # whole analysed folder (last resort)
                ]
                for ext in ("mp4", "avi", "mov", "mkv"):
                    for root in search_roots:
                        if not root.exists():
                            continue
                        cands = list(root.glob(f"{stem}.{ext}"))
                        if not cands:
                            cands = list(root.rglob(f"{stem}.{ext}"))
                        if cands:
                            logging.info(f"  Video resolved via fallback: {cands[0]}")
                            return cands[0]
        except Exception as e:
            logging.warning(f"Could not read video path from {slp_file.name}: {e}")
        return None

def _count_video_frames(path: Path) -> int:
    cap = cv2.VideoCapture(str(path))
    n   = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return max(n, 0)

# ── ChunkMerger ───────────────────────────────────────────────────────────────
class ChunkMerger:
    def __init__(self, output_dir: Path, cfg: dict,
                 node_names_hint=None) -> None:
        self.output_dir       = output_dir
        self.cfg              = cfg
        self._node_names_hint = node_names_hint
        self._max_animals     = cfg["tracking"]["max_real_animals"]
        self._max_link_dist   = cfg["chunk_matching"]["max_link_dist"]

    def merge(self) -> Tuple[np.ndarray, List[str], List[dict], List[Path]]:
        # rglob is correct here: the batch script mirrors the source video
        # subdirectory tree under _sleap_analysed/, so chunk files are at
        # e.g. <session>_sleap_analysed/13/53.predictions.slp — never at the root.
        #
        # We EXCLUDE root-level .predictions.slp files (parent == output_dir)
        # because our own merged_tracks.predictions.slp is written to the root
        # and must not be treated as a chunk on re-runs.
        slp_files = sorted(
            [f for f in self.output_dir.rglob("*.predictions.slp")
             if f.parent != self.output_dir],
            key=natural_sort_key,
        )
        if not slp_files:
            raise FileNotFoundError(
                f"No .predictions.slp files found anywhere under {self.output_dir}. "
                "Check that run_sleap_batch.py completed successfully for this session."
            )
        logging.info(f"Found {len(slp_files)} chunk file(s).")
        gmax, canonical, raw_chunks = self._pass1_scan(slp_files)
        if not raw_chunks:
            raise RuntimeError("No valid chunks could be loaded.")
        if not canonical:
            raise RuntimeError("Could not determine node names from any chunk.")
        merged_arrays, frame_map = self._pass2_merge(raw_chunks, canonical, gmax)
        full = np.concatenate(merged_arrays, axis=0)
        logging.info(f"Merged array shape: {full.shape}")
        return full, canonical, frame_map, slp_files

    def _pass1_scan(self, slp_files):
        gmax, all_nodes, raw_chunks = 0, [], []
        for fpath in slp_files:
            try:
                labels      = sleap_io.load_slp(str(fpath))
                raw         = labels.numpy()
                chunk_nodes = [n.name for n in labels.skeletons[0].nodes]
                n_skel      = len(chunk_nodes)
                if raw.ndim != 4: continue
                if raw.shape[2] != n_skel:
                    if raw.shape[1] == n_skel:
                        raw = np.moveaxis(raw, 1, 2)
                    else: continue
                if raw.shape[0] == 0 or raw.shape[1] == 0: continue
                gmax = max(gmax, raw.shape[1])
                for nd in chunk_nodes:
                    if nd not in all_nodes: all_nodes.append(nd)
                raw_chunks.append({
                    "data": raw, "nodes": chunk_nodes,
                    "video_path": str(labels.videos[0].filename)
                                  if labels.videos else str(fpath),
                    "file": fpath.name,
                })
            except Exception as e:
                logging.warning(f"Skipping {fpath.name}: {e}")
        gmax = max(gmax, self._max_animals)
        if self._node_names_hint:
            all_nodes = self._node_names_hint
        return gmax, all_nodes, raw_chunks

    def _pass2_merge(self, raw_chunks, canonical_nodes, gmax):
        n_nodes = len(canonical_nodes)
        merged_arrays, frame_map = [], []
        prev_data = None
        for chunk_idx, chunk_info in enumerate(raw_chunks):
            data  = chunk_info["data"]
            nodes = chunk_info["nodes"]
            F, T, N, D = data.shape
            # expand nodes
            aligned = np.full((F, T, n_nodes, D), np.nan, dtype=data.dtype)
            for li, nm in enumerate(nodes):
                if nm in canonical_nodes:
                    aligned[:, :, canonical_nodes.index(nm), :] = data[:, :, li, :]
            data = aligned
            # expand tracks
            if T < gmax:
                pad  = np.full((F, gmax-T, n_nodes, D), np.nan, dtype=data.dtype)
                data = np.concatenate([data, pad], axis=1)
            # harmonise IDs
            if prev_data is not None:
                window    = min(10, prev_data.shape[0], data.shape[0])
                # nanmedian fires a RuntimeWarning when an entire slice is NaN
                # (padding tracks).  This is expected and harmless — suppress it.
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    prev_med = np.nanmedian(prev_data[-window:], axis=0)
                    next_med = np.nanmedian(data[:window],       axis=0)
                mapping   = _harmonise_ids(prev_med, next_med,
                                           canonical_nodes, self._max_link_dist)
                reordered    = np.full_like(data, np.nan)
                claimed: set = set()
                for prev_id, curr_id in mapping.items():
                    reordered[:, prev_id] = data[:, curr_id]
                    claimed.add(prev_id)
                matched_curr = set(mapping.values())
                free_dest    = [s for s in range(gmax) if s not in claimed]
                fi           = 0
                for curr_id in range(gmax):
                    if curr_id not in matched_curr and fi < len(free_dest):
                        reordered[:, free_dest[fi]] = data[:, curr_id]
                        fi += 1
                data = reordered
            prev_data = data
            merged_arrays.append(data)
            for frame_idx in range(F):
                frame_map.append({"video_path": chunk_info["video_path"],
                                  "frame_idx": frame_idx, "chunk_idx": chunk_idx})
        return merged_arrays, frame_map

def _harmonise_ids(last_frame, first_frame, node_names, max_dist) -> dict:
    ti        = node_names.index("thorax") if "thorax" in node_names else 0
    prev_cent = last_frame[:, ti, :]
    curr_cent = first_frame[:, ti, :]
    pv        = ~np.isnan(prev_cent[:, 0])
    cv        = ~np.isnan(curr_cent[:, 0])
    vp, vc    = prev_cent[pv], curr_cent[cv]
    if len(vp) == 0 or len(vc) == 0: return {}
    dists          = cdist(vp, vc)
    row_ind, col_ind = linear_sum_assignment(dists)
    prev_ids       = np.where(pv)[0]
    curr_ids       = np.where(cv)[0]
    mapping: dict  = {}
    for r, c in zip(row_ind, col_ind):
        if dists[r, c] < max_dist:
            mapping[int(prev_ids[r])] = int(curr_ids[c])
    return mapping

# ── GlobalStitcher ────────────────────────────────────────────────────────────
class GlobalStitcher:
    def __init__(self, node_names: List[str], cfg: dict) -> None:
        self.node_names   = node_names
        self._max_animals = cfg["tracking"]["max_real_animals"]
        self._max_gap     = cfg["stitching"]["max_stitch_gap"]
        self._dist_thresh = cfg["stitching"]["stitch_dist_thresh"]
        self._head_weight = cfg["stitching"]["heading_weight"]
        self._no_link     = cfg["stitching"]["no_link_cost"]

    def stitch(self, tracks: np.ndarray) -> np.ndarray:
        F, T, N, D = tracks.shape
        fragments  = self._extract_fragments(tracks)
        n_frags    = len(fragments)
        if n_frags == 0:
            logging.warning("No valid fragments found.")
            return tracks[:, :self._max_animals]
        if not self._needs_stitching(fragments) and T <= self._max_animals:
            logging.info("No stitching needed.")
            return tracks
        logging.info(f"Global stitching: {n_frags} fragments → {self._max_animals} tracks")
        aug_cost, LARGE = self._build_cost_matrix(fragments)
        row_ind, col_ind = linear_sum_assignment(aug_cost)
        links: dict = {}
        for r, c in zip(row_ind, col_ind):
            if r < n_frags and c < n_frags and aug_cost[r, c] < LARGE / 2:
                links[r] = c
        logging.info(f"  {len(links)} linkable pairs found.")
        merged = self._follow_chains(fragments, links, tracks)
        merged.sort(key=lambda f: f["count"], reverse=True)
        top    = merged[:self._max_animals]
        final  = np.full((F, self._max_animals, N, D), np.nan, dtype=tracks.dtype)
        for new_id, frag in enumerate(top):
            final[:, new_id] = frag["data"]
        return final

    def _needs_stitching(self, fragments) -> bool:
        for fa in fragments:
            for fb in fragments:
                if fa is not fb and 0 < (fb["start"] - fa["end"]) <= self._max_gap:
                    return True
        return False

    def _extract_fragments(self, tracks):
        F, T, N, D = tracks.shape
        ti         = _node_idx(self.node_names, "thorax")
        fragments  = []
        window     = 5
        for i in range(T):
            any_valid = np.any(~np.isnan(tracks[:, i, :, 0]), axis=1)
            if not np.any(any_valid): continue
            valid_idx = np.where(any_valid)[0]
            sf, ef    = int(valid_idx[0]), int(valid_idx[-1])
            sr = np.arange(sf, min(sf + window, F))
            er = np.arange(max(ef - window + 1, 0), ef + 1)
            sp = np.nanmedian(tracks[sr, i, ti, :], axis=0)
            ep = np.nanmedian(tracks[er, i, ti, :], axis=0)
            fragments.append({
                "orig_id": i, "data": tracks[:, i].copy(),
                "mask": any_valid.copy(),
                "start": sf, "end": ef,
                "start_pos": sp, "end_pos": ep,
                "start_heading": self._mean_heading(tracks, i, sr),
                "end_heading":   self._mean_heading(tracks, i, er),
                "count": len(valid_idx),
            })
        return fragments

    def _build_cost_matrix(self, fragments):
        n     = len(fragments)
        LARGE = 1e9
        link  = np.full((n, n), LARGE)
        for i, fa in enumerate(fragments):
            for j, fb in enumerate(fragments):
                if i == j or fb["start"] <= fa["end"]: continue
                gap = fb["start"] - fa["end"]
                if gap > self._max_gap: continue
                ep, sp = fa["end_pos"], fb["start_pos"]
                if np.any(np.isnan(ep)) or np.any(np.isnan(sp)): continue
                dist = float(np.linalg.norm(ep - sp))
                if dist > self._dist_thresh: continue
                h1, h2 = fa["end_heading"], fb["start_heading"]
                if np.any(np.isnan(h1)) or np.any(np.isnan(h2)):
                    hp = 0.0
                else:
                    hp = (1.0 - float(np.dot(h1, h2))) / 2.0
                link[i, j] = dist + self._head_weight * hp
        death = np.full((n, n), LARGE); np.fill_diagonal(death, self._no_link)
        birth = np.full((n, n), LARGE); np.fill_diagonal(birth, self._no_link)
        br    = np.where(link < LARGE, 0.0, LARGE).T
        return np.block([[link, death], [birth, br]]), LARGE

    def _follow_chains(self, fragments, links, tracks):
        targets  = set(links.values())
        roots    = [i for i in range(len(fragments)) if i not in targets]
        merged   = []
        visited: set = set()
        for root in roots:
            chain, cur = [], root
            while cur is not None and cur not in visited:
                chain.append(cur); visited.add(cur); cur = links.get(cur)
            if not chain: continue
            base = {"orig_id": fragments[chain[0]]["orig_id"],
                    "data":    fragments[chain[0]]["data"].copy(),
                    "mask":    fragments[chain[0]]["mask"].copy()}
            for idx in chain[1:]:
                frag = fragments[idx]
                base["data"][frag["mask"]] = frag["data"][frag["mask"]]
                base["mask"] |= frag["mask"]
            base["count"] = int(np.sum(base["mask"]))
            merged.append(base)
        for i in range(len(fragments)):
            if i not in visited:
                frag = fragments[i].copy()
                frag["count"] = int(np.sum(frag.get("mask", np.zeros(1, bool))))
                merged.append(frag)
        return merged

    def _mean_heading(self, tracks, track_id, frame_indices):
        hi = _node_idx(self.node_names, "head")
        ti = _node_idx(self.node_names, "thorax")
        heads   = tracks[frame_indices, track_id, hi]
        thoraxs = tracks[frame_indices, track_id, ti]
        vecs    = heads - thoraxs
        mean_v  = np.nanmean(vecs, axis=0)
        if np.any(np.isnan(mean_v)): return np.array([np.nan, np.nan])
        norm = np.linalg.norm(mean_v)
        return mean_v / norm if norm > 0 else np.array([np.nan, np.nan])

# ── interpolation ─────────────────────────────────────────────────────────────
def interpolate_gaps(tracks: np.ndarray, max_frames: int) -> np.ndarray:
    clean = tracks.copy()
    nf, nt, nn, nd = clean.shape
    x_all = np.arange(nf)
    for t in range(nt):
        for n in range(nn):
            for d in range(nd):
                y    = clean[:, t, n, d]
                nans = np.isnan(y)
                if nans.all() or not nans.any(): continue
                vx, vy = x_all[~nans], y[~nans]
                if len(vx) < 2: continue
                fn     = interp1d(vx, vy, kind="linear",
                                  bounds_error=False, fill_value=np.nan)
                nan_idx = np.where(nans)[0]
                groups  = np.split(nan_idx,
                                   np.where(np.diff(nan_idx) != 1)[0] + 1)
                fill: List[int] = []
                for grp in groups:
                    if (len(grp) > 0 and len(grp) <= max_frames
                            and grp[0] > 0 and grp[-1] < nf - 1):
                        fill.extend(grp.tolist())
                if fill:
                    idx = np.array(fill)
                    clean[idx, t, n, d] = fn(idx)
    return clean

# ── Bout / transition helpers ─────────────────────────────────────────────────
def _bout_stats(arr: np.ndarray) -> dict:
    durations, in_bout, cur_len = [], False, 0
    for val in arr:
        if val:
            in_bout = True; cur_len += 1
        else:
            if in_bout: durations.append(cur_len)
            in_bout = False; cur_len = 0
    if in_bout: durations.append(cur_len)
    if not durations: return {"count": 0, "mean_dur": 0.0, "max_dur": 0.0}
    return {"count": len(durations),
            "mean_dur": float(np.mean(durations)),
            "max_dur":  float(np.max(durations))}

def _count_transitions(arr: np.ndarray) -> int:
    """Count False→True transitions (zone entries / bout starts) in a boolean array."""
    if len(arr) < 2:
        return 0   # a single element cannot be a transition
    return int(np.sum((arr[1:] == True) & (arr[:-1] == False)))

def _discrete_frechet(P: np.ndarray, Q: np.ndarray) -> float:
    n, m  = len(P), len(Q)
    dists = cdist(P, Q)
    ca    = np.full((n, m), np.inf)
    ca[0, 0] = dists[0, 0]
    for j in range(1, m): ca[0, j] = max(ca[0, j-1], dists[0, j])
    for i in range(1, n): ca[i, 0] = max(ca[i-1, 0], dists[i, 0])
    for i in range(1, n):
        for j in range(1, m):
            ca[i, j] = max(min(ca[i-1,j], ca[i-1,j-1], ca[i,j-1]), dists[i,j])
    return float(ca[-1, -1])

# ── MetricsCalculator ─────────────────────────────────────────────────────────
class MetricsCalculator:
    def __init__(self, analysis_config: dict, pipeline_cfg: dict,
                 node_names: List[str], transform: "CoordTransform") -> None:
        self.acfg       = analysis_config
        self.pcfg       = pipeline_cfg
        self.node_names = node_names
        self.transform  = transform
        self.fps        = float(analysis_config.get("fps", 30.0))
        self.mcfg       = pipeline_cfg.get("metrics", {})
        self._build_geometry()

    def _build_geometry(self) -> None:
        self.zones:               dict = {}
        self.objects:             dict = {}
        self.zone_boundary_polys: dict = {}
        bw = self.mcfg.get("zone_boundary_width_px", 20.0)
        for z in self.acfg.get("zones", []):
            c    = np.array(z["coordinates"])[:, ::-1]
            poly = Polygon(c)
            self.zones[z["name"]] = prep(poly)
            try:
                inner = poly.buffer(-bw)
                if not inner.is_empty:
                    self.zone_boundary_polys[z["name"]] = prep(poly.difference(inner))
            except Exception:
                pass
        for o in self.acfg.get("objects", []):
            c    = np.array(o["coordinates"])[:, ::-1]
            poly = Polygon(c)
            self.objects[o["name"]] = {
                "poly": poly, "prep": prep(poly),
                "centroid": np.array(poly.centroid.coords[0]),
            }

    def compute(self, tracks: np.ndarray):
        # Determine the accustomisation cutoff frame.  All metrics are computed
        # only for frames >= accustomisation_frames.  The HDF5 / SLP always
        # contains the full recording.
        accu_sec    = float(self.mcfg.get("accustomisation_sec", 0.0))
        accu_frames = int(round(accu_sec * self.fps))
        n_frames    = tracks.shape[0]

        if accu_frames > 0:
            logging.info(
                f"Accustomisation period: {accu_sec}s = {accu_frames} frames "
                f"({accu_frames / self.fps:.1f}s) excluded from metrics."
            )

        # Trim the tracks array for metric calculation only
        tracks_trim = tracks[accu_frames:] if accu_frames < n_frames else tracks

        # Record starting zone for each track at the first detected frame
        # at or after the accustomisation cutoff
        starting_zones = self._starting_zones(tracks, accu_frames)

        perframe    = self._perframe(tracks_trim, frame_offset=accu_frames)
        interanimal = self._interanimal(tracks_trim, perframe)
        rolling     = self._rolling(perframe)
        cumulative  = self._cumulative(perframe)
        summary     = self._summary(perframe, cumulative, interanimal, starting_zones)
        zone_trans  = self._zone_transitions(perframe)
        return perframe, rolling, cumulative, summary, interanimal, zone_trans

    def _starting_zones(self, tracks: np.ndarray, accu_frames: int) -> dict:
        """
        For each track, find the zone it occupies at the first detected frame
        at or after accu_frames.  Returns {track_id: zone_name}.
        """
        ti     = _node_idx(self.node_names, "thorax", 1)
        result = {}
        n_frames, n_tracks, _, _ = tracks.shape
        for t in range(n_tracks):
            zone = "None"
            for f in range(accu_frames, n_frames):
                th = tracks[f, t, ti]
                if np.isnan(th).any():
                    continue
                pt = Point(float(th[0]), float(th[1]))
                for zname, zpoly in self.zones.items():
                    if zpoly.contains(pt):
                        zone = zname
                        break
                break   # only need the first detected frame
            result[t] = zone
        return result

    def _perframe(self, tracks: np.ndarray, frame_offset: int = 0) -> pd.DataFrame:
        """
        Compute per-frame metrics.

        frame_offset: the frame number in the original recording that corresponds
        to index 0 of the tracks array passed in.  Used so that 'frame' values in
        the output CSV are always absolute (matching HDF5 and .slp indices) even
        when an accustomisation period has been trimmed from the start.
        """
        hi  = _node_idx(self.node_names, "head",   0)
        ti  = _node_idx(self.node_names, "thorax", 1)
        ori = self.mcfg.get("orientation_angle", 45.0)
        hdt = self.mcfg.get("heading_dist_thresh", 20.0)
        fvt = self.mcfg.get("freeze_vel_thresh", 1.0)
        vic = self.mcfg.get("interaction_vicinity_px", 50.0)
        n_frames, n_tracks, _, _ = tracks.shape
        records = []
        for f in range(n_frames):
            abs_f = f + frame_offset          # absolute frame index
            t_sec = abs_f / self.fps
            for t in range(n_tracks):
                th = tracks[f, t, ti]
                hd = tracks[f, t, hi]
                if np.isnan(th).any(): continue
                # velocity — NaN when previous frame unavailable (track just appeared)
                # so the first detection of each track is not falsely marked as frozen
                vel = np.nan
                if f > 0:
                    prev = tracks[f-1, t, ti]
                    if not np.isnan(prev).any():
                        vel = float(np.linalg.norm(th - prev)) * self.fps
                # angular velocity
                ang_vel = 0.0
                if f > 1:
                    p2 = tracks[f-2, t, ti]; p1 = tracks[f-1, t, ti]
                    if not (np.isnan(p2).any() or np.isnan(p1).any()):
                        v1 = p1-p2; v2 = th-p1
                        n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
                        if n1 > 0 and n2 > 0:
                            cos_a   = np.clip(np.dot(v1,v2)/(n1*n2), -1, 1)
                            ang_vel = float(np.degrees(np.arccos(cos_a))) * self.fps
                # zone
                pt   = Point(float(th[0]), float(th[1]))
                zone = "None"
                for zname, zpoly in self.zones.items():
                    if zpoly.contains(pt): zone = zname; break
                # boundary (thigmotaxis)
                in_boundary = {}
                for zname, bpoly in self.zone_boundary_polys.items():
                    in_boundary[f"in_boundary_{zname}"] = bpoly.contains(pt)
                row = {
                    "frame": abs_f, "time_sec": t_sec, "track_id": t,
                    "x_px": float(th[0]), "y_px": float(th[1]),
                    "velocity_px_s": vel,
                    # freezing is False when vel is NaN (first appearance / gap boundary)
                    "freezing": (not np.isnan(vel)) and (vel < fvt),
                    "angular_vel_deg_s": ang_vel,
                    "zone": zone,
                    **in_boundary,
                }
                # objects
                vec_body  = hd - th
                norm_body = float(np.linalg.norm(vec_body))
                for oname, obj in self.objects.items():
                    dist   = float(obj["poly"].distance(pt))
                    inside = obj["prep"].contains(pt)
                    in_vic = (not inside) and (dist <= vic)
                    facing = False
                    if norm_body > 0 and not np.isnan(hd).any() and dist >= hdt:
                        vo = obj["centroid"] - th
                        no = float(np.linalg.norm(vo))
                        if no > 0:
                            cos_a  = float(np.dot(vec_body, vo) / (norm_body * no))
                            angle  = np.degrees(np.arccos(np.clip(cos_a, -1, 1)))
                            facing = angle <= (ori / 2.0)
                    row[f"dist_{oname}_px"]    = dist
                    row[f"inside_{oname}"]     = inside
                    row[f"in_vicinity_{oname}"]= in_vic
                    row[f"facing_{oname}"]     = facing
                    row[f"interacting_{oname}"]= inside or (in_vic and facing)
                records.append(row)
        return pd.DataFrame(records)

    def _interanimal(self, tracks: np.ndarray, perframe: pd.DataFrame) -> pd.DataFrame:
        ti       = _node_idx(self.node_names, "thorax", 1)
        ds       = self.pcfg["trajectory_similarity"]["downsample"]
        win_m    = self.pcfg["trajectory_similarity"]["sliding_window_min"]
        kern     = self.pcfg["trajectory_similarity"]["trail_spatial_kernel_px"]
        min_ov   = self.pcfg["trajectory_similarity"]["trail_min_overlap_frac"]
        win_f    = int(win_m * 60 * self.fps)
        step_f   = max(1, win_f // 10)
        n_frames, n_tracks, _, _ = tracks.shape
        records  = []
        for f in range(n_frames):
            t_sec = f / self.fps
            positions = {}
            for t in range(n_tracks):
                pos = tracks[f, t, ti]
                if not np.isnan(pos).any(): positions[t] = pos
            if len(positions) < 2: continue
            track_ids = sorted(positions.keys())
            all_dists = []
            pairs_this_frame = []
            for i_idx, a in enumerate(track_ids):
                for b in track_ids[i_idx+1:]:
                    dist = float(np.linalg.norm(positions[a] - positions[b]))
                    all_dists.append(dist)
                    pairs_this_frame.append({"frame": f, "time_sec": t_sec,
                                             "track_a": a, "track_b": b,
                                             "distance_px": dist})
            gm = float(np.mean(all_dists))
            gn = float(np.min(all_dists))
            for r in pairs_this_frame:
                r["group_mean_dist"] = gm
                r["group_min_dist"]  = gn
            records.extend(pairs_this_frame)
        df = pd.DataFrame(records)
        if df.empty: return df

        # ── Sliding-window trail similarity ───────────────────────────────────
        # Clamp win_f to the actual session length so short recordings still
        # get at least one similarity computation.
        win_f_clamped = min(win_f, n_frames)
        step_f_clamped = max(1, win_f_clamped // 10)
        all_pairs = df[["track_a","track_b"]].drop_duplicates().values.tolist()
        sim_records = []
        for a, b in all_pairs:
            # Start from win_f_clamped so every window has full data
            for f_end in range(win_f_clamped, n_frames + step_f_clamped, step_f_clamped):
                f_end = min(f_end, n_frames)
                f_start = max(0, f_end - win_f_clamped)
                pa = tracks[f_start:f_end:ds, int(a), ti, :]
                pb = tracks[f_start:f_end:ds, int(b), ti, :]
                va = ~np.isnan(pa[:, 0]); vb = ~np.isnan(pb[:, 0])
                pav, pbv = pa[va], pb[vb]
                if len(pav) < 5 or len(pbv) < 5: continue
                ov_ba = float(np.mean(cdist(pbv, pav).min(axis=1) <= kern))
                ov_ab = float(np.mean(cdist(pav, pbv).min(axis=1) <= kern))
                sim_records.append({"_merge_f": f_end, "track_a": a, "track_b": b,
                                     "trail_overlap_ab": ov_ab,
                                     "trail_overlap_ba": ov_ba,
                                     "is_following": (ov_ba >= min_ov) or (ov_ab >= min_ov)})
                if f_end >= n_frames:
                    break   # avoid overshooting

        if sim_records:
            sim_df = pd.DataFrame(sim_records)
            df["_merge_f"] = df["frame"]
            df = pd.merge_asof(df.sort_values("_merge_f"),
                               sim_df.sort_values("_merge_f"),
                               on="_merge_f", by=["track_a","track_b"],
                               direction="nearest",
                               suffixes=("","_sim")).drop(columns=["_merge_f"])
        else:
            # Ensure columns exist even when no windows were computable
            df["trail_overlap_ab"] = np.nan
            df["trail_overlap_ba"] = np.nan
            df["is_following"]     = False
        # global Fréchet
        df["global_frechet"] = np.nan
        for a, b in all_pairs:
            pa = tracks[::ds, int(a), ti, :]; pb = tracks[::ds, int(b), ti, :]
            va = ~np.isnan(pa[:,0]); vb = ~np.isnan(pb[:,0])
            pav, pbv = pa[va], pb[vb]
            if len(pav) > 5 and len(pbv) > 5:
                fret = _discrete_frechet(pav, pbv)
                mask = (df["track_a"]==a)&(df["track_b"]==b)
                df.loc[mask, "global_frechet"] = fret
        return df

    def _rolling(self, df: pd.DataFrame) -> pd.DataFrame:
        if df.empty: return pd.DataFrame()
        win_f   = int(self.mcfg.get("bin_size_min", 20) * 60 * self.fps)
        results = []
        for t in df["track_id"].unique():
            sub = df[df["track_id"]==t].sort_values("frame").copy()
            sub["prev_zone"] = sub["zone"].shift(1)
            sub["entry"]     = (sub["zone"] != sub["prev_zone"]) & (sub["zone"] != "None")
            agg = {"frame": sub["frame"], "time_sec": sub["time_sec"], "track_id": t,
                   "avg_vel":      sub["velocity_px_s"].rolling(win_f, min_periods=1).mean(),
                   "avg_freeze":   sub["freezing"].rolling(win_f, min_periods=1).mean(),
                   "avg_ang_vel":  sub["angular_vel_deg_s"].rolling(win_f, min_periods=1).mean(),
                   "zone_entries": sub["entry"].rolling(win_f, min_periods=1).sum()}
            for col in sub.columns:
                if any(col.startswith(p) for p in [
                    "dist_","facing_","interacting_","inside_","in_vicinity_","in_boundary_"]):
                    agg[col] = sub[col].rolling(win_f, min_periods=1).mean()
            for zname in self.zones:
                in_z = (sub["zone"]==zname).astype(float)
                agg[f"time_in_{zname}_s"] = in_z.rolling(win_f, min_periods=1).sum() / self.fps
            results.append(pd.DataFrame(agg))
        return pd.concat(results, ignore_index=True)

    def _cumulative(self, df: pd.DataFrame) -> pd.DataFrame:
        if df.empty: return pd.DataFrame()
        results = []
        for t in df["track_id"].unique():
            sub = df[df["track_id"]==t].sort_values("frame").copy()
            c   = {"frame": sub["frame"], "time_sec": sub["time_sec"], "track_id": t,
                   "cum_distance_px":   (sub["velocity_px_s"] / self.fps).cumsum(),
                   "cum_freeze_time_s": (sub["freezing"].astype(float) / self.fps).cumsum()}
            for zname in self.zones:
                c[f"cum_time_{zname}_s"] = ((sub["zone"]==zname).astype(float)/self.fps).cumsum()
            for oname in self.objects:
                icol = f"interacting_{oname}"
                if icol in sub.columns:
                    c[f"cum_interaction_{oname}_s"] = (sub[icol].astype(float)/self.fps).cumsum()
            results.append(pd.DataFrame(c))
        return pd.concat(results, ignore_index=True)

    def _summary(self, df, cum_df, ia_df, starting_zones: dict = None) -> pd.DataFrame:
        if df.empty: return pd.DataFrame()
        rows = []
        for t in df["track_id"].unique():
            sub = df[df["track_id"]==t].sort_values("frame")
            cum = cum_df[cum_df["track_id"]==t].sort_values("frame")
            row = {"track_id": t}
            # Starting zone: where was this animal when metrics recording began
            if starting_zones:
                row["starting_zone"] = starting_zones.get(t, "None")
            row["total_distance_px"]     = float(cum["cum_distance_px"].iloc[-1]) if len(cum) else np.nan
            row["total_freeze_time_s"]   = float(cum["cum_freeze_time_s"].iloc[-1]) if len(cum) else np.nan
            row["total_frames_detected"] = len(sub)
            row["session_duration_s"]    = float(sub["time_sec"].max()-sub["time_sec"].min()) if len(sub)>1 else np.nan
            fb = _bout_stats(sub["freezing"].values)
            row["freeze_bout_count"]       = fb["count"]
            row["freeze_mean_duration_s"]  = fb["mean_dur"] / self.fps
            row["freeze_max_duration_s"]   = fb["max_dur"]  / self.fps
            for zname in self.zones:
                in_z = sub["zone"]==zname
                row[f"time_{zname}_s"]     = float(in_z.sum()) / self.fps
                row[f"time_{zname}_frac"]  = float(in_z.sum()) / max(len(sub),1)
                row[f"entries_{zname}"]    = int(_count_transitions(in_z.values))
                fe = sub.loc[in_z, "time_sec"]
                row[f"latency_{zname}_s"]  = float(fe.iloc[0]) if len(fe) else np.nan
                bcol = f"in_boundary_{zname}"
                if bcol in sub.columns:
                    row[f"boundary_time_{zname}_s"] = float(sub[bcol].sum()) / self.fps
            for oname in self.objects:
                icol = f"interacting_{oname}"
                if icol in sub.columns:
                    ib = _bout_stats(sub[icol].values)
                    row[f"interaction_time_{oname}_s"]     = float(sub[icol].sum()) / self.fps
                    row[f"interaction_bouts_{oname}"]      = ib["count"]
                    row[f"interaction_mean_dur_{oname}_s"] = ib["mean_dur"] / self.fps
            if not ia_df.empty and "global_frechet" in ia_df.columns:
                for a, b in ia_df[["track_a","track_b"]].drop_duplicates().values:
                    if a==t or b==t:
                        other = b if a==t else a
                        val   = ia_df.loc[(ia_df["track_a"]==a)&(ia_df["track_b"]==b),
                                          "global_frechet"].dropna()
                        if len(val): row[f"frechet_to_track{other}"] = float(val.iloc[0])
            rows.append(row)
        return pd.DataFrame(rows)

    def _zone_transitions(self, df: pd.DataFrame) -> pd.DataFrame:
        if df.empty: return pd.DataFrame(columns=["track_id","from_zone","to_zone","count"])
        rows = []
        for t in df["track_id"].unique():
            sub   = df[df["track_id"]==t].sort_values("frame")
            zones = sub["zone"].values
            for i in range(1, len(zones)):
                if zones[i]!=zones[i-1] and zones[i]!="None" and zones[i-1]!="None":
                    rows.append({"track_id":t,"from_zone":zones[i-1],"to_zone":zones[i]})
        if not rows: return pd.DataFrame(columns=["track_id","from_zone","to_zone","count"])
        return (pd.DataFrame(rows).groupby(["track_id","from_zone","to_zone"])
                .size().reset_index(name="count"))

# ── Arena frame extractor ─────────────────────────────────────────────────────
def extract_arena_frame(video_path: Path, frame_index: int,
                        transform: "CoordTransform") -> Optional[np.ndarray]:
    cap = cv2.VideoCapture(str(video_path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    ret, frame = cap.read()
    cap.release()
    if not ret:
        logging.warning(f"Could not read frame {frame_index} from {video_path}")
        return None
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return transform.crop_image(rgb)

# ── Zone / object outline helpers ─────────────────────────────────────────────
def draw_zone_outlines(ax, zones, cfg, transform, style, legend_handles=None):
    zone_colours = cfg.get("colours", {}).get("zones", [])
    for i, z in enumerate(zones):
        colour = zone_colours[i % len(zone_colours)] if zone_colours else f"C{i}"
        c      = np.array(z["coordinates"])[:, ::-1]
        xd, yd = transform.to_display(c[:, 0], c[:, 1])
        xs     = np.append(xd, xd[0])
        ys     = np.append(yd, yd[0])
        ax.plot(xs, ys, color=colour, lw=style.line_width_zone,
                alpha=style.zone_line_alpha, zorder=3)
        if legend_handles is not None:
            legend_handles.append(
                mpatches.Patch(color=colour, label=z["name"],
                               fill=False, linewidth=style.line_width_zone))

def draw_object_outlines(ax, objects, cfg, transform, style, legend_handles=None):
    obj_colours = cfg.get("colours", {}).get("objects", [])
    for i, o in enumerate(objects):
        colour = obj_colours[i % len(obj_colours)] if obj_colours else f"C{i+5}"
        c      = np.array(o["coordinates"])[:, ::-1]
        xd, yd = transform.to_display(c[:, 0], c[:, 1])
        xs     = np.append(xd, xd[0])
        ys     = np.append(yd, yd[0])
        ax.plot(xs, ys, color=colour, lw=style.line_width_object,
                alpha=style.object_line_alpha, linestyle="--", zorder=3)
        if legend_handles is not None:
            legend_handles.append(
                mpatches.Patch(color=colour, label=o["name"],
                               fill=False, linewidth=style.line_width_object,
                               linestyle="--"))

# ── PlotGenerator ─────────────────────────────────────────────────────────────
class PlotGenerator:
    def __init__(self, dirs, analysis_cfg, pipeline_cfg, node_names,
                 fps, transform, arena_frame, suffix="") -> None:
        self.dirs        = dirs
        self.acfg        = analysis_cfg
        self.pcfg        = pipeline_cfg
        self.node_names  = node_names
        self.fps         = fps
        self.transform   = transform
        self.arena_frame = arena_frame
        self.suffix      = suffix
        self.style       = PlotStyle.from_config(pipeline_cfg)
        self.style.apply()
        self.zones       = analysis_cfg.get("zones", [])
        self.objects     = analysis_cfg.get("objects", [])
        self.track_cols  = pipeline_cfg.get("colours", {}).get("tracks", [])
        self._ti         = _node_idx(node_names, "thorax", 0)

    def _tc(self, t): return self.track_cols[t % len(self.track_cols)] if self.track_cols else f"C{t}"

    def _xy(self, tracks, t):
        x, y = tracks[:, t, self._ti, 0], tracks[:, t, self._ti, 1]
        return self.transform.to_display(x, y)

    def _save(self, fig, sub_dir, name):
        out = self.dirs[sub_dir] / (name + self.suffix + ".png")
        fig.savefig(out, dpi=self.style.dpi, bbox_inches="tight", facecolor="white")
        plt.close(fig)

    def _add_bg(self, ax):
        if self.arena_frame is None: return
        h, w = self.arena_frame.shape[:2]
        ax.imshow(self.arena_frame, extent=[0, w, h, 0],
                  aspect="auto", alpha=self.style.background_frame_alpha, zorder=0)

    def _setup_std(self, ax, with_bg=False):
        w, h = self.transform.display_width, self.transform.display_height
        ax.set_xlim(0, w); ax.set_ylim(h, 0)
        ox = self.transform.crop_x0; oy = self.transform.crop_y0
        ax.set_xlabel(f"x (px, crop origin x={ox})")
        ax.set_ylabel(f"y (px, crop origin y={oy})")
        if with_bg: self._add_bg(ax)

    def _annot(self, ax, handles=None):
        draw_zone_outlines(ax, self.zones, self.pcfg, self.transform, self.style, handles)
        draw_object_outlines(ax, self.objects, self.pcfg, self.transform, self.style, handles)

    def _fig(self):
        return plt.subplots(figsize=(self.style.fig_width, self.style.fig_height))

    def _leg(self, ax, handles):
        if handles: ax.legend(handles=handles, fontsize=self.style.font_size_legend, loc="upper right")

    # 1. Individual trajectories
    def _trajectory_plots(self, tracks):
        for t in range(tracks.shape[1]):
            col   = self._tc(t)
            xd,yd = self._xy(tracks, t)
            mask  = ~np.isnan(xd)&~np.isnan(yd)
            for (with_bg, std, nm) in [
                (False,False,f"track{t}_traj_autozoom"),
                (True, False,f"track{t}_traj_autozoom_bg"),
                (False,True, f"track{t}_traj_std"),
                (True, True, f"track{t}_traj_std_bg"),
            ]:
                fig,ax = self._fig(); hs=[]
                if std: self._setup_std(ax, with_bg=with_bg)
                else:
                    ax.set_xlabel("x (px)"); ax.set_ylabel("y (px)")
                    if with_bg: self._add_bg(ax)
                self._annot(ax, hs)
                if mask.sum()>1:
                    ax.plot(xd[mask],yd[mask],color=col,
                            alpha=self.style.track_alpha,lw=self.style.line_width_track)
                self._leg(ax,hs); self._save(fig,"traj",nm)

    # 2. Time-gradient trajectories
    def _gradient_trajectory_plots(self, tracks):
        import copy
        cmap = plt.get_cmap(self.style.trajectory_cmap)
        for t in range(tracks.shape[1]):
            xd,yd = self._xy(tracks, t)
            mask  = ~np.isnan(xd)&~np.isnan(yd)
            if mask.sum()<2: continue
            xv,yv = xd[mask],yd[mask]
            pts   = np.column_stack([xv,yv]).reshape(-1,1,2)
            segs  = np.concatenate([pts[:-1],pts[1:]],axis=1)
            lc    = LineCollection(segs,cmap=cmap,norm=Normalize(0,1),
                                   linewidth=self.style.line_width_track,
                                   alpha=self.style.track_alpha)
            lc.set_array(np.linspace(0,1,len(xv)-1))
            for (std, nm) in [(False,f"track{t}_traj_gradient_autozoom"),
                               (True, f"track{t}_traj_gradient_std")]:
                fig,ax = self._fig(); hs=[]
                if std: self._setup_std(ax)
                else:   ax.set_xlabel("x (px)"); ax.set_ylabel("y (px)")
                self._annot(ax, hs)
                ax.add_collection(copy.copy(lc))
                cb = fig.colorbar(lc, ax=ax, fraction=0.03, pad=0.04)
                cb.set_label("Time"); cb.set_ticks([0,.5,1]); cb.set_ticklabels(["start","mid","end"])
                if not std and mask.sum()>0:
                    m=50; ax.set_xlim(np.nanmin(xd)-m,np.nanmax(xd)+m); ax.set_ylim(np.nanmax(yd)+m,np.nanmin(yd)-m)
                self._leg(ax,hs); self._save(fig,"traj",nm)

    # 3. All-tracks overlay
    def _overlay_plots(self, tracks):
        for (with_bg, nm) in [(False,"overlay_std"),(True,"overlay_std_bg")]:
            fig,ax = self._fig(); hs=[]
            self._setup_std(ax, with_bg=with_bg); self._annot(ax,hs)
            for t in range(tracks.shape[1]):
                xd,yd = self._xy(tracks,t); mask=~np.isnan(xd)&~np.isnan(yd)
                if mask.sum()>1:
                    l,=ax.plot(xd[mask],yd[mask],color=self._tc(t),
                               alpha=self.style.track_alpha,lw=self.style.line_width_track,
                               label=f"Track {t}")
                    hs.append(l)
            self._leg(ax,hs); self._save(fig,"traj",nm)

    # 4. Gradient overlay
    def _gradient_overlay(self, tracks):
        import copy
        cmap = plt.get_cmap(self.style.trajectory_cmap)
        fig,ax = self._fig(); hs=[]; self._setup_std(ax); self._annot(ax,hs)
        for t in range(tracks.shape[1]):
            xd,yd = self._xy(tracks,t); mask=~np.isnan(xd)&~np.isnan(yd)
            if mask.sum()<2: continue
            xv,yv = xd[mask],yd[mask]
            pts   = np.column_stack([xv,yv]).reshape(-1,1,2)
            segs  = np.concatenate([pts[:-1],pts[1:]],axis=1)
            lc    = LineCollection(segs,cmap=cmap,norm=Normalize(0,1),
                                   linewidth=self.style.line_width_track,
                                   alpha=self.style.track_alpha)
            lc.set_array(np.linspace(0,1,len(xv)-1))
            ax.add_collection(copy.copy(lc))
        sm = plt.cm.ScalarMappable(cmap=cmap,norm=Normalize(0,1)); sm.set_array([])
        cb = fig.colorbar(sm,ax=ax,fraction=0.03,pad=0.04)
        cb.set_label("Time"); cb.set_ticks([0,.5,1]); cb.set_ticklabels(["start","mid","end"])
        self._leg(ax,hs); self._save(fig,"traj","overlay_gradient_std")

    # 5. Dwell heatmaps
    def _heatmap_plots(self, tracks):
        w, h    = self.transform.display_width, self.transform.display_height
        bin_sz  = 10
        fps     = self.fps

        def _plot(positions, nm):
            valid = positions[~np.isnan(positions[:, 0])]
            if len(valid) < 10:
                return
            bins_x = max(1, w // bin_sz)
            bins_y = max(1, h // bin_sz)
            hm, _, _ = np.histogram2d(
                valid[:, 0], valid[:, 1],
                bins=[bins_x, bins_y],
                range=[[0, w], [0, h]],
            )
            # Convert counts (frames) to minutes
            hm_min = hm / (fps * 60.0)

            # Clip colormap to 95th percentile so dense areas don't crush detail
            vmax = np.percentile(hm_min[hm_min > 0], 95) if (hm_min > 0).any() else 1.0
            vmax = max(vmax, 1e-6)

            fig, ax = self._fig()
            ax.set_facecolor("white")
            # "YlOrRd": white (0) → yellow → orange → red (max). Clear white background.
            im = ax.imshow(
                hm_min.T, origin="upper",
                cmap="YlOrRd",
                vmin=0, vmax=vmax,
                extent=[0, w, h, 0], aspect="equal",
            )
            fig.colorbar(im, ax=ax, fraction=0.03, pad=0.04,
                         label="Time spent (min)")
            self._annot(ax)
            self._setup_std(ax)
            self._save(fig, "heatmaps", nm)

        for t in range(tracks.shape[1]):
            xd, yd = self._xy(tracks, t)
            _plot(np.column_stack([xd, yd]), f"track{t}_heatmap")

        all_pos = []
        for t in range(tracks.shape[1]):
            xd, yd = self._xy(tracks, t)
            all_pos.append(np.column_stack([xd, yd]))
        _plot(np.vstack(all_pos), "all_heatmap")

    # 6. Temporal scatter
    def _temporal_scatter(self, tracks):
        cmap = plt.get_cmap(self.style.trajectory_cmap)
        nf   = tracks.shape[0]
        def _plot(pt_arr, nm):
            valid = pt_arr[~np.isnan(pt_arr[:,0])]
            if len(valid)<10: return
            fig,ax = self._fig(); ax.set_facecolor("white")
            ax.scatter(valid[:,0],valid[:,1],c=cmap(valid[:,2]),
                       s=self.style.scatter_point_size,alpha=self.style.scatter_alpha,
                       linewidths=0,rasterized=True)
            sm = plt.cm.ScalarMappable(cmap=cmap,norm=Normalize(0,1)); sm.set_array([])
            cb = fig.colorbar(sm,ax=ax,fraction=0.03,pad=0.04)
            cb.set_label("Time"); cb.set_ticks([0,.5,1]); cb.set_ticklabels(["start","mid","end"])
            hs=[]; self._annot(ax,hs); self._setup_std(ax); self._leg(ax,hs)
            self._save(fig,"heatmaps",nm)
        tn = np.linspace(0,1,nf)
        for t in range(tracks.shape[1]):
            xd,yd=self._xy(tracks,t); _plot(np.column_stack([xd,yd,tn]),f"track{t}_temporal_scatter")
        all_pt=[]
        for t in range(tracks.shape[1]):
            xd,yd=self._xy(tracks,t); all_pt.append(np.column_stack([xd,yd,tn]))
        _plot(np.vstack(all_pt),"all_temporal_scatter")

    # 7. Ethogram
    def _ethogram(self, metrics_df):
        if metrics_df.empty:
            return
        zone_names = [z["name"] for z in self.zones] + ["None"]
        zone_cmap  = plt.cm.get_cmap("tab20", len(zone_names))
        zone_to_id = {z: i for i, z in enumerate(zone_names)}
        zone_rgba  = [zone_cmap(i) for i in range(len(zone_names))]
        track_ids  = sorted(metrics_df["track_id"].unique())
        nt         = len(track_ids)

        # Publication-standard width: 7 in (double column).
        # For very long recordings the x-axis is dense — use tick marks
        # every 30 min (or 60 min for recordings > 3 h) so the figure
        # remains readable without being impossibly wide.
        fig, ax = plt.subplots(figsize=(7.0, max(1.5, nt * 0.35 + 0.8)))

        for ri, t in enumerate(track_ids):
            sub    = metrics_df[metrics_df["track_id"] == t].sort_values("time_sec")
            times  = sub["time_sec"].values / 60.0   # convert to minutes
            zones  = sub["zone"].values
            if len(times) == 0:
                continue

            # Group contiguous same-zone runs
            starts = [0]
            cz = zones[0]
            for k in range(1, len(zones)):
                if zones[k] != cz:
                    starts.append(k)
                    cz = zones[k]
            starts.append(len(zones))

            for k in range(len(starts) - 1):
                s, e   = starts[k], starts[k + 1]
                colour = zone_rgba[zone_to_id.get(zones[s], len(zone_names) - 1)]
                t0     = times[s]
                t1     = times[e - 1] + 1.0 / (self.fps * 60.0)
                ax.barh(ri, t1 - t0, left=t0, height=0.8,
                        color=colour, linewidth=0)

        handles = [
            plt.Rectangle((0, 0), 1, 1, color=zone_rgba[zone_to_id[z]], label=z)
            for z in zone_names
        ]
        ax.legend(handles=handles, fontsize=self.style.font_size_legend,
                  loc="upper right", framealpha=0.8)
        ax.set_yticks(range(nt))
        ax.set_yticklabels([f"Track {t}" for t in track_ids])
        ax.set_xlabel("Time (min)")
        ax.set_xlim(0, max_time_min)

        # Smart tick spacing: every 10 min for short, 30 for medium, 60 for long
        if max_time_min <= 60:
            tick_step = 10
        elif max_time_min <= 180:
            tick_step = 30
        else:
            tick_step = 60
        ax.set_xticks(np.arange(0, max_time_min + tick_step, tick_step))
        self._save(fig, "ethogram", "ethogram")

    # 8. Velocity profiles
    def _velocity_profiles(self, metrics_df):
        if metrics_df.empty:
            return
        fvt = self.pcfg.get("metrics", {}).get("freeze_vel_thresh", 1.0)

        for t in sorted(metrics_df["track_id"].unique()):
            sub      = metrics_df[metrics_df["track_id"] == t].sort_values("time_sec")
            time_min = sub["time_sec"].values / 60.0   # minutes
            vel      = sub["velocity_px_s"].values
            frz      = sub["freezing"].values

            # Publication standard: 7 in wide, 2.5 in tall (single metric panel)
            fig, ax = plt.subplots(figsize=(7.0, 2.5))

            # Shade freezing episodes
            fstarts = np.where(np.diff(frz.astype(int)) == 1)[0]
            fends   = np.where(np.diff(frz.astype(int)) == -1)[0]
            if len(frz) > 0 and frz[0]:
                fstarts = np.concatenate([[0], fstarts])
            if len(frz) > 0 and frz[-1]:
                fends = np.concatenate([fends, [len(frz) - 1]])
            for s, e in zip(fstarts, fends):
                if s < len(time_min) and e < len(time_min):
                    ax.axvspan(time_min[s], time_min[e],
                               color="steelblue", alpha=0.2, linewidth=0)

            # For very dense data downsample the plotted line only (not the shading)
            n_pts = len(time_min)
            max_plot_pts = 50_000
            if n_pts > max_plot_pts:
                step = n_pts // max_plot_pts
                ax.plot(time_min[::step], vel[::step],
                        color="black", lw=0.5)
            else:
                ax.plot(time_min, vel, color="black", lw=0.7)

            ax.axhline(fvt, color="red", ls="--", lw=1,
                       label=f"freeze threshold ({fvt} px/s)")
            ax.set_xlabel("Time (min)")
            ax.set_ylabel("Velocity (px/s)")
            if len(time_min):
                ax.set_xlim(time_min.min(), time_min.max())
                t_range = time_min.max() - time_min.min()
                if t_range <= 60:
                    tick_step = 10
                elif t_range <= 180:
                    tick_step = 30
                else:
                    tick_step = 60
                ax.set_xticks(np.arange(
                    int(time_min.min() // tick_step) * tick_step,
                    time_min.max() + tick_step, tick_step
                ))
            ax.legend(fontsize=self.style.font_size_legend)
            self._save(fig, "velocity", f"track{t}_velocity")

    def generate_all(self, tracks, metrics_df, interanimal_df=None):
        jobs = [
            ("trajectory plots",         lambda: self._trajectory_plots(tracks)),
            ("gradient trajectory plots", lambda: self._gradient_trajectory_plots(tracks)),
            ("overlay plots",             lambda: self._overlay_plots(tracks)),
            ("gradient overlay",          lambda: self._gradient_overlay(tracks)),
            ("heatmap plots",             lambda: self._heatmap_plots(tracks)),
            ("temporal scatter",          lambda: self._temporal_scatter(tracks)),
            ("ethogram",                  lambda: self._ethogram(metrics_df)),
            ("velocity profiles",         lambda: self._velocity_profiles(metrics_df)),
        ]
        if interanimal_df is not None and not interanimal_df.empty:
            jobs.append(
                ("interanimal plots", lambda: self._interanimal_plots(interanimal_df))
            )
        for nm, fn in jobs:
            try:
                fn(); logging.info(f"  Plot done: {nm}")
            except Exception as e:
                logging.error(f"  Plot FAILED ({nm}): {e}\n{traceback.format_exc()}")

    # 9. Inter-animal plots
    def _interanimal_plots(self, ia_df: pd.DataFrame) -> None:
        """
        Four publication-ready plots in plots/interanimal/:

        proximity_raster.png
          Ethogram-style raster: one row per animal pair, filled (coloured)
          where the pair is within the proximity threshold.  Immediately shows
          WHEN animals were close without lines overlapping.

        distance_heatmap.png
          Pairs × time-bins matrix.  Colour = mean pairwise distance in each
          bin.  Readable even with 15+ pairs.

        group_distances.png
          Group mean and minimum pairwise distance over time (summary line plot).

        trail_similarity_heatmap.png  (only when sliding-window data is present)
          Pairs × time-bins matrix.  Colour = max trail overlap score.
        """
        if ia_df.empty:
            return

        pairs   = ia_df[["track_a", "track_b"]].drop_duplicates().values.tolist()
        n_pairs = len(pairs)
        if n_pairs == 0:
            return

        # Pair labels for y-axes
        pair_labels = [f"T{a}–T{b}" for a, b in pairs]

        # Time in minutes
        ia_df = ia_df.copy()
        ia_df["time_min"] = ia_df["time_sec"] / 60.0
        max_t_min  = float(ia_df["time_min"].max())

        # Proximity threshold from config (in pixels)
        prox_thresh = self.pcfg.get("metrics", {}).get(
            "interaction_vicinity_px", 50.0
        )

        # ── 1. Proximity raster ───────────────────────────────────────────────
        # One row per pair; filled bar where distance < threshold.
        # Uses the same contiguous-run vectorised approach as the ethogram.
        fig_w = 7.0   # publication double-column width
        fig, ax = plt.subplots(
            figsize=(fig_w, max(3, n_pairs * 0.6 + 1))
        )
        close_colour = "#e6194b"
        far_colour   = "#dddddd"

        for ri, (a, b) in enumerate(pairs):
            sub  = ia_df[(ia_df["track_a"] == a) & (ia_df["track_b"] == b)].sort_values("time_min")
            if sub.empty:
                continue
            times = sub["time_min"].values
            close = (sub["distance_px"].values < prox_thresh)

            # Group contiguous same-state runs
            states  = close.astype(int)
            changes = np.where(np.diff(states, prepend=states[0]+1, append=states[-1]+1))[0]
            for k in range(len(changes) - 1):
                s, e   = changes[k], changes[k + 1]
                is_close = bool(states[s])
                t0 = times[s]
                t1 = times[min(e, len(times) - 1)]
                ax.barh(ri, t1 - t0, left=t0, height=0.7,
                        color=close_colour if is_close else far_colour,
                        linewidth=0)

        ax.set_yticks(range(n_pairs))
        ax.set_yticklabels(pair_labels, fontsize=self.style.font_size_tick)
        ax.set_xlabel("Time (min)")
        ax.set_xlim(0, max_t_min)
        # Legend
        from matplotlib.patches import Patch
        ax.legend(
            handles=[Patch(color=close_colour, label=f"< {prox_thresh:.0f} px"),
                     Patch(color=far_colour,   label=f"≥ {prox_thresh:.0f} px")],
            fontsize=self.style.font_size_legend, loc="upper right"
        )
        self._save(fig, "interanimal", "proximity_raster")

        # ── 2. Distance heatmap (pairs × time bins) ───────────────────────────
        # Bin the session into 1-min bins (or fewer if session is very short).
        bin_min   = max(0.5, min(1.0, max_t_min / 30))
        n_bins    = max(1, int(np.ceil(max_t_min / bin_min)))
        bin_edges = np.linspace(0, max_t_min, n_bins + 1)

        dist_matrix = np.full((n_pairs, n_bins), np.nan)
        for pi, (a, b) in enumerate(pairs):
            sub = ia_df[(ia_df["track_a"] == a) & (ia_df["track_b"] == b)].sort_values("time_min")
            if sub.empty:
                continue
            for bi in range(n_bins):
                mask = (sub["time_min"] >= bin_edges[bi]) & (sub["time_min"] < bin_edges[bi + 1])
                if mask.sum() > 0:
                    dist_matrix[pi, bi] = sub.loc[mask, "distance_px"].mean()

        fig, ax = plt.subplots(figsize=(fig_w, max(3, n_pairs * 0.5 + 1)))
        ax.set_facecolor("white")
        vmax_d = np.nanpercentile(dist_matrix, 95) if not np.all(np.isnan(dist_matrix)) else 1.0
        im = ax.imshow(
            dist_matrix, aspect="auto", origin="upper",
            cmap="RdYlGn_r",   # green (far) → yellow → red (close)
            vmin=0, vmax=max(vmax_d, 1.0),
            extent=[0, max_t_min, n_pairs, 0],
        )
        fig.colorbar(im, ax=ax, fraction=0.03, pad=0.04,
                     label="Mean distance (px)")
        ax.set_yticks(np.arange(n_pairs) + 0.5)
        ax.set_yticklabels(pair_labels, fontsize=self.style.font_size_tick)
        ax.set_xlabel("Time (min)")
        self._save(fig, "interanimal", "distance_heatmap")

        # ── 3. Group summary line plot ────────────────────────────────────────
        grp = ia_df.drop_duplicates("frame").sort_values("time_min")
        if not grp.empty:
            fig, ax = plt.subplots(
                figsize=(fig_w, max(4, self.style.fig_height // 2))
            )
            ax.plot(grp["time_min"], grp["group_mean_dist"],
                    color="#1f77b4", lw=1.2, label="Group mean distance")
            ax.plot(grp["time_min"], grp["group_min_dist"],
                    color="#d62728", lw=1.2, linestyle="--",
                    label="Group min distance")
            ax.axhline(prox_thresh, color="gray", lw=0.8, ls=":",
                       label=f"proximity threshold ({prox_thresh:.0f} px)")
            ax.set_xlabel("Time (min)")
            ax.set_ylabel("Distance (px)")
            ax.set_xlim(0, max_t_min)
            ax.legend(fontsize=self.style.font_size_legend)
            self._save(fig, "interanimal", "group_distances")

        # ── 4. Trail similarity heatmap (pairs × time bins) ──────────────────
        if ("trail_overlap_ab" in ia_df.columns
                and ia_df["trail_overlap_ab"].notna().any()):

            sim_matrix = np.full((n_pairs, n_bins), np.nan)
            for pi, (a, b) in enumerate(pairs):
                sub = ia_df[(ia_df["track_a"] == a) & (ia_df["track_b"] == b)].sort_values("time_min")
                if sub.empty or sub["trail_overlap_ab"].isna().all():
                    continue
                overlap = sub[["trail_overlap_ab", "trail_overlap_ba"]].max(axis=1)
                for bi in range(n_bins):
                    mask = (sub["time_min"] >= bin_edges[bi]) & (sub["time_min"] < bin_edges[bi + 1])
                    if mask.sum() > 0 and overlap[mask].notna().any():
                        sim_matrix[pi, bi] = overlap[mask].mean()

            if not np.all(np.isnan(sim_matrix)):
                thresh = self.pcfg.get("trajectory_similarity", {}).get(
                    "trail_min_overlap_frac", 0.3
                )
                fig, ax = plt.subplots(figsize=(fig_w, max(3, n_pairs * 0.5 + 1)))
                ax.set_facecolor("white")
                im = ax.imshow(
                    sim_matrix, aspect="auto", origin="upper",
                    cmap="hot",
                    vmin=0, vmax=1,
                    extent=[0, max_t_min, n_pairs, 0],
                )
                fig.colorbar(im, ax=ax, fraction=0.03, pad=0.04,
                             label="Trail overlap (0–1)")
                # Mark the following threshold with a text note
                ax.text(0.01, -0.12,
                        f"Following threshold: {thresh:.2f}",
                        transform=ax.transAxes,
                        fontsize=self.style.font_size_legend - 1,
                        color="gray")
                ax.set_yticks(np.arange(n_pairs) + 0.5)
                ax.set_yticklabels(pair_labels, fontsize=self.style.font_size_tick)
                ax.set_xlabel("Time (min)")
                self._save(fig, "interanimal", "trail_similarity_heatmap")

    def generate_gif(self, tracks):
        if not _IMAGEIO_OK:
            logging.warning("imageio not available — skipping animated GIF."); return
        try: self._animated_heatmap_gif(tracks)
        except Exception as e: logging.error(f"GIF failed: {e}")

    def _animated_heatmap_gif(self, tracks):
        nf     = tracks.shape[0]
        # Clamp window to actual session length so short recordings still produce a GIF
        raw_win_f = int(self.style.gif_window_min * 60 * self.fps)
        win_f  = min(raw_win_f, nf)
        step   = max(1, win_f // 20)
        w,h    = self.transform.display_width, self.transform.display_height
        bin_sz = 10
        out    = self.dirs["heatmaps"] / f"animated_heatmap{self.suffix}.gif"

        if w <= 0 or h <= 0:
            logging.warning("GIF skipped: display dimensions are zero (check crop config).")
            return

        frames_gif = []
        for f_end in range(step, nf + step, step):
            f_end   = min(f_end, nf)
            f_start = max(0, f_end - win_f)
            cx, cy  = [], []
            for t in range(tracks.shape[1]):
                xd, yd = self._xy(tracks, t)
                cx.append(xd[f_start:f_end]); cy.append(yd[f_start:f_end])
            cxa = np.concatenate(cx); cya = np.concatenate(cy)
            valid = ~np.isnan(cxa) & ~np.isnan(cya)
            if valid.sum() < 5: continue
            hm, _, _ = np.histogram2d(cxa[valid], cya[valid],
                                      bins=[max(1, w // bin_sz), max(1, h // bin_sz)],
                                      range=[[0, w], [0, h]])
            # Convert to minutes, clip to 95th percentile
            hm_min = hm / (self.fps * 60.0)
            vmax   = np.percentile(hm_min[hm_min > 0], 95) if (hm_min > 0).any() else 1e-6

            fig, ax = plt.subplots(figsize=(6, 5))
            ax.set_facecolor("white")
            ax.imshow(hm_min.T, origin="upper", cmap="YlOrRd",
                      vmin=0, vmax=max(vmax, 1e-6),
                      extent=[0, w, h, 0], aspect="equal")
            ax.set_xlabel("x (px)"); ax.set_ylabel("y (px)")

            # Running clock: show the current recording time (end of window)
            # This is what the heatmap represents — accumulated positions up
            # to this moment in the recording.
            current_min = min(f_end, nf) / (self.fps * 60.0)
            ax.text(0.02, 0.97,
                    f"{current_min:.1f} min",
                    transform=ax.transAxes,
                    fontsize=9, fontweight="bold",
                    color="black", va="top", ha="left",
                    bbox=dict(boxstyle="round,pad=0.25", fc="white",
                              ec="#aaaaaa", alpha=0.85))
            fig.canvas.draw()
            buf = fig.canvas.buffer_rgba()
            rgba = np.asarray(buf)
            frames_gif.append(rgba[:, :, :3].copy())
            plt.close(fig)
            if f_end >= nf:
                break

        if frames_gif:
            imageio.mimsave(str(out), frames_gif, fps=self.style.gif_fps, loop=0)
            logging.info(f"Saved animated GIF → {out.name} ({len(frames_gif)} frames)")

# ── LabelledVideoRenderer ─────────────────────────────────────────────────────
class LabelledVideoRenderer:
    def __init__(self, merged_video, output_path, tracks, node_names,
                 pipeline_cfg, transform, fps) -> None:
        self.video_path = merged_video
        self.out_path   = output_path
        self.tracks     = tracks
        self.node_names = node_names
        self.transform  = transform
        self.fps        = fps
        lc              = pipeline_cfg.get("labelled_video", {})
        tc              = pipeline_cfg.get("colours", {}).get("tracks", [])
        self.track_cols = tc
        self.trail_len  = int(lc.get("trail_length_frames", 60))
        self.node_r     = int(lc.get("node_radius_px", 3))
        self.edge_w     = int(lc.get("edge_width_px", 1))
        self.node_alpha = int(lc.get("node_alpha", 180))
        self.trail_amax = int(lc.get("trail_alpha_max", 200))
        self.trail_amin = int(lc.get("trail_alpha_min", 10))
        self.codec      = lc.get("output_codec", "mp4v")
        self.arena_crop = bool(lc.get("arena_crop", True))
        self._ti        = _node_idx(node_names, "thorax", 0)

    def _bgr(self, t):
        if self.track_cols:
            h = self.track_cols[t % len(self.track_cols)].lstrip("#")
            r,g,b = int(h[:2],16),int(h[2:4],16),int(h[4:],16)
            return b,g,r
        return [(230,25,75),(60,180,75),(67,99,216),(245,130,49),(145,30,180)][t%5]

    def render(self) -> None:
        """
        Render labelled video with fading trails.

        Performance fix
        ---------------
        The previous implementation did frame.copy() + addWeighted once per
        trail segment per track per frame, i.e. (trail_len × n_tracks) full-
        frame copies every frame.  For 60-segment trails and 6 tracks on a
        1080p video that is 360 full-frame copy-blend ops per frame — gigabytes
        of data per second, guaranteed hang.

        This version draws ALL trail segments onto a single pre-allocated
        overlay array using cv2.polylines with per-segment colours, then
        blends once per frame.  Node circles are also drawn onto the overlay
        then blended in a single addWeighted call.  Total cost: 1 copy +
        1 blend per frame regardless of trail length or track count.

        Codec fix
        ---------
        cv2.VideoWriter with mp4v on Linux often produces unplayable files
        because OpenCV's mp4v muxer does not always write the correct MP4
        container headers.  We pipe raw BGR frames to FFmpeg via stdin
        instead, which produces a clean H.264 MP4 with correct headers.
        """
        cap = cv2.VideoCapture(str(self.video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {self.video_path}")

        orig_w   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        orig_h   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        src_fps  = cap.get(cv2.CAP_PROP_FPS) or self.fps
        n_src    = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        # Determine crop region
        if self.arena_crop and not self.transform.no_crop:
            cx0, cy0 = self.transform.crop_x0, self.transform.crop_y0
            cx1, cy1 = self.transform.crop_x1, self.transform.crop_y1
            out_w, out_h = cx1 - cx0, cy1 - cy0
        else:
            cx0, cy0, out_w, out_h = 0, 0, orig_w, orig_h

        # Make dimensions even — H.264 requires width and height both even
        out_w = out_w if out_w % 2 == 0 else out_w - 1
        out_h = out_h if out_h % 2 == 0 else out_h - 1

        # Open FFmpeg process to receive raw frames via stdin
        ffmpeg_cmd = [
            _FFMPEG_EXE,
            "-y",
            "-f", "rawvideo",
            "-vcodec", "rawvideo",
            "-s", f"{out_w}x{out_h}",
            "-pix_fmt", "bgr24",
            "-r", str(src_fps),
            "-i", "pipe:0",
            "-c:v", "libx264",
            "-preset", "fast",
            "-crf", "18",
            "-pix_fmt", "yuv420p",   # required for broad player compatibility
            "-an",
            "-loglevel", "warning",
            str(self.out_path),
        ]

        try:
            ffmpeg_proc = subprocess.Popen(
                ffmpeg_cmd,
                stdin=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
        except Exception as exc:
            cap.release()
            raise RuntimeError(f"Could not start FFmpeg for labelled video: {exc}")

        n_tracks     = self.tracks.shape[1]
        n_track_frames = self.tracks.shape[0]
        trail_deques = [deque(maxlen=self.trail_len) for _ in range(n_tracks)]

        # Pre-compute BGR colours and alpha-weighted colour table for trails.
        # For each track, we pre-build a list of (colour_with_alpha_factor)
        # corresponding to trail positions 0 (oldest) … trail_len-1 (newest).
        track_bgr = [self._bgr(t) for t in range(n_tracks)]

        # Overlay buffer: same size as source frame, reused every iteration
        overlay = np.zeros((orig_h, orig_w, 3), dtype=np.uint8)

        f = 0
        log_interval = max(1, min(500, n_src // 20))
        logging.info(f"Rendering labelled video: {n_src} frames → {self.out_path.name}")

        try:
            while True:
                ret, frame = cap.read()
                if not ret or f >= n_track_frames:
                    break

                # Zero the overlay buffer
                overlay[:] = 0

                for t in range(n_tracks):
                    col_bgr = track_bgr[t]
                    th_pos  = self.tracks[f, t, self._ti]

                    if not np.isnan(th_pos).any():
                        trail_deques[t].append(
                            (int(np.clip(th_pos[0], 0, orig_w - 1)),
                             int(np.clip(th_pos[1], 0, orig_h - 1)))
                        )

                    trail = list(trail_deques[t])
                    n_seg = len(trail)

                    if n_seg >= 2:
                        # Draw all trail segments at once using colour-faded
                        # per-segment lines.  We split into groups by alpha
                        # level to minimise draw calls while preserving fade.
                        # 8 alpha steps is visually smooth and cheap.
                        n_steps = min(8, n_seg - 1)
                        step_size = max(1, (n_seg - 1) // n_steps)
                        for step in range(n_steps):
                            seg_start = step * step_size
                            seg_end   = min(seg_start + step_size + 1, n_seg)
                            if seg_end <= seg_start + 1:
                                continue
                            pts = np.array(
                                trail[seg_start:seg_end], dtype=np.int32
                            ).reshape(-1, 1, 2)
                            # Alpha fraction: 0 = oldest, 1 = newest
                            alpha_frac = (seg_start + seg_end) / 2 / max(n_seg - 1, 1)
                            brightness = int(
                                self.trail_amin
                                + alpha_frac * (self.trail_amax - self.trail_amin)
                            )
                            # Scale colour by brightness factor
                            scaled_col = tuple(
                                int(c * brightness / 255) for c in col_bgr
                            )
                            cv2.polylines(
                                overlay, [pts], False, scaled_col,
                                thickness=2, lineType=cv2.LINE_AA
                            )

                    # Skeleton edges
                    fd = self.tracks[f, t]
                    for ni in range(fd.shape[0] - 1):
                        p1, p2 = fd[ni], fd[ni + 1]
                        if not (np.isnan(p1).any() or np.isnan(p2).any()):
                            cv2.line(
                                overlay,
                                (int(np.clip(p1[0], 0, orig_w-1)),
                                 int(np.clip(p1[1], 0, orig_h-1))),
                                (int(np.clip(p2[0], 0, orig_w-1)),
                                 int(np.clip(p2[1], 0, orig_h-1))),
                                col_bgr, self.edge_w, cv2.LINE_AA,
                            )

                    # Keypoint dots
                    for ni in range(fd.shape[0]):
                        pos = fd[ni]
                        if not np.isnan(pos).any():
                            cv2.circle(
                                overlay,
                                (int(np.clip(pos[0], 0, orig_w-1)),
                                 int(np.clip(pos[1], 0, orig_h-1))),
                                self.node_r, col_bgr, -1, cv2.LINE_AA,
                            )

                # Single blend: frame + overlay in one addWeighted call
                alpha_overlay = self.node_alpha / 255.0
                cv2.addWeighted(overlay, alpha_overlay, frame, 1.0, 0, frame)

                # Crop to arena
                out_frame = frame[cy0:cy0 + out_h, cx0:cx0 + out_w]

                # Write raw bytes to FFmpeg stdin
                try:
                    ffmpeg_proc.stdin.write(out_frame.tobytes())
                except BrokenPipeError:
                    logging.error("FFmpeg pipe broke — labelled video may be incomplete.")
                    break

                f += 1
                if f % log_interval == 0:
                    logging.info(f"  Labelled video: {f}/{n_src} frames")

        except Exception as exc:
            logging.error(f"Labelled video render error at frame {f}: {exc}")
            logging.error(traceback.format_exc())
        finally:
            cap.release()
            try:
                ffmpeg_proc.stdin.close()
                ffmpeg_proc.wait(timeout=60)
            except Exception:
                ffmpeg_proc.kill()

        if self.out_path.exists() and self.out_path.stat().st_size > 10_000:
            logging.info(
                f"Labelled video saved → {self.out_path.name} "
                f"({self.out_path.stat().st_size // 1_000_000} MB, {f} frames)"
            )
        else:
            logging.warning(
                f"Labelled video output is missing or very small: {self.out_path}"
            )

# ── HDF5 + CSV I/O ────────────────────────────────────────────────────────────
def save_hdf5(output_dir, tracks, node_names, fps, vid_id,
              frame_map, transform, merged_video, filename="processed_tracks.h5"):
    p = output_dir / "data" / filename
    (output_dir/"data").mkdir(parents=True,exist_ok=True)
    with h5py.File(p,"w") as fh:
        fh.create_dataset("tracks",data=tracks,compression="gzip",compression_opts=4)
        fh.create_dataset("node_names",data=np.array(node_names,dtype="S"))
        fh.attrs["fps"]=fps; fh.attrs["vid_id"]=vid_id
        fh.attrs["n_tracks"]=tracks.shape[1]; fh.attrs["n_frames"]=tracks.shape[0]
        fh.attrs["n_nodes"]=tracks.shape[2]
        fh.attrs["crop_x0"]=transform.crop_x0; fh.attrs["crop_y0"]=transform.crop_y0
        fh.attrs["crop_x1"]=transform.crop_x1; fh.attrs["crop_y1"]=transform.crop_y1
        fh.attrs["no_crop"]=transform.no_crop
        if merged_video: fh.attrs["merged_video_path"]=str(merged_video)
        if frame_map:
            fh.create_dataset("frame_map/video_path",
                              data=np.array([m["video_path"] for m in frame_map],dtype="S"))
            fh.create_dataset("frame_map/frame_idx",
                              data=np.array([m["frame_idx"] for m in frame_map],dtype=np.int32))
            fh.create_dataset("frame_map/chunk_idx",
                              data=np.array([m["chunk_idx"] for m in frame_map],dtype=np.int32))
    logging.info(f"Saved HDF5 → {p.name}")
    return p

def save_csvs(output_dir, perframe_df, rolling_df, cumulative_df,
              summary_df, interanimal_df, zone_trans_df, suffix=""):
    dd = output_dir/"data"; dd.mkdir(parents=True,exist_ok=True)
    for df,nm in [(perframe_df,"metrics_perframe"),(rolling_df,"metrics_rolling"),
                  (cumulative_df,"metrics_cumulative"),(summary_df,"session_summary"),
                  (interanimal_df,"interanimal_metrics"),(zone_trans_df,"zone_transitions")]:
        if df is not None and not df.empty:
            df.to_csv(dd/f"{nm}{suffix}.csv",index=False)
            logging.info(f"Saved CSV → {nm}{suffix}.csv")

def load_hdf5_metadata(h5_path: Path) -> dict:
    out: dict = {}
    with h5py.File(h5_path,"r") as fh:
        for k in fh.attrs: out[k]=fh.attrs[k]
        raw = fh["node_names"][:]
        out["node_names"]=[n.decode() if isinstance(n,bytes) else n for n in raw]
    return out

def load_slp_to_array(slp_path, node_names_ref=None, max_animals=6):
    labels = sleap_io.load_slp(str(slp_path))
    raw    = labels.numpy()
    if raw.ndim != 4:
        raise ValueError(f"Unexpected shape {raw.shape}")
    node_names: List[str] = [n.name for n in labels.skeletons[0].nodes]
    n_skel = len(node_names)
    if raw.shape[2] != n_skel:
        if raw.shape[1] == n_skel:
            logging.warning(f"{slp_path.name}: swapped axes; correcting.")
            raw = np.moveaxis(raw,1,2)
        else:
            raise ValueError(f"{slp_path.name}: shape {raw.shape} vs skeleton {n_skel}")
    F,T,N,D = raw.shape
    if F==0: raise ValueError(f"{slp_path.name}: no frames.")
    if T==0: raise ValueError(f"{slp_path.name}: no tracks.")
    if node_names_ref is not None and node_names_ref != node_names:
        tgt = len(node_names_ref)
        aligned = np.full((F,T,tgt,D),np.nan,dtype=raw.dtype)
        for li,nm in enumerate(node_names):
            if nm in node_names_ref:
                aligned[:,:,node_names_ref.index(nm),:]=raw[:,:,li,:]
        raw=aligned; node_names=node_names_ref
    if T < max_animals:
        pad = np.full((F,max_animals-T,raw.shape[2],D),np.nan,dtype=raw.dtype)
        raw = np.concatenate([raw,pad],axis=1)
    return raw, node_names

def export_sleap_slp(output_dir, tracks, node_names, merged_video,
                     filename="merged_tracks.predictions.slp"):
    """
    Write a SLEAP-compatible .slp file from the processed tracks array.

    Instance construction strategy
    --------------------------------
    sleap_io's API has changed across versions.  We try three approaches in
    order, from most to least preferred:

      1. PredictedInstance.from_numpy(points=...) — sleap_io >= 0.0.14
         'points' is the correct keyword (NOT 'points_array').

      2. PredictedInstance.from_numpy positional — works across all versions
         that have from_numpy.

      3. Explicit point dict with sleap_io.Point objects — always works because
         Instance/PredictedInstance have accepted {Node: Point} dicts since v0.0.1.
         NaN coords → Point(x=0, y=0, visible=False).

    The first successful approach is used for the entire export.
    Errors are re-raised so they appear in the terminal.
    """
    slp_path = output_dir / filename
    try:
        n_frames, n_tracks, n_nodes_arr, _ = tracks.shape
        vf = (str(merged_video) if merged_video and Path(merged_video).exists()
              else str(output_dir / "videos" / "merged_video.mp4"))
        if not (merged_video and Path(merged_video).exists()):
            logging.warning("merged_video.mp4 not found; .slp will need manual re-linking.")

        # Build skeleton with explicit Node objects so the skeleton's internal
        # node list and our node_objs list are the SAME objects.
        # Using Skeleton(node_names) creates its OWN Node objects internally —
        # those objects are then different from any node_objs we build separately,
        # breaking both from_numpy validation and the {Node: Point} dict approach.
        node_objs  = [sleap_io.Node(name=n) for n in node_names]
        skeleton   = sleap_io.Skeleton(nodes=node_objs)
        # Re-fetch nodes from the skeleton to guarantee we use exactly the
        # same objects the skeleton holds (attrs/pydantic may copy on init).
        skel_nodes = list(skeleton.nodes)

        slp_tracks = [sleap_io.Track(name=f"animal_{t}") for t in range(n_tracks)]
        video      = sleap_io.Video(filename=vf)

        # Probe which instance-construction API is available — log diagnostics
        # so failures are visible in the session log.
        _build_instance = _make_instance_builder(skeleton, skel_nodes, slp_tracks)

        lframes = []
        for f in range(n_frames):
            instances = []
            for t in range(n_tracks):
                fd = tracks[f, t]                    # (n_nodes, 2)
                if np.all(np.isnan(fd[:, 0])):
                    continue                         # entirely absent — skip
                inst = _build_instance(fd, t)
                if inst is not None:
                    instances.append(inst)

            if instances:
                lframes.append(sleap_io.LabeledFrame(
                    video=video, frame_idx=f, instances=instances
                ))

        labels = sleap_io.Labels(
            labeled_frames = lframes,
            skeletons      = [skeleton],
            videos         = [video],
            tracks         = slp_tracks,
        )
        labels.save(str(slp_path))
        logging.info(
            f"Saved SLEAP file → {slp_path.name} "
            f"({len(lframes)} labeled frames, {n_tracks} tracks)"
        )

    except Exception as exc:
        logging.error(f"SLP export FAILED: {exc}\n{traceback.format_exc()}")
        raise   # propagate so caller reports it clearly


def _make_instance_builder(skeleton, skel_nodes, slp_tracks):
    """
    Return a callable  (fd: np.ndarray, track_idx: int) -> PredictedInstance
    using whichever sleap_io API is available in the installed version.

    Confirmed working API (logged at the start of each export run):
        PredictedInstance(points=(n_nodes,2) ndarray, skeleton=...,
                          score=float, track=...)

    Fallbacks are retained for other sleap_io versions.
    """
    import inspect

    n_nodes = len(skel_nodes)
    dummy   = np.zeros((n_nodes, 2), dtype=np.float32)
    scores  = np.ones(n_nodes, dtype=np.float32)

    # Introspect PredictedInstance once and log at DEBUG so the session log
    # doesn't flood INFO output on every run.
    try:
        pi_params = list(inspect.signature(sleap_io.PredictedInstance).parameters.keys())
    except Exception:
        pi_params = []
    logging.debug(f"SLP export probe — PredictedInstance params: {pi_params}")

    # ── Approach 1: PredictedInstance(points=(n_nodes,3) array) ──────────────
    # Per the official sleap-io docs, the `points` constructor argument accepts
    # arrays of shape (n_nodes, 2), (n_nodes, 3), or (n_nodes, 4), where the
    # columns are [x, y], [x, y, visible], or [x, y, visible, complete].
    # Using (n_nodes, 3) with visible=0 for NaN keypoints is the correct, clean
    # way to mark missing keypoints as invisible — no phantom points at (0,0).
    # Reference: io.sleap.ai docs, labelstudio.py source, Instance class docstring.
    pts_kw = next((p for p in pi_params if p in ("points", "numpy", "points_array")),
                  "points")
    sc_kw  = next((p for p in pi_params if p in ("score", "tracking_score")), "score")
    tr_kw  = next((p for p in pi_params if p in ("track",)), "track")

    def _make_points_3col(fd: np.ndarray) -> np.ndarray:
        """Build (n_nodes, 3) array: [x, y, visible].  NaN → x=0, y=0, visible=0."""
        pts = np.zeros((len(fd), 3), dtype=np.float32)
        valid = ~np.isnan(fd[:, 0])
        pts[valid, 0]  = fd[valid, 0].astype(np.float32)
        pts[valid, 1]  = fd[valid, 1].astype(np.float32)
        pts[valid, 2]  = 1.0   # visible
        pts[~valid, 2] = 0.0   # invisible
        return pts

    try:
        # Probe with a mixed array: first node valid, rest NaN → invisible
        probe = _make_points_3col(np.vstack([
            [[1.0, 1.0]],
            np.full((max(0, n_nodes - 1), 2), np.nan),
        ]))
        sleap_io.PredictedInstance(**{
            "skeleton": skeleton,
            pts_kw: probe,
            sc_kw:  1.0,
            tr_kw:  slp_tracks[0],
        })
        logging.info(
            f"SLP export: PredictedInstance({pts_kw}=(n,3) with visibility column) "
            f"[approach 1 — missing keypoints correctly marked invisible]"
        )

        def _direct_vis(fd, t):
            return sleap_io.PredictedInstance(**{
                "skeleton": skeleton,
                pts_kw: _make_points_3col(fd),
                sc_kw:  1.0,
                tr_kw:  slp_tracks[t],
            })
        return _direct_vis

    except Exception as e1:
        logging.warning(f"SLP export approach 1 ((n,3) visibility array) failed: {e1}")

    # ── Approach 1b: (n,2) with NaN passthrough ───────────────────────────────
    # If the version doesn't support the visibility column, pass NaN directly —
    # sleap-io internally interprets NaN x/y as invisible in many versions.
    try:
        nan_dummy = np.full((n_nodes, 2), np.nan, dtype=np.float32)
        nan_dummy[0] = [1.0, 1.0]
        sleap_io.PredictedInstance(**{
            "skeleton": skeleton, pts_kw: nan_dummy, sc_kw: 1.0, tr_kw: slp_tracks[0],
        })
        logging.info(f"SLP export: PredictedInstance({pts_kw}=(n,2) NaN passthrough) [approach 1b]")

        def _direct_nan(fd, t):
            return sleap_io.PredictedInstance(**{
                "skeleton": skeleton,
                pts_kw: fd.astype(np.float32),
                sc_kw:  1.0,
                tr_kw:  slp_tracks[t],
            })
        return _direct_nan

    except Exception as e1b:
        logging.warning(f"SLP export approach 1b (NaN passthrough) failed: {e1b}")

    # ── Approach 1c: (n,2) NaN→0 fallback (creates phantom points) ───────────
    try:
        sleap_io.PredictedInstance(**{
            "skeleton": skeleton, pts_kw: dummy, sc_kw: 1.0, tr_kw: slp_tracks[0],
        })
        logging.warning(
            f"SLP export: PredictedInstance({pts_kw}=(n,2) NaN→0) [approach 1c — "
            f"missing keypoints WILL appear as phantom points at (0,0)]"
        )

        def _direct_zero(fd, t):
            return sleap_io.PredictedInstance(**{
                "skeleton": skeleton,
                pts_kw: np.nan_to_num(fd, nan=0.0).astype(np.float32),
                sc_kw:  1.0,
                tr_kw:  slp_tracks[t],
            })
        return _direct_zero

    except Exception as e1c:
        logging.warning(f"SLP export approach 1c (NaN→0 fallback) failed: {e1c}")

    # ── Approach 2: from_numpy keyword ────────────────────────────────────────
    try:
        fn_params = list(inspect.signature(sleap_io.PredictedInstance.from_numpy).parameters.keys())
        pts_kw2   = next((p for p in fn_params if p in ("points", "points_array", "numpy")), None)
        sc_kw2    = next((p for p in fn_params if p in ("score", "tracking_score")), "score")
        if pts_kw2:
            sleap_io.PredictedInstance.from_numpy(**{
                pts_kw2: dummy, "point_scores": scores,
                sc_kw2: 1.0, "skeleton": skeleton, "track": slp_tracks[0],
            })
            logging.info(f"SLP export: from_numpy({pts_kw2}=...) [approach 2]")

            def _fn_kw(fd, t):
                fd_c  = np.nan_to_num(fd, nan=0.0).astype(np.float32)
                pt_sc = np.where(np.isnan(fd[:, 0]), 0.0, 1.0).astype(np.float32)
                return sleap_io.PredictedInstance.from_numpy(**{
                    pts_kw2: fd_c, "point_scores": pt_sc,
                    sc_kw2: 1.0, "skeleton": skeleton, "track": slp_tracks[t],
                })
            return _fn_kw
    except Exception as e2:
        logging.warning(f"SLP export approach 2 (from_numpy kw) failed: {e2}")

    # ── Approach 3: from_numpy positional ─────────────────────────────────────
    try:
        sleap_io.PredictedInstance.from_numpy(dummy, scores, 1.0, skeleton, slp_tracks[0])
        logging.info("SLP export: from_numpy positional [approach 3]")

        def _fn_pos(fd, t):
            fd_c  = np.nan_to_num(fd, nan=0.0).astype(np.float32)
            pt_sc = np.where(np.isnan(fd[:, 0]), 0.0, 1.0).astype(np.float32)
            return sleap_io.PredictedInstance.from_numpy(fd_c, pt_sc, 1.0, skeleton, slp_tracks[t])
        return _fn_pos
    except Exception as e3:
        logging.warning(f"SLP export approach 3 (from_numpy positional) failed: {e3}")

    # ── Approach 4: {Node: PointObj} dict ─────────────────────────────────────
    _PointCls = None
    for _getter in [
        lambda: sleap_io.Point,
        lambda: sleap_io.PredictedPoint,
        lambda: getattr(__import__("sleap_io.model.instances", fromlist=["Point"]), "Point"),
        lambda: getattr(__import__("sleap_io.model.instances", fromlist=["PredictedPoint"]), "PredictedPoint"),
    ]:
        try:
            cls = _getter()
            cls(x=0.0, y=0.0)
            _PointCls = cls
            logging.info(f"SLP export: found Point class: {cls}")
            break
        except Exception:
            pass

    if _PointCls is not None:
        try:
            def _dict_pt(fd, t):
                pts = {}
                for ni, node_obj in enumerate(skel_nodes):
                    x, y    = float(fd[ni, 0]), float(fd[ni, 1])
                    missing = np.isnan(x) or np.isnan(y)
                    try:
                        pts[node_obj] = _PointCls(x=0.0 if missing else x,
                                                   y=0.0 if missing else y,
                                                   visible=not missing)
                    except TypeError:
                        pts[node_obj] = _PointCls(x=0.0 if missing else x,
                                                   y=0.0 if missing else y)
                return sleap_io.PredictedInstance(
                    skeleton=skeleton, points=pts, track=slp_tracks[t], score=1.0,
                )
            _dict_pt(dummy, 0)
            logging.info("SLP export: {Node:Point} dict [approach 4]")
            return _dict_pt
        except Exception as e4:
            logging.warning(f"SLP export approach 4 (Point dict) failed: {e4}")

    # ── Nothing worked ────────────────────────────────────────────────────────
    raise RuntimeError(
        "Cannot construct sleap_io.PredictedInstance with any known API.\n"
        f"PredictedInstance constructor params: {pi_params}\n"
        "Check DEBUG-level session logs for probe details, or open an issue."
    )
