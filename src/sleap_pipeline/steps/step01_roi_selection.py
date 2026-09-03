"""Step 1: Interactive ROI selection via napari.

Opens the first frame of the first video chunk and lets the user draw:
  - crop_region  [green rectangle]  — arena bounding box (single shape)
  - ocr_region   [yellow rectangle] — timestamp location (single shape)
  - zone_<name>  [blue polygon]     — one layer per canonical zone name
  - object_<name>[red polygon]      — one layer per canonical object name

Each zone/object gets its own named layer so no terminal prompts are needed.
Extra zones or objects can be added by creating new layers in napari named
``zone_X`` or ``object_X``.  Any layer not matching these prefixes is ignored.

Saves results to ``analysis_config.json`` in the output directory.
"""

import json
import logging
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np
from sleap_pipeline.utils import probe_fps as _probe_fps


def run(video_path: Path, output_dir: Path, vid_id: str = "",
        config_path: Optional[Path] = None,
        canonical: Optional[dict] = None,
        pipeline_cfg: Optional[dict] = None) -> Path:
    """Launch the napari ROI selection GUI.

    Parameters
    ----------
    video_path : Path
        Path to the first video chunk (or merged video).
    output_dir : Path
        Session output directory.
    vid_id : str
        Display name for the session.
    config_path : Path, optional
        Override path for analysis_config.json.
    canonical : dict, optional
        Experiment-level canonical lists.  Expected keys:
        ``"zones"`` and ``"objects"`` — each a list of allowed name strings.
        When provided, one layer per name is pre-created in the viewer.
    pipeline_cfg : dict, optional
        Full pipeline config.  Used to determine whether timestamp OCR is
        enabled so the GUI shows the appropriate warning.

    Returns
    -------
    Path
        Path to the saved ``analysis_config.json``.
    """
    cfg_path = config_path or (output_dir / "analysis_config.json")

    if cfg_path.exists():
        logging.info(f"ROI config already exists: {cfg_path.name} — skipping.")
        return cfg_path

    import napari

    fps, frame = _read_first_frame(video_path)
    img_h, img_w = frame.shape[:2]

    canonical_zones   = (canonical or {}).get("zones", [])
    canonical_objects = (canonical or {}).get("objects", [])
    ocr_enabled = (pipeline_cfg or {}).get(
        "timestamp_validation", {}).get("enabled", True)

    viewer = napari.Viewer(title=(
        f"Mark ROIs: {vid_id or video_path.stem}  |  "
        "GREEN=crop  YELLOW=ocr  BLUE=zones  RED=objects  —  close when done"
    ))
    viewer.add_image(frame, name="video_frame")

    # ── Fixed utility layers ─────────────────────────────────────────────────
    viewer.add_shapes(
        [], name="crop_region", ndim=2,
        edge_color="green", face_color=[0, 1, 0, 0.06], edge_width=3,
    )
    viewer.add_shapes(
        [], name="ocr_region", ndim=2,
        edge_color="yellow", face_color=[1, 1, 0, 0.06], edge_width=2,
    )

    # ── One layer per zone name ──────────────────────────────────────────────
    zone_names = canonical_zones or ["zone_1"]
    for zname in zone_names:
        layer_name = zname if zname.startswith("zone_") else f"zone_{zname}"
        viewer.add_shapes(
            [], name=layer_name, ndim=2,
            edge_color="#4488ff", face_color=[0.27, 0.53, 1, 0.15], edge_width=2,
        )

    # ── One layer per object name ────────────────────────────────────────────
    obj_names = canonical_objects or ["object_1"]
    for oname in obj_names:
        layer_name = oname if oname.startswith("object_") else f"object_{oname}"
        viewer.add_shapes(
            [], name=layer_name, ndim=2,
            edge_color="#ff4444", face_color=[1, 0.27, 0.27, 0.15], edge_width=2,
        )

    _print_guide(vid_id or video_path.stem, zone_names, obj_names, ocr_enabled)

    napari.run()

    if ocr_enabled and len(viewer.layers["ocr_region"].data) < 1:
        logging.warning(
            "Timestamp OCR is enabled but no OCR region was drawn.\n"
            "  Re-run Step 1 and draw a rectangle in the 'ocr_region' layer,\n"
            "  OR disable OCR in the config: timestamp_validation.enabled: false")

    _save_config(cfg_path, viewer, fps, img_w, img_h)
    return cfg_path


def load_config(config_path: Path) -> dict:
    """Load and return the analysis config dict."""
    with open(config_path) as fh:
        return json.load(fh)


# ── Internal helpers ────────────────────────────────────────────────────────

def _read_first_frame(video_path: Path):
    fps = _probe_fps(video_path, fallback=30.0)
    cap = cv2.VideoCapture(str(video_path))
    ret, frame = cap.read()
    cap.release()
    if not ret:
        raise RuntimeError(f"Could not read video: {video_path}")
    return fps, cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def _print_guide(vid_id: str, zone_names: list, obj_names: list,
                 ocr_enabled: bool) -> None:
    print(f"\n{'─'*60}")
    print(f"NAPARI ROI marking — {vid_id}")
    print(f"{'─'*60}")
    print("  crop_region  [green rectangle]  → draw ONE rectangle around the arena")
    if ocr_enabled:
        print("  ocr_region   [yellow rectangle] → draw ONE rectangle over the timestamp")
    else:
        print("  ocr_region   [yellow rectangle] → optional (OCR disabled in config)")
    if zone_names:
        print(f"  zone layers  [blue polygons]    → {zone_names}")
    if obj_names:
        print(f"  object layers[red polygons]     → {obj_names}")
    print()
    print("  To add more zones/objects: click ⊕ in the Layers panel,")
    print("  name the new layer  zone_X  or  object_X,  then draw.")
    print()
    print("  Close the napari window when done.")
    print(f"{'─'*60}\n")


def _save_config(cfg_path: Path, viewer, fps: float,
                 img_w: int, img_h: int) -> None:
    # ── Crop region ──────────────────────────────────────────────────────────
    crop_region = None
    crop_data = viewer.layers["crop_region"].data
    if len(crop_data) > 0:
        if len(crop_data) > 1:
            logging.warning("Multiple crop rectangles drawn — using the first one.")
        rect = crop_data[0]
        rows, cols = rect[:, 0], rect[:, 1]
        crop_region = {
            "x0": max(0, int(np.min(cols))),
            "y0": max(0, int(np.min(rows))),
            "x1": min(img_w, int(np.max(cols))),
            "y1": min(img_h, int(np.max(rows))),
        }

    # ── OCR region ───────────────────────────────────────────────────────────
    ocr_region = None
    ocr_data = viewer.layers["ocr_region"].data
    if len(ocr_data) > 0:
        if len(ocr_data) > 1:
            logging.warning("Multiple OCR rectangles drawn — using the first one.")
        rect = ocr_data[0]
        rows, cols = rect[:, 0], rect[:, 1]
        ocr_region = {
            "x0": max(0, int(np.min(cols))),
            "y0": max(0, int(np.min(rows))),
            "x1": min(img_w, int(np.max(cols))),
            "y1": min(img_h, int(np.max(rows))),
        }

    # ── Zones — one polygon per zone_* layer ─────────────────────────────────
    zones = []
    for layer in viewer.layers:
        if not layer.name.startswith("zone_") or len(layer.data) == 0:
            continue
        name = layer.name[5:]  # strip "zone_" prefix
        zones.append({
            "name": name,
            "coordinates": layer.data[0].tolist(),
        })
        logging.info(f"Zone '{name}': {len(layer.data[0])} vertices")

    # ── Objects — one polygon per object_* layer ──────────────────────────────
    objects = []
    for layer in viewer.layers:
        if not layer.name.startswith("object_") or len(layer.data) == 0:
            continue
        name = layer.name[7:]  # strip "object_" prefix
        objects.append({
            "name": name,
            "coordinates": layer.data[0].tolist(),
        })
        logging.info(f"Object '{name}': {len(layer.data[0])} vertices")

    cfg = {
        "fps": fps,
        "zones": zones,
        "objects": objects,
        "crop_region": crop_region,
        "ocr_region": ocr_region,
        "image_width": img_w,
        "image_height": img_h,
    }
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cfg_path, "w") as fh:
        json.dump(cfg, fh, indent=4)
    logging.info(f"ROI config saved → {cfg_path.name}")
    print(f"\nConfig saved → {cfg_path}\n")
