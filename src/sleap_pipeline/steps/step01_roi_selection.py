"""Step 1: Interactive ROI selection via napari.

Opens the first frame of the first video chunk and lets the user draw:
  - Zone polygons (arena regions)
  - Object ellipses (objects of interest)
  - A single crop-region rectangle

Saves results to ``analysis_config.json`` in the output directory.
"""

import json
import logging
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np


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
        When provided, zone/object naming is constrained to these lists.
    pipeline_cfg : dict, optional
        Full pipeline config.  Used to determine whether timestamp OCR is
        enabled so the GUI can show the appropriate instructions.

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

    canonical_zones = (canonical or {}).get("zones", [])
    canonical_objects = (canonical or {}).get("objects", [])
    ocr_enabled = (pipeline_cfg or {}).get(
        "timestamp_validation", {}).get("enabled", True)

    viewer = napari.Viewer(title=f"Mark ROIs: {vid_id or video_path.stem}")
    viewer.add_image(frame, name="video_frame")

    zones_layer = viewer.add_shapes(
        name="Zones", shape_type="polygon",
        edge_color="blue", face_color=[0, 0, 1, 0.1])
    objects_layer = viewer.add_shapes(
        name="Objects", shape_type="ellipse",
        edge_color="red", face_color=[1, 0, 0, 0.1])
    crop_layer = viewer.add_shapes(
        name="Crop Region", shape_type="rectangle",
        edge_color="green", face_color=[0, 1, 0, 0.05],
        edge_width=3)
    ocr_layer = viewer.add_shapes(
        name="OCR Region", shape_type="rectangle",
        edge_color="yellow", face_color=[1, 1, 0, 0.05],
        edge_width=2)

    print(f"\n>>> ACTION REQUIRED: {vid_id or video_path.stem} <<<")
    if canonical_zones:
        print(f"  Canonical zones: {canonical_zones}")
    if canonical_objects:
        print(f"  Canonical objects: {canonical_objects}")
    print("1. In 'Zones' layer, draw polygons for arena zones.")
    print("2. In 'Objects' layer, draw ellipses for objects of interest.")
    print("3. In 'Crop Region' layer, draw ONE rectangle for the crop area.")
    if ocr_enabled:
        print("4. In 'OCR Region' layer, draw ONE rectangle around the "
              "timestamp text (required — timestamp OCR is enabled).")
        print("5. Close napari when done.\n")
    else:
        print("4. 'OCR Region' layer is optional (timestamp OCR is disabled).")
        print("5. Close napari when done.\n")

    napari.run()

    if ocr_enabled and len(ocr_layer.data) == 0:
        raise RuntimeError(
            "Timestamp OCR is enabled but no OCR region was drawn.\n"
            "  Re-run Step 1 and draw a rectangle in the 'OCR Region' layer\n"
            "  around the timestamp text area, OR disable OCR in the config:\n"
            "    timestamp_validation:\n"
            "      enabled: false")

    _save_config(cfg_path, zones_layer.data, objects_layer.data,
                 crop_layer.data, ocr_layer.data, fps, img_w, img_h,
                 canonical_zones=canonical_zones,
                 canonical_objects=canonical_objects)
    return cfg_path


def load_config(config_path: Path) -> dict:
    """Load and return the analysis config dict."""
    with open(config_path) as fh:
        return json.load(fh)


# ── Internal helpers ────────────────────────────────────────────────────────

def _read_first_frame(video_path: Path):
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or np.isnan(fps) or fps <= 0:
        fps = 30.0
    ret, frame = cap.read()
    cap.release()
    if not ret:
        raise RuntimeError(f"Could not read video: {video_path}")
    return fps, cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def _prompt_name(label: str, canonical: List[str]) -> str:
    """Prompt user for a name, enforcing canonical list when provided."""
    if not canonical:
        return input(f"  Name for {label}: ").strip()

    print(f"  Name for {label}:")
    for idx, opt in enumerate(canonical, 1):
        print(f"    {idx}. {opt}")
    print("    0. Enter custom name")
    while True:
        raw = input(f"  Choice [0-{len(canonical)}]: ").strip()
        if raw.isdigit():
            choice = int(raw)
            if choice == 0:
                custom = input("  Custom name: ").strip()
                if custom:
                    logging.warning(
                        f"'{custom}' not in canonical list {canonical}. "
                        "Added as-is; consider adding to experiment.yaml.")
                    return custom
            elif 1 <= choice <= len(canonical):
                return canonical[choice - 1]
        print(f"  Invalid — enter 0..{len(canonical)}.")


def _save_config(cfg_path, zone_data, obj_data, crop_data, ocr_data, fps,
                 img_w, img_h, canonical_zones: List[str] = None,
                 canonical_objects: List[str] = None):
    canonical_zones = canonical_zones or []
    canonical_objects = canonical_objects or []

    print("\n--- Naming ROIs ---")
    zones = []
    for i, z in enumerate(zone_data):
        name = _prompt_name(f"Zone {i + 1}", canonical_zones)
        zones.append({"name": name, "coordinates": z.tolist()})

    objects = []
    for i, o in enumerate(obj_data):
        name = _prompt_name(f"Object {i + 1}", canonical_objects)
        objects.append({"name": name, "coordinates": o.tolist()})

    crop_region = None
    if len(crop_data) >= 1:
        if len(crop_data) > 1:
            logging.warning("Multiple crop rectangles drawn; using the first one.")
        rect = crop_data[0]  # shape (4, 2) — four corners in (row, col) order
        rows, cols = rect[:, 0], rect[:, 1]
        crop_region = {
            "x0": max(0, int(np.min(cols))),
            "y0": max(0, int(np.min(rows))),
            "x1": min(img_w, int(np.max(cols))),
            "y1": min(img_h, int(np.max(rows))),
        }

    ocr_region = None
    if len(ocr_data) >= 1:
        if len(ocr_data) > 1:
            logging.warning("Multiple OCR rectangles drawn; using the first one.")
        rect = ocr_data[0]  # shape (4, 2) — four corners in (row, col) order
        rows, cols = rect[:, 0], rect[:, 1]
        ocr_region = {
            "x0": max(0, int(np.min(cols))),
            "y0": max(0, int(np.min(rows))),
            "x1": min(img_w, int(np.max(cols))),
            "y1": min(img_h, int(np.max(rows))),
        }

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
    logging.info(f"ROI config saved -> {cfg_path.name}")
    print(f"Config saved -> {cfg_path}\n")
