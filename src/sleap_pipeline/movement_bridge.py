"""Bridge between sleap-pipeline numpy arrays and the movement library.

All functions degrade gracefully when movement is not installed:
  - tracks_to_movement_ds returns None
  - apply_movement_filtering returns None
  - movement_ds_to_tracks returns None
  - extract_kinematics returns empty dict

Install movement: pip install "sleap-pipeline[analysis]"
"""
from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import xarray as xr

logger = logging.getLogger(__name__)

try:
    import movement  # noqa: F401
    MOVEMENT_AVAILABLE = True
except ImportError:
    MOVEMENT_AVAILABLE = False


def tracks_to_movement_ds(
    tracks: np.ndarray,
    node_names: list[str],
    fps: float,
    confidence: np.ndarray | None = None,
    track_names: list[str] | None = None,
) -> "xr.Dataset | None":
    """Convert (frames, animals, nodes, 2) numpy array to movement Dataset.

    Parameters
    ----------
    tracks : ndarray, shape (F, T, N, 2)  float32, NaN for missing
    node_names : list of N keypoint names
    fps : frames per second
    confidence : optional ndarray shape (F, T, N) with SLEAP keypoint scores
    track_names : optional list of T animal identifiers

    Returns
    -------
    xr.Dataset or None if movement not installed.
    """
    if not MOVEMENT_AVAILABLE:
        logger.debug("movement not installed — bridge returning None")
        return None

    import xarray as xr  # noqa: F401
    from movement.io.load_poses import from_numpy

    F, T, N, _ = tracks.shape
    names = track_names or [f"individual_{i}" for i in range(T)]

    # movement expects shape (frames, space, keypoints, individuals)
    # our shape: (F, T, N, 2) → need (F, 2, N, T)
    position = np.transpose(tracks, (0, 3, 2, 1))  # (F, 2, N, T)

    conf_arr = None
    if confidence is not None:
        # confidence shape (F, T, N) → (F, N, T)
        conf_arr = np.transpose(confidence, (0, 2, 1))

    try:
        ds = from_numpy(
            position_array=position,
            confidence_array=conf_arr,
            individual_names=names,
            keypoint_names=node_names,
            fps=fps,
            source_software="SLEAP",
        )
        return ds
    except Exception as exc:
        logger.warning(f"movement.from_numpy failed: {exc}")
        return None


def apply_movement_filtering(
    ds: "xr.Dataset | None",
    cfg: dict,
) -> "xr.Dataset | None":
    """Apply confidence threshold + smoothing filter + interpolation to a movement Dataset.

    Parameters
    ----------
    ds : movement Dataset (from tracks_to_movement_ds), or None
    cfg : pipeline config dict. Uses cfg['filtering'] section.

    Returns
    -------
    Filtered xr.Dataset, or None if ds is None / movement not available.
    """
    if ds is None or not MOVEMENT_AVAILABLE:
        return ds

    from movement.filtering import (
        filter_by_confidence,
        interpolate_over_time,
        rolling_filter,
        savgol_filter,
    )

    filt_cfg = cfg.get("filtering", {})
    method = filt_cfg.get("method", "median")
    window_sec = float(filt_cfg.get("window_sec", 0.1))
    conf_thresh = float(filt_cfg.get("confidence_threshold", 0.0))
    max_gap = int(filt_cfg.get("max_interp_gap_frames", 0))
    if max_gap == 0:
        max_gap = int(cfg.get("interpolation", {}).get("max_interp_frames", 15))

    try:
        fps = float(ds.attrs.get("fps", 25.0))
        window_frames = max(3, int(window_sec * fps))
        if window_frames % 2 == 0:
            window_frames += 1  # savgol requires odd window

        position = ds["position"].copy()

        # 1. Confidence filter
        if conf_thresh > 0.0 and "confidence" in ds:
            position = filter_by_confidence(position, ds["confidence"], threshold=conf_thresh)

        # 2. Smoothing
        if method == "median":
            position = rolling_filter(position, window=window_frames, statistic="median")
        elif method == "savgol":
            position = savgol_filter(position, window=window_frames, polyorder=2)
        # method == "none" → skip

        # 3. Interpolation
        if max_gap > 0:
            position = interpolate_over_time(position, method="linear", max_gap=max_gap)

        result = ds.copy()
        result["position"] = position
        return result
    except Exception as exc:
        logger.warning(f"movement filtering failed: {exc}. Returning unfiltered.")
        return ds


def movement_ds_to_tracks(ds: "xr.Dataset | None") -> np.ndarray | None:
    """Convert movement Dataset back to (F, T, N, 2) numpy array.

    Returns None if ds is None.
    """
    if ds is None:
        return None
    try:
        # movement position: (frames, space, keypoints, individuals) → (F, 2, N, T)
        pos = ds["position"].values  # (F, 2, N, T)
        return np.transpose(pos, (0, 3, 2, 1)).astype(np.float32)  # (F, T, N, 2)
    except Exception as exc:
        logger.warning(f"movement_ds_to_tracks failed: {exc}")
        return None


def extract_kinematics(ds: "xr.Dataset | None") -> dict:
    """Extract speed and acceleration arrays from a movement Dataset.

    Returns dict with keys:
      'speed'        : ndarray (F, T) — pixel/s per animal
      'acceleration' : ndarray (F, T) — pixel/s² per animal
      'displacement' : ndarray (F, T) — frame-to-frame displacement px

    All arrays are (frames, individuals). Returns empty dict on failure.
    """
    if ds is None or not MOVEMENT_AVAILABLE:
        return {}

    try:
        from movement.kinematics import (
            compute_speed,
            compute_acceleration,
            compute_displacement,
        )
        # movement kinematics operate on the 'position' DataArray
        # results are (frames, keypoints, individuals) — we aggregate over keypoints
        speed_da = compute_speed(ds["position"])       # (frames, keypoints, individuals)
        accel_da = compute_acceleration(ds["position"])
        disp_da = compute_displacement(ds["position"])

        def _agg(da):
            """Mean over keypoints → (frames, individuals)."""
            if "space" in da.dims:
                da = (da ** 2).sum(dim="space", skipna=False) ** 0.5
            return da.mean(dim="keypoints").transpose("time", "individuals").values

        return {
            "speed": _agg(speed_da),
            "acceleration": _agg(accel_da),
            "displacement": _agg(disp_da),
        }
    except Exception as exc:
        logger.debug(f"extract_kinematics failed: {exc}")
        return {}
