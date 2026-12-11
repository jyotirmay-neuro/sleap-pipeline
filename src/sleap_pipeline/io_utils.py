"""SLEAP SLP, HDF5, and CSV I/O utilities.

Primary format: SLEAP ``.slp`` files (via sleap-io).
HDF5 is supported as an optional export for external tools.
"""

import inspect
import logging
import traceback
from pathlib import Path
from typing import List, Optional, Tuple

import h5py
import numpy as np
import pandas as pd
import sleap_io

from sleap_pipeline.coord_transform import CoordTransform


# ── SLEAP .slp helpers (primary format) ────────────────────────────────────


def load_slp(slp_path: Path, open_videos: bool = False) -> sleap_io.Labels:
    """Load a ``.slp`` file and return a sleap-io Labels object."""
    labels = sleap_io.load_slp(str(slp_path), open_videos=open_videos)
    logging.info(
        f"Loaded SLP <- {slp_path.name} "
        f"({len(labels.labeled_frames)} frames, "
        f"{len(labels.tracks)} tracks)")
    return labels


def save_slp(labels: sleap_io.Labels, path: Path) -> Path:
    """Save a sleap-io Labels object to ``.slp``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    labels.save(str(path))
    logging.info(
        f"Saved SLP -> {path.name} "
        f"({len(labels.labeled_frames)} frames, "
        f"{len(labels.tracks)} tracks)")
    return path


def labels_to_numpy(labels: sleap_io.Labels) -> Tuple[np.ndarray, List[str]]:
    """Extract a (frames, tracks, nodes, 2) array and node names from Labels.

    Returns
    -------
    tracks : ndarray, shape (n_frames, n_tracks, n_nodes, 2)
    node_names : list of str
    """
    raw = labels.numpy()
    frame_count = labels.provenance.get("sleap_pipeline_frame_count")
    if frame_count is not None:
        frame_count = int(frame_count)
        if frame_count < 1:
            raise ValueError(f"Invalid stored frame count {frame_count}")
        if any(lf.frame_idx >= frame_count for lf in labels):
            raise ValueError("Labeled frame exceeds the stored track timeline")
        if raw.shape[0] < frame_count:
            padding = np.full((frame_count - raw.shape[0],) + raw.shape[1:],
                              np.nan, dtype=raw.dtype)
            raw = np.concatenate([raw, padding], axis=0)
        else:
            raw = raw[:frame_count]
    if raw.ndim != 4:
        raise ValueError(f"Unexpected Labels.numpy() shape: {raw.shape}")
    node_names = [n.name for n in labels.skeletons[0].nodes]
    n_skel = len(node_names)
    # Fix axis order if needed
    if raw.shape[2] != n_skel and raw.shape[1] == n_skel:
        logging.warning("Labels numpy: swapped axes; correcting.")
        raw = np.moveaxis(raw, 1, 2)
    return raw, node_names


def numpy_to_labels(
    tracks: np.ndarray,
    node_names: List[str],
    video_path: Optional[Path] = None,
    track_names: Optional[List[str]] = None,
    skeleton: Optional[sleap_io.Skeleton] = None,
    fps: float = 30.0,
    provenance: Optional[dict] = None,
) -> sleap_io.Labels:
    """Build a sleap-io Labels object from a numpy tracks array.

    Parameters
    ----------
    tracks : ndarray, shape (n_frames, n_tracks, n_nodes, 2)
    node_names : list of str
    video_path : Path, optional
    track_names : list of str, optional
    skeleton : sleap_io.Skeleton, optional
        Reuse an existing skeleton instead of creating a new one.
    fps : float
    provenance : dict, optional
        Metadata to store in Labels.provenance.

    Returns
    -------
    sleap_io.Labels
    """
    n_frames, n_tracks, n_nodes, _ = tracks.shape

    if skeleton is None:
        node_objs = [sleap_io.Node(name=n) for n in node_names]
        skeleton = sleap_io.Skeleton(nodes=node_objs)
    skel_nodes = list(skeleton.nodes)

    if track_names is None:
        from sleap_pipeline.body import animal_names
        track_names = animal_names(n_tracks)
    slp_tracks = [sleap_io.Track(name=nm) for nm in track_names]

    vf = str(video_path) if video_path else "unknown.mp4"
    video = sleap_io.Video(filename=vf)

    _build_instance = _make_instance_builder(skeleton, skel_nodes, slp_tracks)

    lframes = []
    for f in range(n_frames):
        instances = []
        for t in range(n_tracks):
            fd = tracks[f, t]
            if np.all(np.isnan(fd[:, 0])):
                continue
            inst = _build_instance(fd, t)
            if inst is not None:
                instances.append(inst)
        if instances:
            lframes.append(sleap_io.LabeledFrame(
                video=video, frame_idx=f, instances=instances))

    labels = sleap_io.Labels(
        labeled_frames=lframes,
        skeletons=[skeleton],
        videos=[video],
        tracks=slp_tracks,
        provenance={**(provenance or {}), "sleap_pipeline_frame_count": n_frames},
    )
    return labels


def pad_tracks_array(tracks: np.ndarray, max_animals: int) -> np.ndarray:
    """Pad the tracks axis to *max_animals* with NaN if smaller."""
    F, T, N, D = tracks.shape
    if T >= max_animals:
        return tracks
    pad = np.full((F, max_animals - T, N, D), np.nan, dtype=tracks.dtype)
    return np.concatenate([tracks, pad], axis=1)


# ── HDF5 helpers (optional export) ─────────────────────────────────────────


def save_hdf5(output_dir: Path, tracks: np.ndarray, node_names: List[str],
              fps: float, vid_id: str, frame_map, transform: CoordTransform,
              merged_video, filename: str = "processed_tracks.h5") -> Path:
    """Save processed tracks and metadata to an HDF5 file (optional export)."""
    p = output_dir / "data" / filename
    (output_dir / "data").mkdir(parents=True, exist_ok=True)
    with h5py.File(p, "w") as fh:
        fh.create_dataset("tracks", data=tracks,
                          compression="gzip", compression_opts=4)
        fh.create_dataset("node_names",
                          data=np.array(node_names, dtype="S"))
        fh.attrs["fps"] = fps
        fh.attrs["vid_id"] = vid_id
        fh.attrs["n_tracks"] = tracks.shape[1]
        fh.attrs["n_frames"] = tracks.shape[0]
        fh.attrs["n_nodes"] = tracks.shape[2]
        fh.attrs["crop_x0"] = transform.crop_x0
        fh.attrs["crop_y0"] = transform.crop_y0
        fh.attrs["crop_x1"] = transform.crop_x1
        fh.attrs["crop_y1"] = transform.crop_y1
        fh.attrs["no_crop"] = transform.no_crop
        if merged_video:
            fh.attrs["merged_video_path"] = str(merged_video)
        if frame_map:
            fh.create_dataset(
                "frame_map/video_path",
                data=np.array([m["video_path"] for m in frame_map], dtype="S"))
            fh.create_dataset(
                "frame_map/frame_idx",
                data=np.array([m["frame_idx"] for m in frame_map], dtype=np.int32))
            fh.create_dataset(
                "frame_map/chunk_idx",
                data=np.array([m["chunk_idx"] for m in frame_map], dtype=np.int32))
    logging.info(f"Saved HDF5 -> {p.name}")
    return p


def export_hdf5_from_slp(slp_path: Path, output_dir: Path,
                         fps: float = 30.0,
                         filename: str = "exported_tracks.h5") -> Path:
    """Load a .slp file and export its tracks as HDF5 (convenience wrapper)."""
    labels = load_slp(slp_path)
    tracks, node_names = labels_to_numpy(labels)
    p = output_dir / "data" / filename
    (output_dir / "data").mkdir(parents=True, exist_ok=True)
    with h5py.File(p, "w") as fh:
        fh.create_dataset("tracks", data=tracks,
                          compression="gzip", compression_opts=4)
        fh.create_dataset("node_names",
                          data=np.array(node_names, dtype="S"))
        fh.attrs["fps"] = fps
        fh.attrs["n_tracks"] = tracks.shape[1]
        fh.attrs["n_frames"] = tracks.shape[0]
        fh.attrs["n_nodes"] = tracks.shape[2]
    logging.info(f"Exported HDF5 from SLP -> {p.name}")
    return p


def save_csvs(output_dir: Path, perframe_df, rolling_df, cumulative_df,
              summary_df, interanimal_df, zone_trans_df,
              suffix: str = "") -> None:
    """Save all metric DataFrames as CSV files."""
    dd = output_dir / "data"
    dd.mkdir(parents=True, exist_ok=True)
    for df, nm in [
        (perframe_df, "metrics_perframe"),
        (rolling_df, "metrics_rolling"),
        (cumulative_df, "metrics_cumulative"),
        (summary_df, "session_summary"),
        (interanimal_df, "interanimal_metrics"),
        (zone_trans_df, "zone_transitions"),
    ]:
        if df is not None and not df.empty:
            df.to_csv(dd / f"{nm}{suffix}.csv", index=False)
            logging.info(f"Saved CSV -> {nm}{suffix}.csv")


# Columns whose values are categorical labels, where the literal string
# "None" is a meaningful sentinel ("in no defined zone") rather than missing
# data. ``pd.read_csv`` lists "None" among its default NA strings, so a plain
# read silently turns every one of these into NaN and breaks any downstream
# ``== "None"`` comparison.
_LABEL_COLUMNS = ("zone", "from_zone", "to_zone", "starting_zone")


def read_metrics_csv(path: Path, **kwargs) -> "pd.DataFrame":
    """Read a metric CSV, restoring label sentinels lost to NA coercion.

    Always use this instead of ``pd.read_csv`` for pipeline metric CSVs.
    """
    df = pd.read_csv(path, **kwargs)
    for col in _LABEL_COLUMNS:
        if col in df.columns:
            df[col] = df[col].astype(object).where(df[col].notna(), "None")
    return df


def load_hdf5_metadata(h5_path: Path) -> dict:
    """Read metadata (attributes + node names) from a saved HDF5 file."""
    out: dict = {}
    with h5py.File(h5_path, "r") as fh:
        for k in fh.attrs:
            out[k] = fh.attrs[k]
        raw = fh["node_names"][:]
        out["node_names"] = [
            n.decode() if isinstance(n, bytes) else n for n in raw
        ]
    return out


def load_hdf5_tracks(h5_path: Path) -> Tuple[np.ndarray, dict]:
    """Load tracks array and metadata from HDF5."""
    meta = load_hdf5_metadata(h5_path)
    with h5py.File(h5_path, "r") as fh:
        tracks = fh["tracks"][:]
    return tracks, meta


def load_slp_to_array(slp_path: Path, node_names_ref=None,
                      max_animals: int = 6,
                      return_confidence: bool = False,
                      ) -> Tuple:
    """Load a SLEAP ``.slp`` file and return a numpy array, node names, and Labels.

    Parameters
    ----------
    slp_path : Path
        Path to the ``.slp`` file.
    node_names_ref : list of str, optional
        Canonical node name ordering. When given, output is aligned to this list.
    max_animals : int
        Pad the track axis to this length with NaN.
    return_confidence : bool
        If True, return a 4-tuple that includes a per-keypoint confidence array
        of shape (frames, animals, nodes). Values are NaN where keypoints are
        absent or scores are unavailable.

    Returns
    -------
    tracks : ndarray, shape (n_frames, max_animals, n_nodes, 2)
    node_names : list of str
    labels : sleap_io.Labels
        The original Labels object (preserves Instance metadata).
    confidence : ndarray, shape (n_frames, max_animals, n_nodes) — only when
        return_confidence=True.  NaN where keypoint score is unavailable.
    """
    labels = sleap_io.load_slp(str(slp_path))
    raw, _ = labels_to_numpy(labels)
    if raw.ndim != 4:
        raise ValueError(f"Unexpected shape {raw.shape}")
    node_names: List[str] = [n.name for n in labels.skeletons[0].nodes]
    n_skel = len(node_names)
    if raw.shape[2] != n_skel:
        if raw.shape[1] == n_skel:
            logging.warning(f"{slp_path.name}: swapped axes; correcting.")
            raw = np.moveaxis(raw, 1, 2)
        else:
            raise ValueError(
                f"{slp_path.name}: shape {raw.shape} vs skeleton {n_skel}")
    F, T, N, D = raw.shape
    if F == 0:
        raise ValueError(f"{slp_path.name}: no frames.")
    if T == 0:
        raise ValueError(f"{slp_path.name}: no tracks.")

    # Build node-name index for the canonical ordering (used in confidence extraction)
    canonical_node_names = node_names  # will be updated if node_names_ref given

    if node_names_ref is not None and node_names_ref != node_names:
        tgt = len(node_names_ref)
        aligned = np.full((F, T, tgt, D), np.nan, dtype=raw.dtype)
        for li, nm in enumerate(node_names):
            if nm in node_names_ref:
                aligned[:, :, node_names_ref.index(nm), :] = raw[:, :, li, :]
        raw = aligned
        canonical_node_names = node_names_ref
        node_names = node_names_ref

    if T < max_animals:
        pad = np.full((F, max_animals - T, raw.shape[2], D), np.nan,
                       dtype=raw.dtype)
        raw = np.concatenate([raw, pad], axis=1)

    if not return_confidence:
        return raw, node_names, labels

    # Build per-keypoint confidence array (F, max_animals, n_nodes)
    n_nodes_out = raw.shape[2]
    confidence = np.full((F, max_animals, n_nodes_out), np.nan, dtype=np.float32)

    # Build a map from track object → column index
    track_to_idx: dict = {}
    for tidx, track in enumerate(labels.tracks):
        track_to_idx[id(track)] = tidx

    for lf in labels:
        fi = lf.frame_idx
        if fi >= F:
            continue
        for inst in lf:
            # Determine track index
            if hasattr(inst, "track") and inst.track is not None:
                tid = track_to_idx.get(id(inst.track), None)
            else:
                tid = None
            if tid is None or tid >= max_animals:
                continue
            # Extract per-point scores
            for ni, node_obj in enumerate(labels.skeletons[0].nodes):
                node_name = node_obj.name if hasattr(node_obj, "name") else str(node_obj)
                if node_name not in canonical_node_names:
                    continue
                nidx = canonical_node_names.index(node_name)
                if nidx >= n_nodes_out:
                    continue
                try:
                    pt = inst[node_obj]
                    if pt is not None and hasattr(pt, "score") and pt.score is not None:
                        confidence[fi, tid, nidx] = float(pt.score)
                except Exception:
                    pass

    return raw, node_names, labels, confidence


def export_sleap_slp(output_dir: Path, tracks: np.ndarray,
                     node_names: List[str], merged_video,
                     filename: str = "merged_tracks.predictions.slp",
                     skeleton: Optional[sleap_io.Skeleton] = None,
                     track_names: Optional[List[str]] = None,
                     provenance: Optional[dict] = None) -> Path:
    """Write a SLEAP-compatible ``.slp`` file from a processed tracks array.

    Handles multiple sleap_io API versions via probe-and-fallback.

    Returns
    -------
    Path
        Path to the saved .slp file.
    """
    slp_path = output_dir / filename
    try:
        vf = (str(merged_video) if merged_video and Path(merged_video).exists()
              else str(output_dir / "videos" / "merged_video.mp4"))
        if not (merged_video and Path(merged_video).exists()):
            logging.warning(
                "merged_video.mp4 not found; .slp will need manual re-linking.")

        labels = numpy_to_labels(
            tracks, node_names,
            video_path=Path(vf),
            track_names=track_names,
            skeleton=skeleton,
            provenance=provenance or {},
        )
        save_slp(labels, slp_path)
        return slp_path

    except Exception as exc:
        logging.error(f"SLP export FAILED: {exc}\n{traceback.format_exc()}")
        raise


def _make_instance_builder(skeleton, skel_nodes, slp_tracks):
    """Return a callable that builds PredictedInstance using whatever API is available."""
    n_nodes = len(skel_nodes)
    dummy = np.zeros((n_nodes, 2), dtype=np.float32)
    scores = np.ones(n_nodes, dtype=np.float32)

    try:
        pi_params = list(
            inspect.signature(sleap_io.PredictedInstance).parameters.keys())
    except Exception:
        pi_params = []
    logging.debug(f"SLP export probe -- PredictedInstance params: {pi_params}")

    pts_kw = next((p for p in pi_params
                   if p in ("points", "numpy", "points_array")), "points")
    sc_kw = next((p for p in pi_params
                  if p in ("score", "tracking_score")), "score")
    tr_kw = next((p for p in pi_params if p in ("track",)), "track")

    def _make_points_3col(fd: np.ndarray) -> np.ndarray:
        """(n, 3) array of x, y, visibility.

        Missing coordinates stay NaN rather than being zeroed. The visibility
        column alone is not enough: some sleap-io versions drop the flag on
        save, and ``Labels.numpy()`` then reports the stored coordinate — so a
        zeroed missing node reads back as a real detection at the frame origin.
        NaN survives that round trip and is what every consumer already treats
        as "not present".
        """
        pts = np.full((len(fd), 3), np.nan, dtype=np.float32)
        valid = ~np.isnan(fd[:, 0])
        pts[valid, 0] = fd[valid, 0].astype(np.float32)
        pts[valid, 1] = fd[valid, 1].astype(np.float32)
        pts[valid, 2] = 1.0
        pts[~valid, 2] = 0.0
        return pts

    # Approach 1: (n,3) with visibility column
    try:
        probe = _make_points_3col(np.vstack([
            [[1.0, 1.0]],
            np.full((max(0, n_nodes - 1), 2), np.nan),
        ]))
        sleap_io.PredictedInstance(**{
            "skeleton": skeleton, pts_kw: probe,
            sc_kw: 1.0, tr_kw: slp_tracks[0],
        })
        logging.info(f"SLP export: PredictedInstance({pts_kw}=(n,3)) [approach 1]")

        def _direct_vis(fd, t):
            return sleap_io.PredictedInstance(**{
                "skeleton": skeleton,
                pts_kw: _make_points_3col(fd),
                sc_kw: 1.0, tr_kw: slp_tracks[t],
            })
        return _direct_vis
    except Exception:
        pass

    # Approach 1b: (n,2) NaN passthrough
    try:
        nan_dummy = np.full((n_nodes, 2), np.nan, dtype=np.float32)
        nan_dummy[0] = [1.0, 1.0]
        sleap_io.PredictedInstance(**{
            "skeleton": skeleton, pts_kw: nan_dummy,
            sc_kw: 1.0, tr_kw: slp_tracks[0],
        })

        def _direct_nan(fd, t):
            return sleap_io.PredictedInstance(**{
                "skeleton": skeleton,
                pts_kw: fd.astype(np.float32),
                sc_kw: 1.0, tr_kw: slp_tracks[t],
            })
        return _direct_nan
    except Exception:
        pass

    # Approach 1c: NaN->0 fallback
    try:
        sleap_io.PredictedInstance(**{
            "skeleton": skeleton, pts_kw: dummy,
            sc_kw: 1.0, tr_kw: slp_tracks[0],
        })

        def _direct_zero(fd, t):
            return sleap_io.PredictedInstance(**{
                "skeleton": skeleton,
                pts_kw: np.nan_to_num(fd, nan=0.0).astype(np.float32),
                sc_kw: 1.0, tr_kw: slp_tracks[t],
            })
        return _direct_zero
    except Exception:
        pass

    # Approach 2: from_numpy keyword
    try:
        fn_params = list(
            inspect.signature(
                sleap_io.PredictedInstance.from_numpy).parameters.keys())
        pts_kw2 = next((p for p in fn_params
                        if p in ("points", "points_array", "numpy")), None)
        sc_kw2 = next((p for p in fn_params
                       if p in ("score", "tracking_score")), "score")
        if pts_kw2:
            sleap_io.PredictedInstance.from_numpy(**{
                pts_kw2: dummy, "point_scores": scores,
                sc_kw2: 1.0, "skeleton": skeleton, "track": slp_tracks[0],
            })

            def _fn_kw(fd, t):
                fd_c = np.nan_to_num(fd, nan=0.0).astype(np.float32)
                pt_sc = np.where(np.isnan(fd[:, 0]), 0.0, 1.0).astype(np.float32)
                return sleap_io.PredictedInstance.from_numpy(**{
                    pts_kw2: fd_c, "point_scores": pt_sc,
                    sc_kw2: 1.0, "skeleton": skeleton, "track": slp_tracks[t],
                })
            return _fn_kw
    except Exception:
        pass

    # Approach 3: from_numpy positional
    try:
        sleap_io.PredictedInstance.from_numpy(
            dummy, scores, 1.0, skeleton, slp_tracks[0])

        def _fn_pos(fd, t):
            fd_c = np.nan_to_num(fd, nan=0.0).astype(np.float32)
            pt_sc = np.where(np.isnan(fd[:, 0]), 0.0, 1.0).astype(np.float32)
            return sleap_io.PredictedInstance.from_numpy(
                fd_c, pt_sc, 1.0, skeleton, slp_tracks[t])
        return _fn_pos
    except Exception:
        pass

    # Approach 4: {Node: Point} dict
    _PointCls = None
    for _getter in [
        lambda: sleap_io.Point,
        lambda: sleap_io.PredictedPoint,
        lambda: getattr(
            __import__("sleap_io.model.instances", fromlist=["Point"]),
            "Point"),
        lambda: getattr(
            __import__("sleap_io.model.instances", fromlist=["PredictedPoint"]),
            "PredictedPoint"),
    ]:
        try:
            cls = _getter()
            cls(x=0.0, y=0.0)
            _PointCls = cls
            break
        except Exception:
            pass

    if _PointCls is not None:
        try:
            def _dict_pt(fd, t):
                pts = {}
                for ni, node_obj in enumerate(skel_nodes):
                    x, y = float(fd[ni, 0]), float(fd[ni, 1])
                    missing = np.isnan(x) or np.isnan(y)
                    try:
                        pts[node_obj] = _PointCls(
                            x=0.0 if missing else x,
                            y=0.0 if missing else y,
                            visible=not missing)
                    except TypeError:
                        pts[node_obj] = _PointCls(
                            x=0.0 if missing else x,
                            y=0.0 if missing else y)
                return sleap_io.PredictedInstance(
                    skeleton=skeleton, points=pts,
                    track=slp_tracks[t], score=1.0)
            _dict_pt(dummy, 0)
            return _dict_pt
        except Exception:
            pass

    raise RuntimeError(
        "Cannot construct sleap_io.PredictedInstance with any known API.\n"
        f"PredictedInstance constructor params: {pi_params}")


# ── DIPLOMAT CSV ──────────────────────────────────────────────────────────────

def load_diplomat_csv(
    csv_path: Path,
    likelihood_threshold: float = 0.1,
) -> Tuple[np.ndarray, List[str], List[str]]:
    """Load a DIPLOMAT tracking CSV into a tracks array.

    DIPLOMAT writes a three-level column header of
    ``(body, body_part, x|y|likelihood)``, one row per frame, and names its
    bodies ``Body1..BodyN``.

    Its own writer calls ``to_csv(index=False)``, but files produced by other
    tools may carry a frame-index column. Reading an index-less file with
    ``index_col=0`` silently eats the first data column and shifts every
    remaining one; reading an indexed file without it invents an extra track
    and body part out of the index header. Tell them apart by the bottom level
    of the first column: real data columns end in x, y or likelihood.

    Parameters
    ----------
    csv_path : Path
    likelihood_threshold : float
        Points at or below this likelihood become NaN.

    Returns
    -------
    tracks : ndarray, shape (n_frames, n_tracks, n_nodes, 2), NaN where missing
    node_names : list of str
    track_names : list of str
    """
    df = pd.read_csv(csv_path, header=[0, 1, 2])
    if str(df.columns[0][2]).strip().lower() not in ("x", "y", "likelihood"):
        df = pd.read_csv(csv_path, header=[0, 1, 2], index_col=0)

    track_names = list(dict.fromkeys(c[0] for c in df.columns))
    node_names = list(dict.fromkeys(c[1] for c in df.columns))

    tracks = np.full(
        (len(df), len(track_names), len(node_names), 2), np.nan, dtype=np.float32)

    for ti, track in enumerate(track_names):
        for ni, node in enumerate(node_names):
            if (track, node, "x") not in df.columns:
                continue
            tracks[:, ti, ni, 0] = df[(track, node, "x")].values
            tracks[:, ti, ni, 1] = df[(track, node, "y")].values
            if (track, node, "likelihood") in df.columns:
                lh = pd.to_numeric(df[(track, node, "likelihood")], errors="coerce").values
                # NaN compares False either way; a point with no likelihood is
                # not a detection, so test for "above", not "at or below".
                weak = ~(lh > likelihood_threshold)
                tracks[weak, ti, ni, :] = np.nan

    logging.info(
        f"Loaded DIPLOMAT CSV {csv_path.name}: {tracks.shape[0]} frames, "
        f"{len(track_names)} tracks, nodes={node_names}")
    return tracks, node_names, track_names
