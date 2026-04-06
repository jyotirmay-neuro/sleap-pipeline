"""Bridge between numpy tracks and SLEAP Labels for Step 9 corrections.

Handles the conversion of user corrections into proper SLEAP conventions:
- PredictedInstance -> Instance with from_predicted back-link
- SuggestionFrame for frames flagged for review
- Per-node visibility marking
"""

import logging
from pathlib import Path
from typing import List, Optional, Set, Tuple

import numpy as np
import sleap_io

from sleap_pipeline.io_utils import load_slp, save_slp, numpy_to_labels


def load_for_review(slp_path: Path) -> Tuple[
    np.ndarray, List[str], sleap_io.Labels
]:
    """Load a .slp file for review, returning tracks array and Labels.

    Returns
    -------
    tracks : ndarray, shape (n_frames, n_tracks, n_nodes, 2)
    node_names : list of str
    labels : sleap_io.Labels
    """
    labels = load_slp(slp_path)
    tracks = labels.numpy()
    if tracks.ndim != 4:
        raise ValueError(f"Unexpected shape from {slp_path.name}: {tracks.shape}")
    node_names = [n.name for n in labels.skeletons[0].nodes]
    # Fix axis order if needed
    if tracks.shape[2] != len(node_names) and tracks.shape[1] == len(node_names):
        tracks = np.moveaxis(tracks, 1, 2)
    return tracks, node_names, labels


def save_corrected(
    corrected_tracks: np.ndarray,
    original_labels: sleap_io.Labels,
    node_names: List[str],
    output_path: Path,
    corrected_frames: Optional[Set[int]] = None,
    suggestion_frames: Optional[List[int]] = None,
) -> Path:
    """Save corrected tracks as a .slp file with proper SLEAP conventions.

    - Frames where the user made edits get Instance objects (user-labeled)
      with from_predicted linking back to the original PredictedInstance.
    - Frames flagged for review are added to Labels.suggestions.
    - Unmodified frames keep their original PredictedInstance objects.

    Parameters
    ----------
    corrected_tracks : ndarray, shape (n_frames, n_tracks, n_nodes, 2)
    original_labels : sleap_io.Labels
        The original Labels loaded for review.
    node_names : list of str
    output_path : Path
    corrected_frames : set of int, optional
        Frame indices where user made corrections.
    suggestion_frames : list of int, optional
        Frame indices flagged for future review.

    Returns
    -------
    Path
    """
    corrected_frames = corrected_frames or set()
    suggestion_frames = suggestion_frames or []

    skeleton = original_labels.skeletons[0] if original_labels.skeletons else None
    video = original_labels.videos[0] if original_labels.videos else None

    if skeleton is None:
        node_objs = [sleap_io.Node(name=n) for n in node_names]
        skeleton = sleap_io.Skeleton(nodes=node_objs)
    if video is None:
        video = sleap_io.Video(filename="unknown.mp4")

    skel_nodes = list(skeleton.nodes)

    # Reuse or create tracks
    n_tracks = corrected_tracks.shape[1]
    if len(original_labels.tracks) >= n_tracks:
        slp_tracks = original_labels.tracks[:n_tracks]
    else:
        slp_tracks = list(original_labels.tracks)
        for t in range(len(slp_tracks), n_tracks):
            slp_tracks.append(sleap_io.Track(name=f"animal_{t}"))

    # Build instance constructor
    _build_inst = _make_instance_builder(skeleton, skel_nodes, slp_tracks)
    _build_user_inst = _make_user_instance_builder(
        skeleton, skel_nodes, slp_tracks)

    # Build original frame lookup for from_predicted linking
    orig_frame_map = {}
    for lf in original_labels.labeled_frames:
        orig_frame_map[lf.frame_idx] = lf

    n_frames = corrected_tracks.shape[0]
    lframes = []

    for f in range(n_frames):
        instances = []
        is_corrected = f in corrected_frames

        for t in range(n_tracks):
            fd = corrected_tracks[f, t]
            if np.all(np.isnan(fd[:, 0])):
                continue

            if is_corrected:
                # Find original predicted instance for from_predicted link
                orig_pred = _find_predicted_instance(
                    orig_frame_map.get(f), t, original_labels.tracks, slp_tracks)
                inst = _build_user_inst(fd, t, from_predicted=orig_pred)
            else:
                inst = _build_inst(fd, t)

            if inst is not None:
                instances.append(inst)

        if instances:
            lframes.append(sleap_io.LabeledFrame(
                video=video, frame_idx=f, instances=instances))

    # Build suggestions
    suggestions = []
    for sf in suggestion_frames:
        suggestions.append(sleap_io.SuggestionFrame(
            video=video, frame_idx=sf))

    labels = sleap_io.Labels(
        labeled_frames=lframes,
        skeletons=[skeleton],
        videos=[video],
        tracks=slp_tracks,
        suggestions=suggestions,
        provenance={
            "pipeline_step": "step08_visualization",
            "n_corrected_frames": len(corrected_frames),
            "n_suggestions": len(suggestion_frames),
        },
    )

    save_slp(labels, output_path)
    logging.info(
        f"Saved corrected SLP: {len(corrected_frames)} corrected frames, "
        f"{len(suggestion_frames)} suggestions")
    return output_path


def get_corrected_frame_set(
    original: np.ndarray, corrected: np.ndarray
) -> Set[int]:
    """Identify frames where tracks differ between original and corrected."""
    n_frames = original.shape[0]
    changed = set()
    for f in range(n_frames):
        orig_f = np.nan_to_num(original[f])
        corr_f = np.nan_to_num(corrected[f])
        if not np.array_equal(orig_f, corr_f):
            changed.add(f)
    return changed


def _find_predicted_instance(orig_lf, track_idx, orig_tracks, new_tracks):
    """Find the PredictedInstance for a track in the original frame."""
    if orig_lf is None:
        return None
    target_track = None
    if track_idx < len(orig_tracks):
        target_track = orig_tracks[track_idx]
    if target_track is None:
        return None
    for inst in orig_lf.instances:
        if (isinstance(inst, sleap_io.PredictedInstance)
                and inst.track is target_track):
            return inst
    return None


def _make_instance_builder(skeleton, skel_nodes, slp_tracks):
    """Return a callable that builds PredictedInstance (same as io_utils)."""
    from sleap_pipeline.io_utils import _make_instance_builder as _mib
    return _mib(skeleton, skel_nodes, slp_tracks)


def _make_user_instance_builder(skeleton, skel_nodes, slp_tracks):
    """Return a callable that builds user Instance objects (corrected data).

    User instances have from_predicted set when an original prediction exists.
    """
    n_nodes = len(skel_nodes)

    def _build(fd: np.ndarray, track_idx: int,
               from_predicted=None) -> Optional[sleap_io.Instance]:
        """Build a user Instance from coordinate data."""
        try:
            # Build points as (n, 3) with visibility
            pts = np.zeros((n_nodes, 3), dtype=np.float32)
            valid = ~np.isnan(fd[:, 0])
            pts[valid, 0] = fd[valid, 0].astype(np.float32)
            pts[valid, 1] = fd[valid, 1].astype(np.float32)
            pts[valid, 2] = 1.0  # visible
            pts[~valid, 2] = 0.0

            inst = sleap_io.Instance(
                skeleton=skeleton,
                points=pts,
                track=slp_tracks[track_idx],
                from_predicted=from_predicted,
            )
            return inst
        except Exception:
            # Fallback: try (n,2) format
            try:
                inst = sleap_io.Instance(
                    skeleton=skeleton,
                    points=np.nan_to_num(fd, nan=0.0).astype(np.float32),
                    track=slp_tracks[track_idx],
                    from_predicted=from_predicted,
                )
                return inst
            except Exception as exc:
                logging.debug(f"Could not build user Instance: {exc}")
                return None

    return _build
