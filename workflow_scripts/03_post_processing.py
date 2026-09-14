#!/usr/bin/env python3
"""
03_post_processing.py
=====================
Post-tracking: parse DIPLOMAT output → link fragments → expand to full timeline
→ generate labelled video.

Phases
------
Phase A — Parse DIPLOMAT CSV output into (frames, animals, nodes, 2) arrays
Phase B — Stitch chunks (Hungarian assignment on the anchor node at boundaries).
          Normally a no-op: step 01 emits a single motion-shortened video by
          default, so there are no boundaries to stitch. Only does real work if
          chunk_frames > 0.
Phase C — Global fragment linking (heading + distance cost)
Phase D — Expand shortened tracks to full-length timeline via frame_remap
Phase E — Generate labelled video with skeleton overlays + trails

Note on interpreting the output: Phase D holds and interpolates values across
the frames that motion-shortening removed, so full_length_tracks.h5 reports a
*higher* non-NaN fraction than its own input. Judge tracking quality on
stitched_shortened_tracks.h5, not on the expanded file.

Anchor node: linking, trails and velocity reduce each animal to one part. It is
``anchor_node`` from the config if set, else the anchor_part the models were
trained around (thorax on the 3-node model, c3 on the 5-node one). See
``resolve_anchor``.

Output
------
  <session_dir>/
    stitched_shortened_tracks.h5
    full_length_tracks.h5
    labelled_video.mp4
    metrics_perframe.csv

Usage
-----
  python 03_post_processing.py SESSION_DIR
      [--config workflow_config.yaml]
      [--max-animals N]
      [--skip-video]              skip labelled video generation
      [--video-source PATH]       override video for rendering
"""

import argparse
import csv
import json
import logging
import subprocess
import sys
from collections import deque
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import h5py
import numpy as np
import pandas as pd
import yaml
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

try:
    import imageio_ffmpeg
    FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
except ImportError:
    FFMPEG = "ffmpeg"


# ══════════════════════════════════════════════════════════════════════════════
# Config
# ══════════════════════════════════════════════════════════════════════════════

def _load_config(config_path: Optional[Path] = None) -> dict:
    # Same search as 02_diplomat_track.py. Without the script directory, running
    # from anywhere else loaded no config at all, silently: default animal
    # count, default fps, and no model paths to take the anchor from.
    for p in [config_path, Path("workflow_config.yaml"),
              Path(__file__).parent / "workflow_config.yaml"]:
        if p and p.exists():
            with open(p) as f:
                return yaml.safe_load(f) or {}
    return {}


# ══════════════════════════════════════════════════════════════════════════════
# Phase A: Parse DIPLOMAT CSV → numpy array
# ══════════════════════════════════════════════════════════════════════════════

def parse_diplomat_csv(csv_path: Path) -> Tuple[np.ndarray, list, list]:
    """Parse DIPLOMAT multi-index CSV into tracks array.

    DIPLOMAT CSV format:
      Multi-level columns: (track_name, body_part, x/y/likelihood)
      Rows are frames.

    DIPLOMAT's own writer (``save_diplomat_table``) calls ``to_csv(index=False)``
    and names its tracks ``Body1..BodyN``. Older files written by our previous
    driver carried a frame-index column instead. Both have to parse: reading an
    index-less file with ``index_col=0`` silently eats the first data column and
    shifts every remaining column by one, while reading an indexed file without
    it invents an extra track and body part out of the index header.

    Tell them apart by the bottom level of the first column: real data columns
    end in x, y or likelihood, so anything else means column zero is an index.

    Returns
    -------
    tracks : (n_frames, n_tracks, n_nodes, 2) float32, NaN for missing
    node_names : list of body part names
    track_names : list of track/animal names
    """
    df = pd.read_csv(csv_path, header=[0, 1, 2])
    if str(df.columns[0][2]).strip().lower() not in ("x", "y", "likelihood"):
        df = pd.read_csv(csv_path, header=[0, 1, 2], index_col=0)

    # Extract structure from multi-index columns
    tracks_set = []
    nodes_set = []
    seen_tracks = set()
    seen_nodes = set()

    for col in df.columns:
        track, node, coord = col
        if track not in seen_tracks:
            tracks_set.append(track)
            seen_tracks.add(track)
        if node not in seen_nodes:
            nodes_set.append(node)
            seen_nodes.add(node)

    track_names = tracks_set
    node_names = nodes_set
    n_frames = len(df)
    n_tracks = len(track_names)
    n_nodes = len(node_names)

    arr = np.full((n_frames, n_tracks, n_nodes, 2), np.nan, dtype=np.float32)

    for ti, track in enumerate(track_names):
        for ni, node in enumerate(node_names):
            try:
                x = df[(track, node, "x")].values.astype(np.float32)
                y = df[(track, node, "y")].values.astype(np.float32)
                arr[:, ti, ni, 0] = x
                arr[:, ti, ni, 1] = y
            except KeyError:
                pass

    # Replace zeros / low-likelihood with NaN
    likelihood_cols = [(t, n, "likelihood") for t in track_names for n in node_names
                       if (t, n, "likelihood") in df.columns]
    if likelihood_cols:
        for ti, track in enumerate(track_names):
            for ni, node in enumerate(node_names):
                if (track, node, "likelihood") in df.columns:
                    lh = df[(track, node, "likelihood")].values
                    mask = lh < 0.1
                    arr[mask, ti, ni, :] = np.nan

    return arr, node_names, track_names


# ══════════════════════════════════════════════════════════════════════════════
# Anchor node: the one part that stands for where an animal is
# ══════════════════════════════════════════════════════════════════════════════

def _model_anchor_part(model_dir) -> Optional[str]:
    """The anchor_part a sleap-nn model was trained around, if it recorded one."""
    if not model_dir:
        return None
    try:
        with open(Path(model_dir) / "training_config.yaml") as f:
            tree = yaml.safe_load(f)
    except (OSError, yaml.YAMLError):
        return None

    # Nested under head_configs.<head type>.confmaps, which differs between the
    # centroid and centered-instance models, so search rather than index.
    stack = [tree]
    while stack:
        node = stack.pop()
        if isinstance(node, dict):
            if node.get("anchor_part"):
                return str(node["anchor_part"])
            stack.extend(node.values())
        elif isinstance(node, list):
            stack.extend(node)
    return None


def resolve_anchor(node_names: list, cfg: dict) -> int:
    """Index of the node used for linking, trails and velocity.

    This used to be a lookup of the name "thorax" that fell back to node 0
    without a word. On a c1..c5 model that is c1: the least reliably detected
    part, and the one that swings furthest when the animal turns its head, so
    every link cost, trail and velocity would have followed the wrong point.

    Tried in order: ``anchor_node`` in the config; the ``anchor_part`` the
    instance or centroid model was trained around, which is the point the
    models themselves treat as the body centre; the legacy "thorax"; and the
    middle of the chain. Anything past the first choice is logged.
    """
    candidates = []
    if cfg.get("anchor_node"):
        candidates.append((str(cfg["anchor_node"]), "anchor_node in config"))
    for key in ("instance_model", "centroid_model"):
        part = _model_anchor_part(cfg.get(key))
        if part:
            candidates.append((part, f"anchor_part of {key}"))
    candidates.append(("thorax", "legacy default"))

    for name, source in candidates:
        if name in node_names:
            log.info(f"Anchor node: {name} ({source})")
            return node_names.index(name)
        if source != "legacy default":
            log.warning(f"Anchor '{name}' from {source} is not one of the "
                        f"tracked nodes {node_names}")

    mid = len(node_names) // 2
    log.warning(f"No anchor node resolved; using the middle of the chain, "
                f"'{node_names[mid]}'. Set anchor_node in workflow_config.yaml.")
    return mid


# ══════════════════════════════════════════════════════════════════════════════
# Phase B: Chunk stitching (Hungarian on the anchor node at boundaries)
# ══════════════════════════════════════════════════════════════════════════════


def stitch_chunks(
    chunk_arrays: List[np.ndarray],
    node_names: list,
    max_animals: int = 8,
    max_link_dist: float = 150.0,
    anchor_idx: Optional[int] = None,
) -> np.ndarray:
    """Merge chunk arrays, harmonising track IDs via Hungarian at boundaries.

    Parameters
    ----------
    chunk_arrays : list of (n_frames, n_tracks, n_nodes, 2) arrays
    node_names : body-part names (shared across chunks)
    max_animals : hard cap on output tracks
    max_link_dist : px, max distance to accept a boundary match
    anchor_idx : node matched across boundaries; resolved if None

    Returns
    -------
    merged : (total_frames, max_animals, n_nodes, 2)
    """
    if not chunk_arrays:
        raise ValueError("No chunks to stitch")

    ti = anchor_idx if anchor_idx is not None else resolve_anchor(node_names, {})

    # Start with first chunk
    merged_chunks = [chunk_arrays[0]]

    for i in range(1, len(chunk_arrays)):
        prev = merged_chunks[-1]
        curr = chunk_arrays[i]

        # Last frame of prev, first frame of curr — anchor positions
        prev_pos = prev[-1, :, ti, :]  # (n_tracks_prev, 2)
        curr_pos = curr[0, :, ti, :]   # (n_tracks_curr, 2)

        # Build cost matrix
        prev_valid = ~np.isnan(prev_pos[:, 0])
        curr_valid = ~np.isnan(curr_pos[:, 0])

        if prev_valid.any() and curr_valid.any():
            p_idx = np.where(prev_valid)[0]
            c_idx = np.where(curr_valid)[0]

            p_pts = prev_pos[p_idx]
            c_pts = curr_pos[c_idx]

            cost = cdist(p_pts, c_pts)
            row_ind, col_ind = linear_sum_assignment(cost)

            # Build permutation map
            perm = {}
            for r, c in zip(row_ind, col_ind):
                if cost[r, c] <= max_link_dist:
                    perm[c_idx[c]] = p_idx[r]

            # Reorder curr tracks
            reordered = np.full_like(curr, np.nan)
            used = set(perm.values())
            next_free = 0
            for old_t in range(curr.shape[1]):
                if old_t in perm:
                    reordered[:, perm[old_t], :, :] = curr[:, old_t, :, :]
                else:
                    while next_free in used:
                        next_free += 1
                    if next_free < reordered.shape[1]:
                        reordered[:, next_free, :, :] = curr[:, old_t, :, :]
                        used.add(next_free)
                        next_free += 1

            merged_chunks.append(reordered)
        else:
            merged_chunks.append(curr)

    # Pad all to max_animals tracks and concatenate
    padded = []
    for ch in merged_chunks:
        n_f, n_t, n_n, _ = ch.shape
        if n_t < max_animals:
            pad = np.full((n_f, max_animals - n_t, n_n, 2), np.nan, dtype=np.float32)
            ch = np.concatenate([ch, pad], axis=1)
        elif n_t > max_animals:
            ch = ch[:, :max_animals, :, :]
        padded.append(ch)

    return np.concatenate(padded, axis=0)


# ══════════════════════════════════════════════════════════════════════════════
# Phase C: Global fragment linking
# ══════════════════════════════════════════════════════════════════════════════

def _extract_fragments(tracks: np.ndarray, ti: int) -> list:
    """Extract contiguous fragments per track."""
    n_frames, n_tracks = tracks.shape[:2]
    frags = []
    for t in range(n_tracks):
        valid = ~np.isnan(tracks[:, t, ti, 0])
        if not valid.any():
            continue
        runs = np.diff(np.concatenate([[0], valid.astype(int), [0]]))
        starts = np.where(runs == 1)[0]
        ends = np.where(runs == -1)[0]
        for s, e in zip(starts, ends):
            if e - s >= 2:
                frags.append({"track": t, "start": int(s), "end": int(e - 1)})
    return frags


def _heading(tracks: np.ndarray, frag: dict, ti: int, end: bool = True) -> np.ndarray:
    """Compute heading direction at fragment start or end."""
    t = frag["track"]
    if end:
        f1 = max(frag["start"], frag["end"] - 5)
        f2 = frag["end"]
    else:
        f1 = frag["start"]
        f2 = min(frag["end"], frag["start"] + 5)
    pos = tracks[f1:f2 + 1, t, ti, :]
    valid = ~np.isnan(pos[:, 0])
    if valid.sum() < 2:
        return np.array([0.0, 0.0])
    pts = pos[valid]
    d = pts[-1] - pts[0]
    n = np.linalg.norm(d)
    return d / n if n > 1e-6 else np.array([0.0, 0.0])


def global_stitch(
    tracks: np.ndarray,
    ti: int,
    max_gap: int = 30,
    max_dist: float = 200.0,
    heading_weight: float = 0.3,
    no_link_cost: float = 300.0,
    max_animals: int = 8,
) -> np.ndarray:
    """Link fragments into max_animals consistent tracks."""
    frags = _extract_fragments(tracks, ti)
    if not frags:
        return tracks

    n_frags = len(frags)

    # Build cost matrix: frag_end → frag_start
    INF = 1e9
    cost = np.full((n_frags, n_frags), INF)

    for i, fi in enumerate(frags):
        end_pos = tracks[fi["end"], fi["track"], ti, :]
        end_head = _heading(tracks, fi, ti, end=True)

        for j, fj in enumerate(frags):
            if i == j:
                continue
            gap = fj["start"] - fi["end"]
            if gap < 1 or gap > max_gap:
                continue
            start_pos = tracks[fj["start"], fj["track"], ti, :]

            if np.isnan(end_pos).any() or np.isnan(start_pos).any():
                continue

            dist = np.linalg.norm(end_pos - start_pos)
            if dist > max_dist:
                continue

            start_head = _heading(tracks, fj, ti, end=False)
            cos_sim = np.dot(end_head, start_head)
            heading_cost = heading_weight * (1 - cos_sim) / 2 * max_dist

            cost[i, j] = dist + heading_cost

    # Augmented cost matrix (Jaqaman et al. 2008)
    aug_size = 2 * n_frags
    aug = np.full((aug_size, aug_size), INF)
    aug[:n_frags, :n_frags] = cost
    for i in range(n_frags):
        aug[i, n_frags + i] = no_link_cost
        aug[n_frags + i, i] = no_link_cost
    lr_block = np.full((n_frags, n_frags), INF)
    for i in range(n_frags):
        for j in range(n_frags):
            if cost[i, j] < INF:
                lr_block[j, i] = 0.0
    aug[n_frags:, n_frags:] = lr_block

    row_ind, col_ind = linear_sum_assignment(aug)

    # Build chains
    fwd = {}
    for r, c in zip(row_ind, col_ind):
        if r < n_frags and c < n_frags:
            fwd[r] = c

    chains = []
    assigned = set()
    for i in range(n_frags):
        if i in assigned:
            continue
        chain = [i]
        assigned.add(i)
        cur = i
        while cur in fwd and fwd[cur] not in assigned:
            nxt = fwd[cur]
            chain.append(nxt)
            assigned.add(nxt)
            cur = nxt
        chains.append(chain)

    # Rebuild tracks.
    #
    # Chains almost always outnumber max_animals: any gap the linker could not
    # bridge starts a new one, so sparse detections produce hundreds of them.
    # Keeping the first max_animals chains would discard the rest, and because
    # chains come out ordered by fragment index that selection is arbitrary
    # rather than best-first. Instead, pack chains into the available tracks,
    # largest first — a chain can join a track whose frames it does not
    # collide with, which is exactly the condition for them being the same
    # animal at different times.
    chain_spans = []
    for chain in chains:
        spans = [(frags[i]["start"], frags[i]["end"]) for i in chain]
        n_frames_held = sum(e - s + 1 for s, e in spans)
        chain_spans.append((n_frames_held, spans, chain))
    chain_spans.sort(key=lambda c: -c[0])

    out = np.full_like(tracks, np.nan)
    occupied = np.zeros((max_animals, tracks.shape[0]), dtype=bool)
    dropped_chains = 0
    dropped_frames = 0

    for n_frames_held, spans, chain in chain_spans:
        for slot in range(max_animals):
            if any(occupied[slot, s:e + 1].any() for s, e in spans):
                continue
            for fi_idx in chain:
                frag = frags[fi_idx]
                s, e = frag["start"], frag["end"]
                out[s:e + 1, slot, :, :] = tracks[s:e + 1, frag["track"], :, :]
                occupied[slot, s:e + 1] = True
            break
        else:
            dropped_chains += 1
            dropped_frames += n_frames_held

    log.info(f"  Fragments: {n_frags}, chains: {len(chains)}, "
             f"packed into {max_animals} tracks")
    if dropped_chains:
        log.warning(f"  {dropped_chains} chain(s) covering {dropped_frames} "
                    f"track-frames overlapped every slot and were dropped")

    return out


# ══════════════════════════════════════════════════════════════════════════════
# Phase D: Expand to full timeline
# ══════════════════════════════════════════════════════════════════════════════

def load_frame_remaps(session_dir: Path) -> Dict[int, List[Tuple[int, int]]]:
    """Load frame_remap CSVs → dict mapping chunk_idx → [(short, orig), ...]."""
    remap_dir = session_dir / "motion_chunks"
    remaps = {}
    for csv_path in sorted(remap_dir.glob("frame_remap_*.csv")):
        idx = int(csv_path.stem.split("_")[-1])
        pairs = []
        with open(csv_path, "r") as f:
            reader = csv.DictReader(f)
            for row in reader:
                short = int(row.get("outframe", row.get("shortened_frame", row.get("short_idx", 0))))
                orig = int(row.get("inframe", row.get("original_frame", row.get("orig_idx", 0))))
                pairs.append((short, orig))
        remaps[idx] = pairs
    return remaps


def reconstruct_full_timeline(
    short_tracks: np.ndarray,
    short_to_orig: dict,
    total_orig_frames: int,
    max_interp_frames: int = 15,
) -> np.ndarray:
    """Expand motion-shortened tracks back to original timeline.

    1. Place shortened frames at their original positions
    2. Forward-fill removed frames (animal hasn't moved)
    3. Linear interpolation for interior NaN gaps ≤ max_interp_frames
    """
    n_tracks, n_nodes = short_tracks.shape[1], short_tracks.shape[2]
    full = np.full((total_orig_frames, n_tracks, n_nodes, 2), np.nan, dtype=np.float32)

    for short_idx, orig_idx in short_to_orig.items():
        if short_idx < short_tracks.shape[0] and orig_idx < total_orig_frames:
            full[orig_idx] = short_tracks[short_idx]

    # Interpolate BEFORE forward-filling. Filling first leaves no interior
    # NaNs, so the interpolation below never ran and max_interp_frames was dead
    # configuration: every gap became a held position, reading as zero velocity
    # through the gap and then one large jump.
    _interpolate_gaps_rigid(full, max_interp_frames)

    # Forward-fill the rest: frames motion detection removed, where nothing
    # moved by definition, plus gaps too long to interpolate.
    last_valid = np.full((n_tracks, n_nodes, 2), np.nan, dtype=np.float32)
    for f in range(total_orig_frames):
        frame = full[f]
        known = ~np.isnan(frame[:, :, 0])
        last_valid[known] = frame[known]
        missing = np.isnan(frame[:, :, 0])
        full[f][missing] = last_valid[missing]

    return full


def _rotate_offsets(offsets, angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.stack([offsets[:, 0] * c - offsets[:, 1] * s,
                     offsets[:, 0] * s + offsets[:, 1] * c], axis=1)


def _interpolate_gaps_rigid(full: np.ndarray, max_interp_frames: int) -> None:
    """Fill short gaps in place, carrying the body rather than each node alone.

    Interpolating every node's x and y independently treats an animal as a set
    of unrelated points, so one that rotates across a gap gets squashed: each
    node cuts the corner while the real body swings round an arc. Measured on a
    180-degree turn, head-thorax distance shrank by a third.

    Whole-animal gaps move the centroid linearly and rotate the pose by the
    angle that best maps one anchor onto the other, blending the two ends.
    Partial gaps fall back to per-node linear fill, where the nodes that were
    detected already hold the shape.

    Mirrors ``sleap_pipeline.stitcher.interpolate_gaps``, which is what the
    installed pipeline uses; this script is standalone by design and does not
    import from the package.
    """
    n_frames, n_tracks, n_nodes = full.shape[0], full.shape[1], full.shape[2]

    for t in range(n_tracks):
        all_missing = np.all(np.isnan(full[:, t, :, 0]), axis=1)
        if all_missing.any() and not all_missing.all():
            idx = np.where(all_missing)[0]
            for grp in np.split(idx, np.where(np.diff(idx) != 1)[0] + 1):
                if len(grp) == 0 or len(grp) > max_interp_frames:
                    continue
                before, after = grp[0] - 1, grp[-1] + 1
                if before < 0 or after >= n_frames:
                    continue
                p0, p1 = full[before, t], full[after, t]
                if np.isnan(p0).any() or np.isnan(p1).any():
                    continue

                c0, c1 = np.nanmean(p0, axis=0), np.nanmean(p1, axis=0)
                o0, o1 = p0 - c0, p1 - c1
                theta = float(np.arctan2(
                    float(np.sum(o0[:, 0] * o1[:, 1] - o0[:, 1] * o1[:, 0])),
                    float(np.sum(o0 * o1))))

                for i, f in enumerate(grp):
                    a = (i + 1) / (len(grp) + 1)
                    full[f, t] = (c0 * (1 - a) + c1 * a
                                  + (1 - a) * _rotate_offsets(o0, a * theta)
                                  + a * _rotate_offsets(o1, (a - 1) * theta))

        for n in range(n_nodes):
            for d in range(2):
                col = full[:, t, n, d]
                nans = np.isnan(col)
                if not nans.any():
                    continue
                runs = np.diff(np.concatenate([[0], nans.astype(int), [0]]))
                for s, e in zip(np.where(runs == 1)[0], np.where(runs == -1)[0]):
                    gap_len = e - s
                    if gap_len <= max_interp_frames and s > 0 and e < n_frames:
                        col[s:e] = np.linspace(col[s - 1], col[e],
                                               gap_len + 2)[1:-1]


def _build_short_to_orig(remaps: dict, chunk_frames: List[int]) -> dict:
    """Combine per-chunk remaps into a single shortened→original mapping."""
    combined = {}
    offset = 0
    for chunk_idx in sorted(remaps.keys()):
        pairs = remaps[chunk_idx]
        for short, orig in pairs:
            combined[short + offset] = orig
        if chunk_idx in range(len(chunk_frames)):
            offset += chunk_frames[chunk_idx]
        elif pairs:
            offset += max(s for s, _ in pairs) + 1
    return combined


# ══════════════════════════════════════════════════════════════════════════════
# Phase E: Labelled video rendering
# ══════════════════════════════════════════════════════════════════════════════

def render_labelled_video(
    video_path: Path,
    output_path: Path,
    tracks: np.ndarray,
    node_names: list,
    cfg: dict,
    crop_rect: Optional[Tuple[int, int, int, int]] = None,
    anchor_idx: Optional[int] = None,
) -> None:
    """Render skeleton overlays with fading trails (trails follow the anchor).

    Single-overlay-buffer approach: all trails drawn to one buffer,
    blended once per frame. FFmpeg pipe for clean H.264.
    """
    lc = cfg.get("labelled_video", {})
    tc = cfg.get("colours", {}).get("tracks", [])

    trail_len = int(lc.get("trail_length_frames", 60))
    node_r = int(lc.get("node_radius_px", 3))
    edge_w = int(lc.get("edge_width_px", 1))
    node_alpha = int(lc.get("node_alpha", 180))
    trail_amax = int(lc.get("trail_alpha_max", 200))
    trail_amin = int(lc.get("trail_alpha_min", 10))
    arena_crop = bool(lc.get("arena_crop", True)) and crop_rect is not None

    ti = anchor_idx if anchor_idx is not None else resolve_anchor(node_names, cfg)
    n_tracks = tracks.shape[1]

    def _bgr(t):
        if tc:
            h = tc[t % len(tc)].lstrip("#")
            r, g, b = int(h[:2], 16), int(h[2:4], 16), int(h[4:], 16)
            return (b, g, r)
        palette = [
            (0, 0, 255), (0, 255, 0), (255, 0, 0), (0, 255, 255),
            (255, 0, 255), (255, 255, 0), (0, 128, 255), (128, 0, 255),
        ]
        return palette[t % len(palette)]

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        log.error(f"Cannot open video: {video_path}")
        return

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        total = tracks.shape[0]

    # Crop bounds
    if arena_crop and crop_rect:
        cx, cy, cw, ch = crop_rect
        out_w = cw if cw % 2 == 0 else cw - 1
        out_h = ch if ch % 2 == 0 else ch - 1
    else:
        cx, cy = 0, 0
        out_w = w if w % 2 == 0 else w - 1
        out_h = h if h % 2 == 0 else h - 1

    ffmpeg_cmd = [
        FFMPEG, "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-s", f"{out_w}x{out_h}",
        "-pix_fmt", "bgr24",
        "-r", str(fps),
        "-i", "pipe:0",
        "-c:v", "libx264",
        "-preset", "fast",
        "-crf", "18",
        "-pix_fmt", "yuv420p",
        str(output_path),
    ]

    proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)

    trails = [deque(maxlen=trail_len) for _ in range(n_tracks)]
    overlay = np.zeros((h, w, 3), dtype=np.uint8)

    log.info(f"Rendering labelled video: {output_path.name}")
    log.info(f"  Frames: {min(total, tracks.shape[0])}, Size: {out_w}x{out_h}")

    n_render = min(total, tracks.shape[0])
    for f in range(n_render):
        ok, frame = cap.read()
        if not ok:
            break

        overlay[:] = 0

        for t in range(n_tracks):
            col = _bgr(t)
            anchor = tracks[f, t, ti, :]
            if not np.isnan(anchor[0]):
                trails[t].append(tuple(anchor.astype(int)))

            # Draw trail segments with fading alpha
            trail = list(trails[t])
            if len(trail) >= 2:
                n_seg = min(8, len(trail) - 1)
                seg_len = max(1, len(trail) // n_seg)
                for si in range(n_seg):
                    s_start = si * seg_len
                    s_end = min((si + 1) * seg_len + 1, len(trail))
                    pts = np.array(trail[s_start:s_end], dtype=np.int32)
                    if len(pts) < 2:
                        continue
                    alpha_frac = (si + 1) / n_seg
                    brightness = trail_amin + alpha_frac * (trail_amax - trail_amin)
                    scaled = tuple(int(c * brightness / 255) for c in col)
                    cv2.polylines(overlay, [pts], False, scaled, 1, cv2.LINE_AA)

            # Draw skeleton edges
            for ni in range(len(node_names) - 1):
                p1 = tracks[f, t, ni, :]
                p2 = tracks[f, t, ni + 1, :]
                if np.isnan(p1[0]) or np.isnan(p2[0]):
                    continue
                cv2.line(overlay, tuple(p1.astype(int)), tuple(p2.astype(int)),
                         col, edge_w, cv2.LINE_AA)

            # Draw keypoint dots
            for ni in range(len(node_names)):
                pt = tracks[f, t, ni, :]
                if not np.isnan(pt[0]):
                    cv2.circle(overlay, tuple(pt.astype(int)), node_r, col, -1, cv2.LINE_AA)

        # Blend overlay onto frame (mask-based so black regions stay untouched)
        mask = np.any(overlay > 0, axis=2)
        if mask.any():
            a = node_alpha / 255.0
            frame[mask] = np.clip(
                (1.0 - a) * frame[mask].astype(np.float32)
                + a * overlay[mask].astype(np.float32),
                0, 255,
            ).astype(np.uint8)

        # Crop
        out_frame = frame[cy:cy + out_h, cx:cx + out_w]
        proc.stdin.write(out_frame.tobytes())

        if f % 200 == 0 and f > 0:
            log.info(f"  ... {f}/{n_render} frames")

    cap.release()
    proc.stdin.close()
    proc.wait()

    sz = output_path.stat().st_size / 1e6 if output_path.exists() else 0
    log.info(f"  Done: {output_path.name} ({sz:.1f} MB, {n_render} frames)")


# ══════════════════════════════════════════════════════════════════════════════
# Metrics (basic per-frame)
# ══════════════════════════════════════════════════════════════════════════════

def compute_basic_metrics(
    tracks: np.ndarray,
    node_names: list,
    fps: float,
    freeze_thresh: float = 1.0,
    anchor_idx: Optional[int] = None,
) -> pd.DataFrame:
    """Compute per-frame anchor position, velocity and freezing."""
    ti = anchor_idx if anchor_idx is not None else resolve_anchor(node_names, {})
    n_frames, n_tracks = tracks.shape[:2]
    rows = []

    for f in range(n_frames):
        row = {"frame": f, "time_sec": f / fps}
        for t in range(n_tracks):
            pos = tracks[f, t, ti, :]
            if f > 0:
                prev = tracks[f - 1, t, ti, :]
                if not np.isnan(pos[0]) and not np.isnan(prev[0]):
                    vel = np.linalg.norm(pos - prev) * fps
                else:
                    vel = np.nan
            else:
                vel = 0.0

            row[f"track{t}_x"] = pos[0] if not np.isnan(pos[0]) else np.nan
            row[f"track{t}_y"] = pos[1] if not np.isnan(pos[1]) else np.nan
            row[f"track{t}_velocity_px_s"] = vel
            row[f"track{t}_freezing"] = (
                1 if isinstance(vel, float) and not np.isnan(vel) and vel < freeze_thresh
                else 0
            )
        rows.append(row)

    return pd.DataFrame(rows)


# ══════════════════════════════════════════════════════════════════════════════
# HDF5 I/O
# ══════════════════════════════════════════════════════════════════════════════

def save_h5(path: Path, tracks: np.ndarray, node_names: list, track_names: list = None):
    """Save tracks to HDF5 in standard format."""
    with h5py.File(path, "w") as f:
        f.create_dataset("tracks", data=tracks, compression="gzip")
        f.create_dataset("node_names", data=np.array(node_names, dtype="S"))
        if track_names:
            f.create_dataset("track_names", data=np.array(track_names, dtype="S"))


def load_h5(path: Path):
    """Read tracks back, for resuming after correction."""
    with h5py.File(path, "r") as f:
        tracks = f["tracks"][:]
        nodes = [n.decode() for n in f["node_names"][:]]
        names = ([t.decode() for t in f["track_names"][:]]
                 if "track_names" in f else
                 [f"track_{i}" for i in range(tracks.shape[1])])
    return tracks, nodes, names


def _get_total_orig_frames(session_dir: Path) -> int:
    """Get total original frame count from merged video."""
    merged = session_dir / "merged_cropped.mp4"
    if not merged.exists():
        merged = session_dir / "merged.mp4"
    if not merged.exists():
        log.warning("No merged video found, estimating from frame_remap")
        return 0
    cap = cv2.VideoCapture(str(merged))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return n


def _resolve_fps(session_dir: Path, cfg: dict) -> float:
    """Frame rate for time-based metrics: the video's own, then the config's.

    Step 01 probes the merged video and records the rate in
    analysis_config.json. Preferring that keeps one config usable across rigs
    that record at different rates (15 fps on 11214, 20 on recording_rl); a
    wrong rate scales every velocity and freezing call by the ratio.
    """
    ac_path = session_dir / "analysis_config.json"
    if ac_path.exists():
        try:
            fps = float(json.loads(ac_path.read_text()).get("fps") or 0)
        except (ValueError, TypeError, AttributeError):
            fps = 0.0
        if fps > 0:
            log.info(f"FPS: {fps:.3f} (from analysis_config.json)")
            return fps
    fps = float(cfg.get("fps", 30.0))
    log.info(f"FPS: {fps:.3f} (config fallback; no analysis_config.json fps)")
    return fps


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser(description="Post-tracking: stitch + expand + render")
    ap.add_argument("session_dir", type=Path)
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--max-animals", type=int, default=None)
    ap.add_argument("--skip-video", action="store_true")
    ap.add_argument(
        "--stage", choices=("quality", "expand", "all"), default="all",
        help="quality: stitch + link, then stop on the motion-shortened "
             "timeline so the correction editor works on the same frames. "
             "expand: resume from stitched_shortened_tracks.h5 and produce "
             "full-length tracks, metrics and video. all: both, for runs with "
             "no correction step.")
    ap.add_argument("--video-source", type=Path, default=None)
    args = ap.parse_args()

    cfg = _load_config(args.config)
    sd = args.session_dir

    # CLI beats config; `is not None` so a legitimate 0 is not discarded.
    max_animals = (args.max_animals if args.max_animals is not None
                   else cfg.get("max_animals", 8))
    skip_video = args.skip_video or bool(cfg.get("skip_labelled_video", False))
    max_link_dist = cfg.get("max_link_dist", 150.0)
    max_stitch_gap = cfg.get("max_stitch_gap", 30)
    stitch_dist = cfg.get("stitch_dist_thresh", 200.0)
    heading_weight = cfg.get("heading_weight", 0.3)
    no_link_cost = cfg.get("no_link_cost", 300.0)
    max_interp = cfg.get("max_interp_frames", 15)
    fps = _resolve_fps(sd, cfg)
    freeze_thresh = cfg.get("freeze_threshold", 1.0)

    if args.stage == "expand":
        stitched_path = sd / "stitched_shortened_tracks.h5"
        if not stitched_path.exists():
            log.error(f"{stitched_path.name} not found — run --stage quality first")
            sys.exit(1)
        stitched, node_names, track_names = load_h5(stitched_path)
        log.info(f"Resuming from {stitched_path.name}: shape {stitched.shape}")
        anchor_idx = resolve_anchor(node_names, cfg)
        # One "chunk" spanning the shortened timeline: the frame remap is keyed
        # by shortened index, which is what this array already is.
        _expand_and_report(args, cfg, sd, stitched, [stitched], node_names,
                           track_names, max_interp, fps, freeze_thresh,
                           skip_video, anchor_idx)
        return

    # ── Phase A: Parse DIPLOMAT output ────────────────────────────────────
    pred_dir = sd / "diplomat_predictions"
    if not pred_dir.is_dir():
        log.error(f"No diplomat_predictions/ in {sd}")
        sys.exit(1)

    # Match output of 02_diplomat_track.py: motion_shortened_NNN.csv
    # Fall back to legacy *.diplomat.csv suffix for older runs.
    csvs = sorted(pred_dir.glob("motion_shortened_*.csv"))
    if not csvs:
        csvs = sorted(pred_dir.glob("*.diplomat.csv"))
    if not csvs:
        log.error("No tracking CSV files found in diplomat_predictions/")
        sys.exit(1)

    log.info(f"Phase A: Parsing {len(csvs)} DIPLOMAT CSV files")
    chunk_arrays = []
    node_names = None
    track_names = None

    for csv_path in csvs:
        arr, nodes, tracks_n = parse_diplomat_csv(csv_path)
        chunk_arrays.append(arr)
        if node_names is None:
            node_names = nodes
            track_names = tracks_n
        log.info(f"  {csv_path.name}: {arr.shape}")

    anchor_idx = resolve_anchor(node_names, cfg)

    # ── Phase B: Stitch chunks ────────────────────────────────────────────
    log.info(f"Phase B: Stitching {len(chunk_arrays)} chunks")
    stitched = stitch_chunks(
        chunk_arrays, node_names, max_animals, max_link_dist, anchor_idx,
    )
    log.info(f"  Stitched shape: {stitched.shape}")

    # ── Phase C: Global fragment linking ──────────────────────────────────
    log.info("Phase C: Global fragment linking")
    stitched = global_stitch(
        stitched, anchor_idx, max_stitch_gap, stitch_dist, heading_weight, no_link_cost, max_animals,
    )

    save_h5(sd / "stitched_shortened_tracks.h5", stitched, node_names, track_names)
    log.info("  Saved: stitched_shortened_tracks.h5")

    if args.stage == "quality":
        log.info("Stage 'quality' complete — tracks are on the motion-shortened "
                 "timeline, ready for correction. Re-run with --stage expand "
                 "once corrections are done.")
        return

    _expand_and_report(args, cfg, sd, stitched, chunk_arrays, node_names,
                       track_names, max_interp, fps, freeze_thresh,
                       skip_video, anchor_idx)



def _expand_and_report(args, cfg, sd, stitched, chunk_arrays, node_names,
                       track_names, max_interp, fps, freeze_thresh,
                       skip_video, anchor_idx):
    """Expand to the original timeline, then derive metrics and video.

    Split out so it can run either straight after stitching, or later
    against corrected tracks loaded back from disk. Re-deriving the
    shortened tracks from the chunk CSVs in that second case would throw
    the corrections away.
    """
    # ── Phase D: Expand to full timeline ──────────────────────────────────
    log.info("Phase D: Expanding to full-length timeline")
    remaps = load_frame_remaps(sd)
    if not remaps:
        log.warning("No frame_remap CSVs found — skipping expansion")
        full = stitched
    else:
        chunk_frames = [arr.shape[0] for arr in chunk_arrays]
        short_to_orig = _build_short_to_orig(remaps, chunk_frames)
        total_frames = _get_total_orig_frames(sd)
        if total_frames == 0:
            total_frames = max(short_to_orig.values()) + 1 if short_to_orig else stitched.shape[0]
        full = reconstruct_full_timeline(stitched, short_to_orig, total_frames, max_interp)

    save_h5(sd / "full_length_tracks.h5", full, node_names, track_names)
    log.info(f"  Saved: full_length_tracks.h5 — shape {full.shape}")

    # ── Metrics ───────────────────────────────────────────────────────────
    log.info("Computing per-frame metrics")
    metrics_df = compute_basic_metrics(full, node_names, fps, freeze_thresh,
                                       anchor_idx)
    metrics_df.to_csv(sd / "metrics_perframe.csv", index=False)
    log.info(f"  Saved: metrics_perframe.csv ({len(metrics_df)} rows)")

    # ── Phase E: Labelled video ───────────────────────────────────────────
    if not skip_video:
        video_src = args.video_source
        if video_src is None:
            for name in ("merged_cropped.mp4", "merged.mp4"):
                p = sd / name
                if p.exists():
                    video_src = p
                    break
        if video_src is None:
            log.warning("No source video for rendering — skipping labelled video")
        else:
            crop_rect = None
            ac_path = sd / "analysis_config.json"
            if ac_path.exists():
                ac = json.loads(ac_path.read_text())
                cr = ac.get("crop_rect", ac.get("crop_region", ac.get("crop", None)))
                if cr and len(cr) == 4:
                    crop_rect = tuple(cr)

            render_labelled_video(
                video_src,
                sd / "labelled_video.mp4",
                full,
                node_names,
                cfg,
                crop_rect,
                anchor_idx,
            )

    log.info("\nAll phases complete.")


if __name__ == "__main__":
    main()
