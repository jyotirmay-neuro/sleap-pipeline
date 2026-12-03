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

Stages
------
  --stage all     (default) everything below in one go, for runs with no hand
                  correction.
  --stage link    Phases A-C, then export the linked tracks to correction/ for
                  `diplomat tweak`, and stop on the motion-shortened timeline.
  --stage expand  apply any hand edits found in correction/ (no re-linking, so
                  the animals keep their numbers), then Phases D-E and metrics.
  ('quality' is accepted as the old name of 'link'.)

Output
------
  <session_dir>/
    stitched_shortened_tracks.h5   linked tracks, motion-shortened timeline
    track_quality.csv              coverage, support, duplicates, jumps
    correction/                    tracks_NNN.csv for diplomat tweak, README.txt,
                                   baseline.npz; applied.csv once edits are applied
    full_length_tracks.h5          tracks on the original timeline + position_source
    metrics_perframe.csv
    labelled_video.mp4
    *.uncorrected.*                the outputs from before the first applied edit
  <session_dir>/diplomat_predictions/
    motion_shortened_NNN.raw.csv   the tracker's own output, kept for comparison

Usage
-----
  python 03_post_processing.py SESSION_DIR
      [--config workflow_config.yaml]
      [--stage all|link|expand]
      [--force]                   re-link over hand edits (kept in a dated copy)
      [--max-animals N]
      [--skip-video]              skip labelled video generation
      [--video-source PATH]       override video for rendering
"""

import argparse
import csv
import json
import logging
import shutil
import subprocess
import sys
import time
from collections import deque
from functools import lru_cache
from itertools import combinations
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


# Where an animal's position in a frame came from. Saved beside the tracks so
# readers can separate what tracking saw from what this script filled in.
MISSING, TRACKED, INTERPOLATED, HELD = 0, 1, 2, 3
SOURCE_CODES = {"missing": MISSING, "tracked": TRACKED,
                "interpolated": INTERPOLATED, "held": HELD}


def animal_names(n_tracks: int) -> list:
    """A1..An, the names the animals are called in the lab.

    DIPLOMAT names its tracks Body1..BodyN in the CSV it writes. Everything this
    script produces - tracks, metrics, quality - uses the lab's names instead, so
    figures and tables match how the experiment is described.
    """
    return [f"A{i + 1}" for i in range(n_tracks)]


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
                    lh = df[(track, node, "likelihood")].values.astype(np.float64)
                    # A NaN likelihood is missing too, not a position: an editor
                    # handed NaN coordinates saves (0, 0) with likelihood NaN.
                    mask = ~(lh >= 0.1)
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
# Body position: where an animal is, from whichever parts agree
# ══════════════════════════════════════════════════════════════════════════════
#
# The anchor alone used to decide where an animal was, so a hidden or misplaced
# c3 lost the animal even when the other four parts sat in a perfectly good
# body. The parts are tracked for redundancy: any two of them at their labelled
# distance from each other place the body, and the anchor's position follows
# from the labelled geometry. Three parts spanning the body also give a heading.
#
# A part that disagrees with the rest is ignored rather than trusted, so one
# part stuck on a neighbouring animal no longer drags the position with it.

TOLERANCE = 0.5      # a distance may shrink to half its labelled value and agree
# Bodies bend and foreshorten, so distances between parts shrink a lot, but they
# do not stretch: allowing +50% on the long links let parts of a neighbouring
# animal agree with this one (head to tail could read 91 px on a 61 px body).
STRETCH = 0.25       # ... but may only grow by a quarter
NOISE_PX = 8.0       # ... or by this much, whichever is more, for localisation error
MIN_SUPPORT = 2      # parts that must agree before a position is trusted


def _agrees(gap: np.ndarray, expected: float, tolerance: float = TOLERANCE) -> np.ndarray:
    """Whether measured part distances fit the labelled one; False where unmeasured."""
    lower = expected * (1.0 - tolerance)
    upper = expected + max(STRETCH * expected, NOISE_PX)
    with np.errstate(invalid="ignore"):
        return np.where(np.isnan(gap), False, (gap >= lower) & (gap <= upper))


def _config_part_weights(cfg: dict) -> Optional[list]:
    """The labelled part distances handed to tracking, if the config carries them."""
    passes = (cfg.get("diplomat", {}) or {}).get("predictor_settings", {}) or {}
    for entry in passes.get("full_passes", []) or []:
        if isinstance(entry, (list, tuple)) and len(entry) == 2 and entry[0] == "CreateSkeleton":
            return (entry[1] or {}).get("part_weights")
    return None


def expected_link_distances(node_names: list, cfg: dict,
                            tracks: Optional[np.ndarray] = None) -> Tuple[np.ndarray, str]:
    """Expected distance in pixels between every pair of parts.

    Prefers the labelled distances in the config (CreateSkeleton.part_weights),
    which are the ones tracking itself was given. Without them it falls back to
    the medians of these tracks, which is weaker: a body split across two
    animals is consistent with itself and drags its own median.

    Distances not listed directly are taken along the chain, so c1-c3 is
    c1-c2 plus c2-c3. Returns the matrix and where the numbers came from.
    """
    n = len(node_names)
    index = {name: i for i, name in enumerate(node_names)}
    given = np.full((n, n), np.nan, dtype=np.float64)
    source = "labelled distances in the config"

    for a, b, dist in _config_part_weights(cfg) or []:
        if a in index and b in index:
            given[index[a], index[b]] = given[index[b], index[a]] = float(dist)

    chain = np.array([given[i, i + 1] for i in range(n - 1)], dtype=np.float64)
    if np.isnan(chain).any():
        if tracks is None:
            raise ValueError(
                "No part_weights in the config and no tracks to measure: cannot "
                "tell which parts belong to one body.")
        source = "medians of these tracks (no part_weights in the config)"
        for i in range(n - 1):
            if np.isnan(chain[i]):
                seg = np.linalg.norm(tracks[:, :, i, :] - tracks[:, :, i + 1, :], axis=-1)
                chain[i] = np.nanmedian(seg)
        if np.isnan(chain).any():
            raise ValueError("Could not measure the distance between neighbouring parts.")

    cumulative = np.concatenate([[0.0], np.cumsum(chain)])
    expected = np.abs(cumulative[:, None] - cumulative[None, :])
    known = ~np.isnan(given)
    expected[known] = given[known]
    np.fill_diagonal(expected, 0.0)
    return expected, source


@lru_cache(maxsize=None)
def _part_sets(n: int) -> tuple:
    """Every set of MIN_SUPPORT or more parts, largest first.

    Each entry carries the set, its bits among the parts, and the bits of the
    pairs inside it (pairs numbered as in body_positions), so testing whether a
    set is detected and fully agreeing is two mask comparisons.
    """
    pair_index = {pair: p for p, pair in
                  enumerate((i, j) for i in range(n) for j in range(i + 1, n))}
    sets = []
    for size in range(n, MIN_SUPPORT - 1, -1):
        for members in combinations(range(n), size):
            pair_bits = 0
            for a, b in combinations(members, 2):
                pair_bits |= 1 << pair_index[(a, b)]
            sets.append((members, sum(1 << m for m in members), pair_bits))
    return tuple(sets)


def _group_for_pattern(det_bits: int, agree_bits: int, pairs: list, n: int,
                       anchor_idx: int) -> Tuple[tuple, int]:
    """The parts to place the animal by, and how many parts back that placement.

    A group is a set of detected parts in which every pair sits at its labelled
    distance. Every pair, not a chain in which each part agrees with the next:
    the long skip links tolerate half a body of error, so a chain let a part on
    a neighbouring animal — or an anchor pulled off its body — join through
    them while disagreeing with the parts beside it.

    The largest group wins. Equal groups are resolved towards those holding the
    anchor; if several remain, the parts they share are used; if they share
    nothing, the frame holds two different bodies and the animal is left
    unplaced rather than placed on a coin flip between them.
    """
    if n > 12:
        raise ValueError(f"{n} parts is too many to search every group of")
    best_size, tied = 0, []
    for members, member_bits, pair_bits in _part_sets(n):
        if len(members) < best_size:
            break
        if member_bits & det_bits != member_bits or pair_bits & agree_bits != pair_bits:
            continue
        best_size = len(members)
        tied.append(members)
    if not tied:
        return (), 0

    holding_anchor = [g for g in tied if anchor_idx in g]
    candidates = holding_anchor or tied
    if len(candidates) == 1:
        return candidates[0], best_size
    shared = tuple(sorted(set(candidates[0]).intersection(*candidates[1:])))
    if len(shared) >= MIN_SUPPORT or (holding_anchor and anchor_idx in shared):
        return shared, best_size
    return (), 0


def _anchor_weights(group: tuple, cumulative: np.ndarray, anchor_idx: int) -> np.ndarray:
    """Weights that read the anchor's position off a group of parts.

    The parts sit along the body at known distances, so fitting a straight line
    through the group in that coordinate and evaluating it at the anchor gives
    the anchor's position. With two parts this interpolates or extends the line;
    with more it is a least-squares fit, which also damps localisation noise.
    """
    if anchor_idx in group:
        return np.array([1.0 if i == anchor_idx else 0.0 for i in group])
    design = np.stack([np.ones(len(group)), cumulative[list(group)]], axis=1)
    return np.array([1.0, cumulative[anchor_idx]]) @ np.linalg.pinv(design)


def body_positions(tracks: np.ndarray, node_names: list, cfg: dict,
                   anchor_idx: Optional[int] = None,
                   tolerance: float = TOLERANCE,
                   expected: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Per frame and track: where the animal is, and how many parts agree on it.

    The animal is placed by the largest group of parts in which every pair sits
    at its labelled distance (see _group_for_pattern), and the anchor's position
    is read off that group. When no two parts agree, a detected anchor is used
    on its own and reported with a support of 1. Any other lone part is not:
    it sits somewhere along the body, so using it would move the animal by up
    to half a body length between frames and show up as speed that never was.

    Returns positions (frames, tracks, 2) with NaN where the animal has no
    position, and support (frames, tracks) counting the agreeing parts.
    """
    ti = anchor_idx if anchor_idx is not None else resolve_anchor(node_names, cfg)
    n_frames, n_tracks, n_nodes = tracks.shape[:3]
    if expected is None:
        expected, _ = expected_link_distances(node_names, cfg, tracks)
    cumulative = expected[0].copy()

    pairs = [(i, j) for i in range(n_nodes) for j in range(i + 1, n_nodes)]
    detected = ~np.isnan(tracks[:, :, :, 0])
    det_bits = np.zeros((n_frames, n_tracks), dtype=np.int64)
    for i in range(n_nodes):
        det_bits |= detected[:, :, i].astype(np.int64) << i

    agree_bits = np.zeros((n_frames, n_tracks), dtype=np.int64)
    for p, (i, j) in enumerate(pairs):
        gap = np.linalg.norm(tracks[:, :, i, :] - tracks[:, :, j, :], axis=-1)
        agree_bits |= _agrees(gap, expected[i, j], tolerance).astype(np.int64) << p

    positions = np.full((n_frames, n_tracks, 2), np.nan, dtype=np.float32)
    support = np.zeros((n_frames, n_tracks), dtype=np.int8)

    # Frames sharing a detection/agreement pattern share an answer, and there
    # are far fewer patterns than frames, so each one is solved once.
    keys = det_bits | (agree_bits << n_nodes)
    for key in np.unique(keys):
        where = keys == key
        group, agreeing = _group_for_pattern(int(key) & ((1 << n_nodes) - 1),
                                             int(key) >> n_nodes, pairs, n_nodes, ti)
        if not group:
            if int(key) >> ti & 1:
                positions[where] = tracks[:, :, ti, :][where]
                support[where] = 1
            continue
        weights = _anchor_weights(group, cumulative, ti)
        stacked = np.stack([tracks[:, :, i, :] for i in group], axis=-1)   # (F, T, 2, k)
        positions[where] = (stacked @ weights)[where]
        support[where] = agreeing

    return positions, support


def track_quality_report(positions: np.ndarray, support: np.ndarray,
                         expected: np.ndarray, fps: float,
                         track_names: Optional[list] = None) -> pd.DataFrame:
    """Per-track coverage, and the faults that post-processing cannot repair.

    Gaps are cheap: they are interpolated or held. What costs manual work is a
    second track on an animal another track already holds, and a position that
    jumps further than an animal can travel. Both are counted here so a session
    can be judged without a separate study.
    """
    n_frames, n_tracks = positions.shape[:2]
    body = float(expected[0, -1]) or 1.0
    placed = ~np.isnan(positions[:, :, 0])

    duplicate = np.zeros((n_frames, n_tracks), dtype=bool)
    for a in range(n_tracks):
        for b in range(a + 1, n_tracks):
            both = placed[:, a] & placed[:, b]
            close = np.zeros(n_frames, dtype=bool)
            close[both] = np.linalg.norm(
                positions[both, a, :] - positions[both, b, :], axis=-1) < 0.5 * body
            duplicate[close, b] = True

    rows = []
    for t in range(n_tracks):
        seen = placed[:, t]
        # Only frame-to-frame steps: across a gap an animal may legitimately
        # have walked a long way, and counting that made every gap a "jump".
        adjacent = np.flatnonzero(seen[1:] & seen[:-1])
        steps = np.linalg.norm(positions[adjacent + 1, t, :] - positions[adjacent, t, :], axis=-1)
        runs = np.diff(np.concatenate([[0], seen.astype(int), [0]]))
        starts, ends = np.flatnonzero(runs == 1), np.flatnonzero(runs == -1)
        lengths = ends - starts
        rows.append({
            "track": (track_names[t] if track_names and t < len(track_names) else f"track{t}"),
            "frames_placed": int(seen.sum()),
            "coverage": round(float(seen.mean()), 3),
            "mean_parts_agreeing": round(float(support[seen, t].mean()), 2) if seen.any() else 0.0,
            # Of the frames where the animal is placed, not of all frames.
            "heading_usable": round(float((support[seen, t] >= 3).mean()), 3) if seen.any() else 0.0,
            "anchor_only": int((support[:, t] == 1).sum()),
            "pieces": int(len(lengths)),
            "mean_piece_sec": round(float(lengths.mean() / fps), 2) if len(lengths) else 0.0,
            "duplicate_frames": int(duplicate[:, t].sum()),
            "jumps_over_2_bodies": int((steps > 2 * body).sum()),
        })
    return pd.DataFrame(rows)


# ══════════════════════════════════════════════════════════════════════════════
# Phase B: Chunk stitching (Hungarian on the body position at boundaries)
# ══════════════════════════════════════════════════════════════════════════════


def stitch_chunks(
    chunk_arrays: List[np.ndarray],
    node_names: list,
    max_animals: int = 8,
    max_link_dist: float = 150.0,
    anchor_idx: Optional[int] = None,
    expected: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Merge chunk arrays, harmonising track IDs via Hungarian at boundaries.

    Parameters
    ----------
    chunk_arrays : list of (n_frames, n_tracks, n_nodes, 2) arrays
    node_names : body-part names (shared across chunks)
    max_animals : hard cap on output tracks
    max_link_dist : px, max distance to accept a boundary match
    anchor_idx : node matched across boundaries; resolved if None
    expected : labelled distances between parts. Given them, the boundary is
        matched on each animal's body position, so an animal whose anchor is
        hidden in that one frame still carries its identity across. Without
        them the anchor is used alone, as before.

    Returns
    -------
    merged : (total_frames, max_animals, n_nodes, 2)
    """
    if not chunk_arrays:
        raise ValueError("No chunks to stitch")

    ti = anchor_idx if anchor_idx is not None else resolve_anchor(node_names, {})

    def boundary(frame_slice):
        if expected is None:
            return frame_slice[0, :, ti, :]
        return body_positions(frame_slice, node_names, {}, ti, expected=expected)[0][0]

    # Start with first chunk
    merged_chunks = [chunk_arrays[0]]

    for i in range(1, len(chunk_arrays)):
        prev = merged_chunks[-1]
        curr = chunk_arrays[i]

        # Last frame of prev, first frame of curr
        prev_pos = boundary(prev[-1:])   # (n_tracks_prev, 2)
        curr_pos = boundary(curr[:1])    # (n_tracks_curr, 2)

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

def _extract_fragments(tracks: np.ndarray, ti: int,
                       pos: Optional[np.ndarray] = None) -> list:
    """Extract contiguous fragments per track.

    A fragment runs while the animal has a position. With body positions given,
    that means while any two parts agree, so frames where only the anchor was
    hidden no longer cut a track in two.
    """
    n_frames, n_tracks = tracks.shape[:2]
    frags = []
    for t in range(n_tracks):
        valid = (~np.isnan(pos[:, t, 0]) if pos is not None
                 else ~np.isnan(tracks[:, t, ti, 0]))
        if not valid.any():
            continue
        runs = np.diff(np.concatenate([[0], valid.astype(int), [0]]))
        starts = np.where(runs == 1)[0]
        ends = np.where(runs == -1)[0]
        for s, e in zip(starts, ends):
            if e - s >= 2:
                frags.append({"track": t, "start": int(s), "end": int(e - 1)})
    return frags


def _heading(tracks: np.ndarray, frag: dict, ti: int, end: bool = True,
             pos: Optional[np.ndarray] = None) -> np.ndarray:
    """Compute heading direction at fragment start or end.

    Follows the body position when given one, so a fragment whose anchor
    flickers still has a direction to link on.
    """
    t = frag["track"]
    if end:
        f1 = max(frag["start"], frag["end"] - 5)
        f2 = frag["end"]
    else:
        f1 = frag["start"]
        f2 = min(frag["end"], frag["start"] + 5)
    window = (pos[f1:f2 + 1, t, :] if pos is not None
              else tracks[f1:f2 + 1, t, ti, :])
    valid = ~np.isnan(window[:, 0])
    if valid.sum() < 2:
        return np.array([0.0, 0.0])
    pts = window[valid]
    d = pts[-1] - pts[0]
    n = np.linalg.norm(d)
    return d / n if n > 1e-6 else np.array([0.0, 0.0])


def _continuation_cost(held: list, start: int, end: int, start_xy: np.ndarray,
                       end_xy: np.ndarray, empty_cost: float) -> float:
    """How far a chain would jump to continue the animal already in a slot.

    The distance from where that animal was last seen before the chain starts,
    and to where it is next seen after the chain ends, averaged over whichever
    exist. A slot holding nothing costs `empty_cost`, so a chain joins an animal
    that is close enough and otherwise takes a free slot.
    """
    jumps = []
    before = [h for h in held if h[1] < start]
    after = [h for h in held if h[0] > end]
    if before:
        jumps.append(np.linalg.norm(max(before, key=lambda h: h[1])[3] - start_xy))
    if after:
        jumps.append(np.linalg.norm(min(after, key=lambda h: h[0])[2] - end_xy))
    jumps = [j for j in jumps if np.isfinite(j)]
    return float(np.mean(jumps)) if jumps else float(empty_cost)


def global_stitch(
    tracks: np.ndarray,
    ti: int,
    max_gap: int = 30,
    max_dist: float = 200.0,
    heading_weight: float = 0.3,
    no_link_cost: float = 300.0,
    max_animals: int = 8,
    pos: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Link fragments into max_animals consistent tracks.

    With body positions given, fragments break only where the animal has no
    position at all, and the distance and heading costs follow the body rather
    than the anchor alone.
    """
    frags = _extract_fragments(tracks, ti, pos)
    if not frags:
        return tracks

    n_frags = len(frags)

    # Build cost matrix: frag_end → frag_start
    INF = 1e9
    cost = np.full((n_frags, n_frags), INF)

    # Fragments are cut where the animal has no position, so their ends must be
    # read the same way. Reading the anchor here while fragments were cut on the
    # body left every fragment ending on a hidden-anchor frame unlinkable.
    def place(frame, track):
        return pos[frame, track, :] if pos is not None else tracks[frame, track, ti, :]

    for i, fi in enumerate(frags):
        end_pos = place(fi["end"], fi["track"])
        end_head = _heading(tracks, fi, ti, end=True, pos=pos)

        for j, fj in enumerate(frags):
            if i == j:
                continue
            gap = fj["start"] - fi["end"]
            if gap < 1 or gap > max_gap:
                continue
            start_pos = place(fj["start"], fj["track"])

            if np.isnan(end_pos).any() or np.isnan(start_pos).any():
                continue

            dist = np.linalg.norm(end_pos - start_pos)
            if dist > max_dist:
                continue

            start_head = _heading(tracks, fj, ti, end=False, pos=pos)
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
    # What each slot already holds, as (start, end, start_xy, end_xy) per chain,
    # so a chain can go to the slot whose animal was last seen nearest to it.
    slot_chains = [[] for _ in range(max_animals)]
    dropped_chains = 0
    dropped_frames = 0

    for n_frames_held, spans, chain in chain_spans:
        first = min(chain, key=lambda k: frags[k]["start"])
        last = max(chain, key=lambda k: frags[k]["end"])
        start, end = frags[first]["start"], frags[last]["end"]
        start_xy = place(start, frags[first]["track"])
        end_xy = place(end, frags[last]["track"])

        # Any slot the chain does not collide with could hold it. Taking the
        # first such slot put a chain the linker could not join onto whichever
        # animal came first, swapping identities; take the one it continues.
        best_slot, best_cost = None, np.inf
        for slot in range(max_animals):
            if any(occupied[slot, s:e + 1].any() for s, e in spans):
                continue
            cost = _continuation_cost(slot_chains[slot], start, end, start_xy, end_xy,
                                      empty_cost=no_link_cost)
            if cost < best_cost:
                best_slot, best_cost = slot, cost
        if best_slot is None:
            dropped_chains += 1
            dropped_frames += n_frames_held
            continue

        for fi_idx in chain:
            frag = frags[fi_idx]
            s, e = frag["start"], frag["end"]
            out[s:e + 1, best_slot, :, :] = tracks[s:e + 1, frag["track"], :, :]
            occupied[best_slot, s:e + 1] = True
        slot_chains[best_slot].append((start, end, start_xy, end_xy))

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
) -> Tuple[np.ndarray, np.ndarray]:
    """Expand motion-shortened tracks back to original timeline.

    1. Place shortened frames at their original positions
    2. Forward-fill removed frames (animal hasn't moved)
    3. Linear interpolation for interior NaN gaps ≤ max_interp_frames

    Returns the tracks and, beside them, where each animal's position in each
    frame came from (see SOURCE_CODES): TRACKED where tracking placed it,
    INTERPOLATED where a short gap was filled between neighbouring positions,
    HELD where the last position was carried forward (the frames motion
    detection removed, and gaps too long to interpolate), and MISSING where
    there is no position at all. Everything downstream reads positions the same
    way, but a plot or a number that should only count what was really seen
    needs to tell them apart.
    """
    n_tracks, n_nodes = short_tracks.shape[1], short_tracks.shape[2]
    full = np.full((total_orig_frames, n_tracks, n_nodes, 2), np.nan, dtype=np.float32)

    for short_idx, orig_idx in short_to_orig.items():
        if short_idx < short_tracks.shape[0] and orig_idx < total_orig_frames:
            full[orig_idx] = short_tracks[short_idx]

    placed = _has_position(full)

    # Interpolate BEFORE forward-filling. Filling first leaves no interior
    # NaNs, so the interpolation below never ran and max_interp_frames was dead
    # configuration: every gap became a held position, reading as zero velocity
    # through the gap and then one large jump.
    _interpolate_gaps_rigid(full, max_interp_frames)
    interpolated = _has_position(full) & ~placed

    # Forward-fill the rest: frames motion detection removed, where nothing
    # moved by definition, plus gaps too long to interpolate.
    last_valid = np.full((n_tracks, n_nodes, 2), np.nan, dtype=np.float32)
    for f in range(total_orig_frames):
        frame = full[f]
        known = ~np.isnan(frame[:, :, 0])
        last_valid[known] = frame[known]
        missing = np.isnan(frame[:, :, 0])
        full[f][missing] = last_valid[missing]

    source = np.where(placed, TRACKED,
                      np.where(interpolated, INTERPOLATED,
                               np.where(_has_position(full), HELD, MISSING)))
    return full, source.astype(np.uint8)


def _has_position(tracks: np.ndarray) -> np.ndarray:
    """Frames and animals with at least one part placed, as (frames, animals)."""
    return np.any(~np.isnan(tracks[:, :, :, 0]), axis=2)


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
    positions: Optional[np.ndarray] = None,
    support: Optional[np.ndarray] = None,
) -> pd.DataFrame:
    """Per-frame position, velocity and freezing for every animal.

    Given body positions, an animal whose anchor is hidden or misplaced still
    has a position, taken from the parts that agree, instead of a gap. The
    `track{t}_parts` column records how many parts stood behind each position;
    1 means a single part with nothing to check it against.
    """
    ti = anchor_idx if anchor_idx is not None else resolve_anchor(node_names, {})
    n_frames, n_tracks = tracks.shape[:2]
    if positions is None:
        positions = tracks[:, :, ti, :]
    rows = []

    for f in range(n_frames):
        row = {"frame": f, "time_sec": f / fps}
        for t in range(n_tracks):
            pos = positions[f, t, :]
            if f > 0:
                prev = positions[f - 1, t, :]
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
            if support is not None:
                row[f"track{t}_parts"] = int(support[f, t])
        rows.append(row)

    return pd.DataFrame(rows)


# ══════════════════════════════════════════════════════════════════════════════
# Manual correction: export linked tracks, take edits back without re-linking
# ══════════════════════════════════════════════════════════════════════════════
#
# Order of work: tune tracking, repair what post-processing can, and correct by
# hand only what is left. So the hand pass edits the *linked* tracks, the ones
# every figure uses, with DIPLOMAT's light editor:
#
#   03 --stage link  →  diplomat tweak on correction/tracks_NNN.csv  →  03 --stage expand
#
# `--stage link` writes correction/tracks_NNN.csv per motion-shortened video in
# DIPLOMAT's own CSV layout, slot k = animal Ak. `tweak` saves its edits back
# into that file. `--stage expand` compares each file with what was exported:
# unedited, it behaves exactly as before; edited, it takes the file's tracks as
# the identities (linking is not idempotent, so re-linking could renumber the
# animals the person just fixed), keeps the earlier outputs as *.uncorrected.*,
# and writes correction/applied.csv so the edit is on the record.
#
# `diplomat interact` is different: it re-runs tracking on the raw state and
# writes over diplomat_predictions/motion_shortened_NNN.csv with no copy kept.
# The first time this script reads a tracking CSV it keeps it as
# motion_shortened_NNN.raw.csv (02 also writes one as it tracks), and says so
# whenever the CSV no longer matches that copy.

CORRECTION_DIR = "correction"
RAW_SUFFIX = ".raw.csv"
# A no-edit tweak save round-trips exactly; anything below this is not an edit.
EDIT_TOLERANCE_PX = 1e-3
# Outputs an applied correction replaces. The first application keeps these as
# <stem>.uncorrected<suffix>, so the uncorrected run stays comparable.
CORRECTED_OUTPUTS = ("stitched_shortened_tracks.h5", "full_length_tracks.h5",
                     "metrics_perframe.csv", "track_quality.csv",
                     "labelled_video.mp4")


def tracking_csvs(pred_dir: Path) -> List[Path]:
    """DIPLOMAT's tracking CSVs, without the raw copies kept beside them."""
    csvs = sorted(p for p in pred_dir.glob("motion_shortened_*.csv")
                  if not p.name.endswith(RAW_SUFFIX))
    if not csvs:
        # Older runs used a *.diplomat.csv suffix.
        csvs = sorted(pred_dir.glob("*.diplomat.csv"))
    return csvs


def raw_copy_path(csv_path: Path) -> Path:
    return csv_path.with_name(csv_path.name[:-len(".csv")] + RAW_SUFFIX)


def keep_raw_copy(csv_path: Path) -> bool:
    """Keep the tracker's own output once, and report when the CSV has changed.

    Returns True when the CSV differs from the raw copy, i.e. it was edited
    after tracking (normally by ``diplomat interact``).
    """
    raw = raw_copy_path(csv_path)
    if not raw.exists():
        shutil.copy2(csv_path, raw)
        log.info(f"  kept the tracker's output as {raw.name}")
        return False
    if raw.read_bytes() == csv_path.read_bytes():
        return False
    log.warning(f"  {csv_path.name} differs from {raw.name}: it was edited after "
                f"tracking (diplomat interact?). Using the edited file; the "
                f"tracker's own output is still in {raw.name}.")
    return True


def to_diplomat_frame(tracks: np.ndarray, node_names: list) -> pd.DataFrame:
    """Tracks in DIPLOMAT's CSV layout, the way DIPLOMAT itself writes them.

    Columns are (Body<k>, part, x|y|likelihood) with Body<k> = animal A<k>.
    DIPLOMAT never writes NaN: a part it did not find has likelihood 0 *and* a
    position. Exporting NaN instead makes `tweak` save (0, 0) with a NaN
    likelihood, which reads back as a phantom part in the image corner. So a
    missing part gets likelihood 0 at its last known position (the next known
    one before it is first seen; 0 if it never is).
    """
    n_frames, n_tracks, n_nodes, _ = tracks.shape
    present = ~np.isnan(tracks).any(axis=-1)                   # (F, T, N)
    flat = pd.DataFrame(tracks.reshape(n_frames, -1))
    filled = flat.ffill().bfill().fillna(0.0).to_numpy(np.float32)
    filled = filled.reshape(n_frames, n_tracks, n_nodes, 2)
    data = np.concatenate([filled, present[..., None].astype(np.float32)], axis=-1)
    columns = pd.MultiIndex.from_tuples(
        [(f"Body{t + 1}", node, coord)
         for t in range(n_tracks) for node in node_names
         for coord in ("x", "y", "likelihood")])
    return pd.DataFrame(data.reshape(n_frames, -1), columns=columns)


def _video_chunks(session_dir: Path) -> List[Path]:
    """The motion-shortened videos, found the way 02 finds them."""
    for d in (session_dir / "motion_chunks", session_dir / "videos", session_dir):
        chunks = sorted(d.glob("motion_shortened_*.avi"))
        if chunks:
            return chunks
    return []


def _same_tracks(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Per (frame, animal, part): True where a and b hold the same position."""
    a_nan, b_nan = np.isnan(a).any(axis=-1), np.isnan(b).any(axis=-1)
    with np.errstate(invalid="ignore"):
        close = (np.abs(a - b) <= EDIT_TOLERANCE_PX).all(axis=-1)
    return (a_nan & b_nan) | (~a_nan & ~b_nan & close)


def _correction_files(cdir: Path) -> List[Path]:
    return sorted(cdir.glob("tracks_*.csv"))


def read_corrections(session_dir: Path, node_names: list) -> Optional[dict]:
    """What correction/ holds, or None if nothing was exported there.

    Returns ``{"baseline", "tracks", "edited", "chunk_frames"}``: the tracks as
    exported, as they are now, and whether they differ beyond round-off.
    """
    cdir = session_dir / CORRECTION_DIR
    baseline_path = cdir / "baseline.npz"
    files = _correction_files(cdir)
    if not baseline_path.exists() or not files:
        return None
    with np.load(baseline_path) as z:
        baseline = z["tracks"]
        chunk_frames = [int(n) for n in z["chunk_frames"]]
        exported_nodes = [str(n) for n in z["node_names"]]
    if exported_nodes != list(node_names):
        raise ValueError(f"{CORRECTION_DIR}/ was exported with parts {exported_nodes}, "
                         f"the tracks now have {list(node_names)}")

    pieces = []
    for path in files:
        arr, nodes, _ = parse_diplomat_csv(path)
        if list(nodes) != list(node_names):
            raise ValueError(f"{path.name} has parts {list(nodes)}, expected {list(node_names)}")
        pieces.append(arr)
    tracks = np.concatenate(pieces, axis=0) if len(pieces) > 1 else pieces[0]
    if tracks.shape != baseline.shape:
        raise ValueError(f"{CORRECTION_DIR}/ holds tracks of shape {tracks.shape}, "
                         f"exported {baseline.shape}: an animal or frames were "
                         f"added or removed, which this step cannot reconcile")
    edited = not bool(_same_tracks(tracks, baseline).all())
    return {"baseline": baseline, "tracks": tracks, "edited": edited,
            "chunk_frames": chunk_frames}


def guard_correction(session_dir: Path, node_names: Optional[list], force: bool) -> None:
    """Refuse to re-link over hand edits, unless forced; then keep them aside.

    Re-linking writes new tracks and a fresh export, which would orphan an edit
    made against the old ones. With ``force`` the whole correction/ folder and
    the *.uncorrected.* outputs move to correction.<timestamp>/ first.
    """
    cdir = session_dir / CORRECTION_DIR
    if not cdir.exists():
        return
    edited = True                     # unreadable or mismatched: assume edits
    try:
        found = read_corrections(session_dir, node_names) if node_names else None
        edited = bool(found and found["edited"])
    except (ValueError, KeyError, OSError) as e:
        log.warning(f"  could not compare {CORRECTION_DIR}/ with its export: {e}")
    if not edited:
        return
    if not force:
        log.error(f"{CORRECTION_DIR}/ holds hand edits. Re-linking would orphan "
                  f"them. Run --stage expand to apply them, or add --force to "
                  f"re-link anyway (the edits are kept in a dated copy).")
        sys.exit(1)
    kept = session_dir / f"{CORRECTION_DIR}.{time.strftime('%Y%m%d-%H%M%S')}"
    shutil.move(str(cdir), str(kept))
    for name in CORRECTED_OUTPUTS:
        p = _uncorrected_path(session_dir / name)
        if p.exists():
            shutil.move(str(p), str(kept / p.name))
    log.warning(f"  --force: hand edits moved to {kept.name}/ before re-linking")


def export_for_correction(session_dir: Path, tracks: np.ndarray, node_names: list,
                          chunk_frames: List[int]) -> Path:
    """Write the linked tracks for `diplomat tweak`, one CSV per video."""
    cdir = session_dir / CORRECTION_DIR
    cdir.mkdir(exist_ok=True)
    for old in _correction_files(cdir):
        old.unlink()
    np.savez_compressed(cdir / "baseline.npz", tracks=tracks,
                        node_names=np.array(node_names),
                        chunk_frames=np.array(chunk_frames))

    videos = _video_chunks(session_dir)
    lines = [
        "Hand correction for this session",
        "================================",
        "",
        "Each tracks_NNN.csv holds the linked tracks of motion_shortened_NNN.avi,",
        "in DIPLOMAT's CSV layout. Body<k> in the file is animal A<k> everywhere",
        "else. Open one in DIPLOMAT's light editor; it saves back into the file:",
        "",
    ]
    start = 0
    for i, n in enumerate(chunk_frames):
        out = cdir / f"tracks_{i:03d}.csv"
        to_diplomat_frame(tracks[start:start + n], node_names).to_csv(out, index=False)
        start += n
        video = videos[i] if i < len(videos) else Path(f"motion_shortened_{i:03d}.avi")
        lines.append(f'  diplomat tweak -v "{video}" -c "{out}"')
    lines += [
        "",
        "Then apply the edits:",
        "",
        f'  python 03_post_processing.py "{session_dir}" --stage expand',
        "",
        "Unedited files change nothing. Edited ones are taken as they are, with no",
        "re-linking, so the animals keep the numbers you gave them. The outputs from",
        "before the edit are kept as *.uncorrected.*, and applied.csv lists what",
        "changed per animal and part.",
    ]
    (cdir / "README.txt").write_text("\n".join(lines) + "\n")
    log.info(f"  Saved: {CORRECTION_DIR}/ ({len(chunk_frames)} file(s) for diplomat tweak)")
    return cdir


def edits_table(before: np.ndarray, after: np.ndarray, node_names: list,
                track_names: list) -> pd.DataFrame:
    """Per animal and part: how many frames a correction moved, added, removed."""
    b_has = ~np.isnan(before).any(axis=-1)
    a_has = ~np.isnan(after).any(axis=-1)
    same = _same_tracks(before, after)
    rows = []
    for ti, animal in enumerate(track_names):
        for ni, part in enumerate(node_names):
            b, a, s = b_has[:, ti, ni], a_has[:, ti, ni], same[:, ti, ni]
            rows.append({
                "animal": animal, "part": part,
                "frames_changed": int((~s).sum()),
                "moved": int((b & a & ~s).sum()),
                "added": int((~b & a).sum()),
                "removed": int((b & ~a).sum()),
            })
    return pd.DataFrame(rows)


def _uncorrected_path(path: Path) -> Path:
    return path.with_name(f"{path.stem}.uncorrected{path.suffix}")


def keep_uncorrected(session_dir: Path) -> None:
    """Keep the outputs from before the first applied correction, once."""
    for name in CORRECTED_OUTPUTS:
        src = session_dir / name
        dst = _uncorrected_path(src)
        if src.exists() and not dst.exists():
            shutil.copy2(src, dst)
            log.info(f"  kept {dst.name}")


# ══════════════════════════════════════════════════════════════════════════════
# HDF5 I/O
# ══════════════════════════════════════════════════════════════════════════════

def save_h5(path: Path, tracks: np.ndarray, node_names: list, track_names: list = None,
            source: Optional[np.ndarray] = None,
            chunk_frames: Optional[List[int]] = None):
    """Save tracks to HDF5 in standard format.

    ``source`` is the (frames, animals) record of where each position came
    from, saved as ``position_source`` with the codes in its ``codes``
    attribute, so readers can separate what was tracked from what was filled.

    ``chunk_frames`` records how many frames each motion-shortened video
    contributed, so expansion can find each chunk's frame remap again later.
    """
    with h5py.File(path, "w") as f:
        if chunk_frames:
            f.attrs["chunk_frames"] = np.asarray(chunk_frames, dtype=np.int64)
        f.create_dataset("tracks", data=tracks, compression="gzip")
        f.create_dataset("node_names", data=np.array(node_names, dtype="S"))
        if track_names:
            f.create_dataset("track_names", data=np.array(track_names, dtype="S"))
        if source is not None:
            ds = f.create_dataset("position_source", data=source.astype(np.uint8),
                                  compression="gzip")
            ds.attrs["codes"] = np.array(
                [f"{code}={name}" for name, code in SOURCE_CODES.items()], dtype="S")


def load_h5(path: Path):
    """Read tracks back, for resuming after correction."""
    with h5py.File(path, "r") as f:
        tracks = f["tracks"][:]
        nodes = [n.decode() for n in f["node_names"][:]]
        names = ([t.decode() for t in f["track_names"][:]]
                 if "track_names" in f else
                 [f"track_{i}" for i in range(tracks.shape[1])])
    return tracks, nodes, names


def load_chunk_frames(path: Path) -> Optional[List[int]]:
    """Frames per motion-shortened video, as recorded when the tracks were linked."""
    with h5py.File(path, "r") as f:
        if "chunk_frames" in f.attrs:
            return [int(n) for n in f.attrs["chunk_frames"]]
    return None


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
        "--stage", choices=("link", "quality", "expand", "all"), default="all",
        help="link: stitch + link, export the linked tracks to correction/ for "
             "`diplomat tweak`, and stop on the motion-shortened timeline. "
             "('quality' is the old name.) expand: resume from "
             "stitched_shortened_tracks.h5, apply any edits made in "
             "correction/, and produce full-length tracks, metrics and video. "
             "all: both in one go, for runs with no correction step.")
    ap.add_argument("--force", action="store_true",
                    help="with link/all: re-link even though correction/ holds "
                         "hand edits; they are kept in correction.<timestamp>/")
    ap.add_argument("--video-source", type=Path, default=None)
    args = ap.parse_args()
    if args.stage == "quality":
        args.stage = "link"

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
            log.error(f"{stitched_path.name} not found — run --stage link first")
            sys.exit(1)
        stitched, node_names, track_names = load_h5(stitched_path)
        log.info(f"Resuming from {stitched_path.name}: shape {stitched.shape}")
        anchor_idx = resolve_anchor(node_names, cfg)
        # The frame remaps are per motion-shortened video, so expansion needs
        # each video's length. Tracks linked before that was recorded span one
        # video, the default, and are treated as a single chunk.
        chunk_frames = load_chunk_frames(stitched_path) or [stitched.shape[0]]

        found = read_corrections(sd, node_names)
        if found and found["edited"]:
            track_names = animal_names(stitched.shape[1])
            log.info(f"Applying hand edits from {CORRECTION_DIR}/ (no re-linking)")
            keep_uncorrected(sd)
            applied = edits_table(found["baseline"], found["tracks"], node_names,
                                  track_names)
            applied.to_csv(sd / CORRECTION_DIR / "applied.csv", index=False)
            changed = applied.groupby("animal")["frames_changed"].sum()
            log.info("  Animal-frames changed per part, summed: "
                     + ", ".join(f"{a} {n}" for a, n in changed.items()))
            stitched = found["tracks"]
            chunk_frames = found["chunk_frames"]
            save_h5(stitched_path, stitched, node_names, track_names,
                    np.where(_has_position(stitched), TRACKED, MISSING).astype(np.uint8),
                    chunk_frames)
            expected, _ = expected_link_distances(node_names, cfg, stitched)
            positions, support = body_positions(stitched, node_names, cfg, anchor_idx,
                                                expected=expected)
            track_quality_report(positions, support, expected, fps, track_names) \
                .to_csv(sd / "track_quality.csv", index=False)
            log.info("  Saved: corrected stitched_shortened_tracks.h5, track_quality.csv")
        elif found:
            log.info(f"  {CORRECTION_DIR}/ is unedited — nothing to apply")

        _expand_and_report(args, cfg, sd, stitched, chunk_frames, node_names,
                           track_names, max_interp, fps, freeze_thresh,
                           skip_video, anchor_idx)
        return

    # ── Phase A: Parse DIPLOMAT output ────────────────────────────────────
    pred_dir = sd / "diplomat_predictions"
    if not pred_dir.is_dir():
        log.error(f"No diplomat_predictions/ in {sd}")
        sys.exit(1)

    # Match output of 02_diplomat_track.py: motion_shortened_NNN.csv, not the
    # .raw.csv copies beside them.
    csvs = tracking_csvs(pred_dir)
    if not csvs:
        log.error("No tracking CSV files found in diplomat_predictions/")
        sys.exit(1)

    log.info(f"Phase A: Parsing {len(csvs)} DIPLOMAT CSV files")
    chunk_arrays = []
    node_names = None
    track_names = None

    for csv_path in csvs:
        keep_raw_copy(csv_path)
        arr, nodes, tracks_n = parse_diplomat_csv(csv_path)
        chunk_arrays.append(arr)
        if node_names is None:
            node_names = nodes
            track_names = tracks_n
        log.info(f"  {csv_path.name}: {arr.shape}")

    # Before anything is overwritten: hand edits made against the current
    # links must not be orphaned by re-linking.
    guard_correction(sd, node_names, args.force)

    anchor_idx = resolve_anchor(node_names, cfg)
    expected, geometry_source = expected_link_distances(node_names, cfg, chunk_arrays[0])
    log.info(f"Body geometry from {geometry_source}")

    # ── Phase B: Stitch chunks ────────────────────────────────────────────
    log.info(f"Phase B: Stitching {len(chunk_arrays)} chunks")
    stitched = stitch_chunks(
        chunk_arrays, node_names, max_animals, max_link_dist, anchor_idx, expected,
    )
    log.info(f"  Stitched shape: {stitched.shape}")

    # ── Phase C: Global fragment linking ──────────────────────────────────
    log.info("Phase C: Global fragment linking")
    positions, support = body_positions(stitched, node_names, cfg, anchor_idx,
                                        expected=expected)
    placed = ~np.isnan(positions[:, :, 0])
    log.info(f"  Placed {placed.mean():.1%} of animal-frames, "
             f"{np.mean(support[placed] >= 3) if placed.any() else 0:.1%} of those with a heading")
    stitched = global_stitch(
        stitched, anchor_idx, max_stitch_gap, stitch_dist, heading_weight,
        no_link_cost, max_animals, positions,
    )

    track_names = animal_names(stitched.shape[1])
    chunk_frames = [arr.shape[0] for arr in chunk_arrays]
    save_h5(sd / "stitched_shortened_tracks.h5", stitched, node_names, track_names,
            np.where(_has_position(stitched), TRACKED, MISSING).astype(np.uint8),
            chunk_frames)
    log.info("  Saved: stitched_shortened_tracks.h5")

    # Linking reorders tracks, so the report is built from the final ones.
    positions, support = body_positions(stitched, node_names, cfg, anchor_idx,
                                        expected=expected)
    quality = track_quality_report(positions, support, expected, fps, track_names)
    quality.to_csv(sd / "track_quality.csv", index=False)
    log.info("  Saved: track_quality.csv\n" + quality.to_string(index=False))

    export_for_correction(sd, stitched, node_names, chunk_frames)

    if args.stage == "link":
        log.info(f"Stage 'link' complete — tracks are on the motion-shortened "
                 f"timeline. To correct by hand, see {CORRECTION_DIR}/README.txt; "
                 f"then run --stage expand.")
        return

    _expand_and_report(args, cfg, sd, stitched, chunk_frames, node_names,
                       track_names, max_interp, fps, freeze_thresh,
                       skip_video, anchor_idx)



def _expand_and_report(args, cfg, sd, stitched, chunk_frames, node_names,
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
    # Tracks saved before the lab's names were used carry DIPLOMAT's Body1..BodyN.
    track_names = animal_names(stitched.shape[1])
    remaps = load_frame_remaps(sd)
    if not remaps:
        log.warning("No frame_remap CSVs found — skipping expansion")
        full = stitched
        source = np.where(_has_position(full), TRACKED, MISSING).astype(np.uint8)
    else:
        short_to_orig = _build_short_to_orig(remaps, list(chunk_frames))
        total_frames = _get_total_orig_frames(sd)
        if total_frames == 0:
            total_frames = max(short_to_orig.values()) + 1 if short_to_orig else stitched.shape[0]
        full, source = reconstruct_full_timeline(stitched, short_to_orig, total_frames,
                                                 max_interp)

    save_h5(sd / "full_length_tracks.h5", full, node_names, track_names, source)
    log.info(f"  Saved: full_length_tracks.h5 — shape {full.shape}")
    placed = source.size - int(np.sum(source == MISSING))
    if placed:
        log.info("  Positions: "
                 + ", ".join(f"{name} {100 * int(np.sum(source == code)) / source.size:.0f}%"
                             for name, code in SOURCE_CODES.items()))

    # ── Metrics ───────────────────────────────────────────────────────────
    log.info("Computing per-frame metrics")
    expected, _ = expected_link_distances(node_names, cfg, full)
    positions, support = body_positions(full, node_names, cfg, anchor_idx,
                                        expected=expected)
    metrics_df = compute_basic_metrics(full, node_names, fps, freeze_thresh,
                                       anchor_idx, positions, support)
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
