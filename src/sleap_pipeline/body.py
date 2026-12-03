"""Where an animal is, and which way it faces, from the parts that agree.

Ported from the DIPLOMAT workflow scripts (``workflow_scripts/
03_post_processing.py`` and its analysis notebook), where it was developed and
measured on the 5-node recording_rl sessions.

The anchor alone used to decide where an animal was, so a hidden or misplaced
anchor lost the animal even when the other parts sat in a perfectly good body,
and a part dragged onto a neighbour took the animal's position with it. The
parts are tracked for redundancy: any two of them at their labelled distance
from each other place the body, and the anchor's position follows from the
labelled geometry. Three parts spanning the body also give a heading. A part
that disagrees with the rest is ignored rather than trusted.

Geometry
--------
The parts used are ``tracking.body_chain``: the parts along the body axis,
front to back (default: every node, in skeleton order). Expected distances
between them come from ``tracking.part_distances`` or DIPLOMAT's
``CreateSkeleton.part_weights`` (the labelled distances tracking itself was
given), and otherwise from the medians of the tracks, which is weaker: a body
split across two animals is consistent with itself and drags its own median.
"""

from __future__ import annotations

import json
import logging
from functools import lru_cache
from itertools import combinations
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

TOLERANCE = 0.5      # a distance may shrink to half its labelled value and agree
# Bodies bend and foreshorten, so distances between parts shrink a lot, but they
# do not stretch: allowing +50% on the long links let parts of a neighbouring
# animal agree with this one (head to tail could read 91 px on a 61 px body).
STRETCH = 0.25       # ... but may only grow by a quarter
NOISE_PX = 8.0       # ... or by this much, whichever is more, for localisation error
MIN_SUPPORT = 2      # parts that must agree before a position is trusted
HEADING_MIN_PARTS = 3  # parts spanning the body needed for a heading
MAX_PARTS = 12       # every subset is searched, so this bounds the cost


def animal_names(n_tracks: int) -> List[str]:
    """A1..An, the names the animals are called in the lab.

    DIPLOMAT names its tracks Body1..BodyN and SLEAP track_0..; every output of
    the pipeline uses these instead, so figures and tables match how an
    experiment is described.
    """
    return [f"A{i + 1}" for i in range(n_tracks)]


# ── Which parts, and which one stands for the animal ──────────────────────────

def body_chain(node_names: Sequence[str], cfg: dict) -> List[int]:
    """Indices of the parts on the body axis, front to back."""
    names = list(node_names)
    wanted = (cfg.get("tracking", {}) or {}).get("body_chain")
    if not wanted:
        return list(range(len(names)))
    chain = [names.index(n) for n in wanted if n in names]
    missing = [n for n in wanted if n not in names]
    if missing:
        log.warning(f"tracking.body_chain names parts the tracks do not have: {missing}")
    if len(chain) < MIN_SUPPORT:
        log.warning("tracking.body_chain leaves fewer than two tracked parts; "
                    "using every node instead")
        return list(range(len(names)))
    return chain


def _model_anchor_part(model_dir) -> Optional[str]:
    """The anchor_part a sleap-nn model was trained around, if it recorded one."""
    if not model_dir:
        return None
    try:
        import yaml
        path = Path(model_dir) / "training_config.yaml"
        if not path.exists():
            path = Path(model_dir) / "training_config.json"
        if not path.exists():
            return None
        text = path.read_text()
        tree = yaml.safe_load(text) if path.suffix == ".yaml" else json.loads(text)
    except Exception:
        return None
    # The key sits at different depths in centroid and centered-instance
    # configs, so search rather than index.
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


def _model_dirs(cfg: dict) -> List[str]:
    dirs = []
    for section in ("diplomat", "sleap_inference"):
        sec = cfg.get(section, {}) or {}
        for key in ("instance_model", "centroid_model"):
            if sec.get(key):
                dirs.append(sec[key])
        dirs.extend(m for m in (sec.get("models") or []) if m)
    return dirs


def resolve_anchor(node_names: Sequence[str], cfg: dict) -> int:
    """Index of the part positions are reported at.

    Tried in order: ``tracking.anchor_node``; the ``anchor_part`` the models
    were trained around, which is the point the models themselves treat as the
    body centre; the legacy ``tracking.node_thorax`` / "thorax"; and the middle
    of the body chain. Anything past the first choice is logged. Falling back
    to part 0, as the pipeline used to, reports the head as the animal's
    position on a head-first skeleton.
    """
    names = list(node_names)
    tc = cfg.get("tracking", {}) or {}
    candidates = []
    if tc.get("anchor_node"):
        candidates.append((str(tc["anchor_node"]), "tracking.anchor_node"))
    for model in _model_dirs(cfg):
        part = _model_anchor_part(model)
        if part:
            candidates.append((part, f"anchor_part of {Path(model).name}"))
    candidates.append((str(tc.get("node_thorax") or "thorax"), "legacy default"))

    for name, source in candidates:
        if name in names:
            if source != "tracking.anchor_node":
                log.info(f"Anchor node: {name} ({source})")
            return names.index(name)
        if source != "legacy default":
            log.warning(f"Anchor '{name}' from {source} is not one of the tracked "
                        f"nodes {names}")

    chain = body_chain(names, cfg)
    mid = chain[len(chain) // 2]
    log.warning(f"No anchor node resolved; using the middle of the body chain, "
                f"'{names[mid]}'. Set tracking.anchor_node in the config.")
    return mid


# ── Expected geometry ────────────────────────────────────────────────────────

def _configured_distances(cfg: dict) -> Optional[list]:
    """Labelled part distances: tracking.part_distances, else DIPLOMAT's."""
    given = (cfg.get("tracking", {}) or {}).get("part_distances")
    if given:
        return given
    settings = (cfg.get("diplomat", {}) or {}).get("predictor_settings", {}) or {}
    for entry in settings.get("full_passes", []) or []:
        if (isinstance(entry, (list, tuple)) and len(entry) == 2
                and entry[0] == "CreateSkeleton"):
            return (entry[1] or {}).get("part_weights")
    return None


def expected_distances(node_names: Sequence[str], cfg: dict,
                       tracks: Optional[np.ndarray] = None,
                       chain: Optional[List[int]] = None,
                       ) -> Tuple[np.ndarray, str]:
    """Expected pixel distance between every pair of parts on the body chain.

    Returns an (n_chain, n_chain) matrix, ordered as ``chain``, and where the
    numbers came from. Distances not given directly are taken along the chain,
    so c1-c3 is c1-c2 plus c2-c3.
    """
    names = list(node_names)
    chain = chain if chain is not None else body_chain(names, cfg)
    n = len(chain)
    pos = {names[k]: i for i, k in enumerate(chain)}
    given = np.full((n, n), np.nan, dtype=np.float64)
    source = "labelled distances in the config"

    for a, b, dist in _configured_distances(cfg) or []:
        if a in pos and b in pos:
            given[pos[a], pos[b]] = given[pos[b], pos[a]] = float(dist)

    links = np.array([given[i, i + 1] for i in range(n - 1)], dtype=np.float64)
    if np.isnan(links).any():
        if tracks is None:
            raise ValueError(
                "No labelled part distances in the config and no tracks to "
                "measure: cannot tell which parts belong to one body.")
        source = "medians of these tracks (no labelled distances in the config)"
        for i in range(n - 1):
            if np.isnan(links[i]):
                seg = np.linalg.norm(tracks[:, :, chain[i], :]
                                     - tracks[:, :, chain[i + 1], :], axis=-1)
                with np.errstate(all="ignore"):
                    links[i] = np.nanmedian(seg) if np.isfinite(seg).any() else np.nan
        if np.isnan(links).any():
            raise ValueError("Could not measure the distance between neighbouring parts.")

    cumulative = np.concatenate([[0.0], np.cumsum(links)])
    expected = np.abs(cumulative[:, None] - cumulative[None, :])
    known = ~np.isnan(given)
    expected[known] = given[known]
    np.fill_diagonal(expected, 0.0)
    return expected, source


# ── Placement ────────────────────────────────────────────────────────────────

def _agrees(gap: np.ndarray, expected: float, tolerance: float = TOLERANCE) -> np.ndarray:
    """Whether measured part distances fit the labelled one; False where unmeasured."""
    lower = expected * (1.0 - tolerance)
    upper = expected + max(STRETCH * expected, NOISE_PX)
    with np.errstate(invalid="ignore"):
        return np.where(np.isnan(gap), False, (gap >= lower) & (gap <= upper))


@lru_cache(maxsize=None)
def _part_sets(n: int) -> tuple:
    """Every set of MIN_SUPPORT or more parts, largest first, with its pair bits."""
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


def _group_for_pattern(det_bits: int, agree_bits: int, n: int,
                       anchor: int) -> Tuple[tuple, int]:
    """The parts to place the animal by, and how many parts back it.

    A group is a set of detected parts in which *every pair* sits at its
    labelled distance; a chain in which each part agrees only with the next let
    a part on a neighbouring animal join through the long skip links. The
    largest group wins; ties go to groups holding the anchor; if several remain
    the parts they share are used, and if they share nothing the frame holds
    two different bodies and the animal is left unplaced rather than placed on
    a coin flip.
    """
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
    holding_anchor = [g for g in tied if anchor in g]
    candidates = holding_anchor or tied
    if len(candidates) == 1:
        return candidates[0], best_size
    shared = tuple(sorted(set(candidates[0]).intersection(*candidates[1:])))
    if len(shared) >= MIN_SUPPORT or (holding_anchor and anchor in shared):
        return shared, best_size
    return (), 0


def body_pose(tracks: np.ndarray, node_names: Sequence[str], cfg: dict,
              anchor_idx: Optional[int] = None,
              expected: Optional[np.ndarray] = None,
              tolerance: float = TOLERANCE,
              ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per frame and animal: position, heading and how many parts agree.

    The animal is placed by the largest group of body-chain parts in which
    every pair sits at its labelled distance, by fitting a straight line along
    the body axis through the group and reading it off at the anchor. When no
    two parts agree, a detected anchor is used on its own (support 1). Any
    other lone part is not: it sits somewhere along the body, so using it would
    move the animal by up to half a body length between frames.

    The heading is the fitted body axis, pointing from the back of the chain to
    the front, when at least HEADING_MIN_PARTS parts agree.

    Returns
    -------
    positions : (frames, animals, 2), NaN where the animal has no position
    headings  : (frames, animals, 2) unit vectors, NaN where unknown
    support   : (frames, animals) int8, agreeing parts behind the position
    """
    names = list(node_names)
    chain = body_chain(names, cfg)
    anchor = anchor_idx if anchor_idx is not None else resolve_anchor(names, cfg)
    sub = tracks[:, :, chain, :]
    n_frames, n_animals, n = sub.shape[:3]
    if n > MAX_PARTS:
        raise ValueError(f"{n} body-chain parts is too many to search every group "
                         f"of; set tracking.body_chain to the parts along the axis")
    if expected is None:
        expected, _ = expected_distances(names, cfg, tracks, chain)
    cumulative = expected[0].copy()

    # The anchor may be off the chain (a centroid part, say); then it is placed
    # at the chain's middle and only used when it was detected itself.
    a_in_chain = chain.index(anchor) if anchor in chain else None

    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    detected = ~np.isnan(sub[..., 0])
    det_bits = np.zeros((n_frames, n_animals), dtype=np.int64)
    for i in range(n):
        det_bits |= detected[:, :, i].astype(np.int64) << i
    agree_bits = np.zeros((n_frames, n_animals), dtype=np.int64)
    for p, (i, j) in enumerate(pairs):
        gap = np.linalg.norm(sub[:, :, i, :] - sub[:, :, j, :], axis=-1)
        agree_bits |= _agrees(gap, expected[i, j], tolerance).astype(np.int64) << p

    positions = np.full((n_frames, n_animals, 2), np.nan, dtype=np.float32)
    headings = np.full((n_frames, n_animals, 2), np.nan, dtype=np.float32)
    support = np.zeros((n_frames, n_animals), dtype=np.int8)
    anchor_xy = tracks[:, :, anchor, :]
    anchor_seen = ~np.isnan(anchor_xy[..., 0])
    a_coord = cumulative[a_in_chain] if a_in_chain is not None else cumulative[n // 2]

    # Frames sharing a detection/agreement pattern share an answer, and there
    # are far fewer patterns than frames, so each one is solved once.
    keys = det_bits | (agree_bits << n)
    for key in np.unique(keys):
        where = keys == key
        group, agreeing = _group_for_pattern(
            int(key) & ((1 << n) - 1), int(key) >> n, n,
            a_in_chain if a_in_chain is not None else -1)
        if not group:
            lone = where & anchor_seen
            positions[lone] = anchor_xy[lone]
            support[lone] = 1
            continue
        stacked = np.stack([sub[:, :, i, :] for i in group], axis=-1)   # (F, A, 2, k)
        design = np.stack([np.ones(len(group)), cumulative[list(group)]], axis=1)
        pinv = np.linalg.pinv(design)                                   # (2, k)
        if a_in_chain is not None and a_in_chain in group:
            weights = np.array([1.0 if i == a_in_chain else 0.0 for i in group])
        else:
            weights = np.array([1.0, a_coord]) @ pinv
        positions[where] = (stacked @ weights)[where]
        support[where] = agreeing
        if agreeing >= HEADING_MIN_PARTS:
            # Row 1 of the fit is the step per unit of body length, pointing
            # from the front of the chain towards the back: facing is opposite.
            facing = -(stacked @ pinv[1])
            norm = np.linalg.norm(facing, axis=-1, keepdims=True)
            unit = np.where(norm > 1e-6, facing / np.maximum(norm, 1e-6), np.nan)
            headings[where] = unit[where]

    return positions, headings, support


def body_positions(tracks: np.ndarray, node_names: Sequence[str], cfg: dict,
                   anchor_idx: Optional[int] = None,
                   expected: Optional[np.ndarray] = None,
                   ) -> Tuple[np.ndarray, np.ndarray]:
    """Positions and support only; see :func:`body_pose`."""
    pos, _, support = body_pose(tracks, node_names, cfg, anchor_idx, expected)
    return pos, support


# ── Quality ──────────────────────────────────────────────────────────────────

def track_quality_report(positions: np.ndarray, support: np.ndarray,
                         expected: np.ndarray, fps: float,
                         track_names: Optional[Sequence[str]] = None) -> pd.DataFrame:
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
        steps = np.linalg.norm(positions[adjacent + 1, t, :]
                               - positions[adjacent, t, :], axis=-1)
        runs = np.diff(np.concatenate([[0], seen.astype(int), [0]]))
        lengths = np.flatnonzero(runs == -1) - np.flatnonzero(runs == 1)
        rows.append({
            "track": (track_names[t] if track_names and t < len(track_names)
                      else f"track{t}"),
            "frames_placed": int(seen.sum()),
            "coverage": round(float(seen.mean()), 3) if n_frames else 0.0,
            "mean_parts_agreeing": (round(float(support[seen, t].mean()), 2)
                                    if seen.any() else 0.0),
            # Of the frames where the animal is placed, not of all frames.
            "heading_usable": (round(float((support[seen, t] >= HEADING_MIN_PARTS).mean()), 3)
                               if seen.any() else 0.0),
            "anchor_only": int((support[:, t] == 1).sum()),
            "pieces": int(len(lengths)),
            "mean_piece_sec": round(float(lengths.mean() / fps), 2) if len(lengths) else 0.0,
            "duplicate_frames": int(duplicate[:, t].sum()),
            "jumps_over_2_bodies": int((steps > 2 * body).sum()),
        })
    return pd.DataFrame(rows)
