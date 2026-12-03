"""Track stitching: chunk ID harmonisation, global fragment linking, interpolation."""

import logging
import warnings
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.interpolate import interp1d
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from sleap_pipeline.utils import node_idx


# ── Chunk ID harmonisation ───────────────────────────────────────────────────

def harmonise_ids(last_frame: np.ndarray, first_frame: np.ndarray,
                  node_names: list, max_dist: float,
                  anchor_idx: Optional[int] = None) -> dict:
    """Match track IDs at a chunk boundary using Hungarian assignment.

    Parameters
    ----------
    last_frame, first_frame : ndarray, shape (n_tracks, n_nodes, 2)
        Median positions over a short window at the boundary.
    node_names : list of str
    max_dist : float
        Maximum distance to accept a match.
    anchor_idx : int, optional
        Node matched across the boundary (see ``body.resolve_anchor``);
        "thorax" or the middle node when not given.

    Returns
    -------
    dict
        ``{prev_track_id: curr_track_id}`` mapping.
    """
    ti = (anchor_idx if anchor_idx is not None
          else node_names.index("thorax") if "thorax" in node_names
          else len(node_names) // 2)
    prev_cent = last_frame[:, ti, :]
    curr_cent = first_frame[:, ti, :]
    pv = ~np.isnan(prev_cent[:, 0])
    cv = ~np.isnan(curr_cent[:, 0])
    vp, vc = prev_cent[pv], curr_cent[cv]
    if len(vp) == 0 or len(vc) == 0:
        return {}
    dists = cdist(vp, vc)
    row_ind, col_ind = linear_sum_assignment(dists)
    prev_ids = np.where(pv)[0]
    curr_ids = np.where(cv)[0]
    mapping: dict = {}
    for r, c in zip(row_ind, col_ind):
        if dists[r, c] < max_dist:
            mapping[int(prev_ids[r])] = int(curr_ids[c])
    return mapping


# ── ChunkMerger ──────────────────────────────────────────────────────────────

class ChunkMerger:
    """Merge multiple SLEAP prediction chunks with track ID harmonisation."""

    def __init__(self, cfg: dict, node_names_hint=None) -> None:
        self.cfg = cfg
        self._node_names_hint = node_names_hint
        self._max_animals = cfg["tracking"]["max_real_animals"]
        self._max_link_dist = cfg["chunk_matching"]["max_link_dist"]

    def merge_from_arrays(self, chunk_arrays: List[dict],
                          ) -> Tuple[np.ndarray, List[str], dict]:
        """Merge pre-loaded chunk arrays.

        Parameters
        ----------
        chunk_arrays : list of dict
            Each dict has keys ``"data"`` (ndarray), ``"nodes"`` (list[str]).

        Returns
        -------
        merged : ndarray, shape (total_frames, max_animals, n_nodes, 2)
        canonical_nodes : list of str
        merge_stats : dict
            n_boundaries: total chunk boundary count
            n_links_made: boundaries where at least one track pair was matched
            n_links_failed: boundaries where mapping was empty (includes
                degenerate all-NaN boundaries — not all are true link failures)
        """
        if not chunk_arrays:
            raise ValueError("No chunks to merge.")

        # Determine canonical node set
        all_nodes: List[str] = []
        gmax = self._max_animals
        for ch in chunk_arrays:
            for nd in ch["nodes"]:
                if nd not in all_nodes:
                    all_nodes.append(nd)
            gmax = max(gmax, ch["data"].shape[1])
        if self._node_names_hint:
            all_nodes = self._node_names_hint

        n_nodes = len(all_nodes)
        merged_arrays: List[np.ndarray] = []
        prev_data = None
        anchor_idx = None
        merge_stats = {"n_boundaries": 0, "n_links_made": 0, "n_links_failed": 0}

        for chunk_info in chunk_arrays:
            data = chunk_info["data"]
            nodes = chunk_info["nodes"]
            F, T, N, D = data.shape

            # Align nodes to canonical set
            aligned = np.full((F, T, n_nodes, D), np.nan, dtype=data.dtype)
            for li, nm in enumerate(nodes):
                if nm in all_nodes:
                    aligned[:, :, all_nodes.index(nm), :] = data[:, :, li, :]
            data = aligned

            # Pad tracks to gmax
            if T < gmax:
                pad = np.full((F, gmax - T, n_nodes, D), np.nan, dtype=data.dtype)
                data = np.concatenate([data, pad], axis=1)

            # Harmonise IDs with previous chunk
            if prev_data is not None:
                window = min(10, prev_data.shape[0], data.shape[0])
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    prev_med = np.nanmedian(prev_data[-window:], axis=0)
                    next_med = np.nanmedian(data[:window], axis=0)
                if anchor_idx is None:
                    from sleap_pipeline.body import resolve_anchor
                    anchor_idx = resolve_anchor(all_nodes, self.cfg)
                mapping = harmonise_ids(prev_med, next_med,
                                        all_nodes, self._max_link_dist,
                                        anchor_idx=anchor_idx)
                merge_stats["n_boundaries"] += 1
                # mapping is truthy if at least one track pair was linked;
                # empty mapping covers both all-NaN chunks and true link failures
                if mapping:
                    merge_stats["n_links_made"] += 1
                else:
                    merge_stats["n_links_failed"] += 1
                reordered = np.full_like(data, np.nan)
                claimed: set = set()
                for prev_id, curr_id in mapping.items():
                    reordered[:, prev_id] = data[:, curr_id]
                    claimed.add(prev_id)
                matched_curr = set(mapping.values())
                free_dest = [s for s in range(gmax) if s not in claimed]
                fi = 0
                for curr_id in range(gmax):
                    if curr_id not in matched_curr and fi < len(free_dest):
                        reordered[:, free_dest[fi]] = data[:, curr_id]
                        fi += 1
                data = reordered

            prev_data = data
            merged_arrays.append(data)

        full = np.concatenate(merged_arrays, axis=0)
        logging.info(f"Merged array shape: {full.shape}")
        return full, all_nodes, merge_stats


# ── GlobalStitcher ───────────────────────────────────────────────────────────

_INF = 1e9


class GlobalStitcher:
    """Link track fragments into consistent animals, then pack them into slots.

    Ported from the DIPLOMAT workflow scripts, where it replaced an earlier
    version of this class that treated each input track as one fragment from
    its first detection to its last. On DIPLOMAT output, whose body slots span
    the whole video, that meant almost nothing was ever linked, and keeping the
    largest N chains discarded the rest.

    1. Every animal is placed by the parts that agree (:mod:`sleap_pipeline.body`),
       so a frame where only the anchor is hidden does not cut a track.
    2. Fragments are the runs of placed frames, at least two frames long.
    3. Fragment ends are linked by globally optimal assignment on distance plus
       a heading penalty, with a cost for leaving an end unlinked (the
       augmented matrix of Jaqaman et al. 2008).
    4. Chains are packed into ``max_real_animals`` slots, largest first. A
       chain goes to a slot whose frames it does not collide with, choosing the
       slot whose animal was last seen nearest to it; taking the first free
       slot put a chain the linker could not join onto whichever animal came
       first, swapping identities.
    """

    def __init__(self, node_names: List[str], cfg: dict) -> None:
        from sleap_pipeline.body import resolve_anchor

        self.node_names = list(node_names)
        self.cfg = cfg
        self._max_animals = cfg["tracking"]["max_real_animals"]
        self._max_gap = cfg["stitching"]["max_stitch_gap"]
        self._dist_thresh = cfg["stitching"]["stitch_dist_thresh"]
        self._head_weight = float(cfg["stitching"]["heading_weight"])
        if self._head_weight > 1.0:
            # Configs written before the port gave this in pixels.
            converted = self._head_weight / max(self._dist_thresh, 1e-6)
            logging.warning(
                f"stitching.heading_weight {self._head_weight} reads as the old "
                f"pixel weight; using {converted:.3f} of stitch_dist_thresh. "
                f"Set it to a value in 0-1.")
            self._head_weight = converted
        self._no_link = cfg["stitching"]["no_link_cost"]
        self._anchor = resolve_anchor(self.node_names, cfg)

    # ── public ──

    def stitch(self, tracks: np.ndarray, positions: np.ndarray = None
               ) -> Tuple[np.ndarray, dict]:
        """Linked tracks ``(F, max_animals, N, 2)`` and linking statistics.

        ``positions`` are per-frame body positions ``(F, T, 2)``; computed from
        the tracks when not given.
        """
        pieces, stats = self._assign(tracks, positions)
        out = np.full((tracks.shape[0], self._max_animals) + tracks.shape[2:],
                      np.nan, dtype=tracks.dtype)
        for slot, src, s, e in pieces:
            out[s:e + 1, slot] = tracks[s:e + 1, src]
        return out, stats

    def stitch_plan(self, tracks: np.ndarray, positions: np.ndarray = None,
                    return_stats: bool = False):
        """Where each output slot's data comes from, per frame.

        An ``(n_frames, max_animals)`` array of source track ids, -1 where the
        slot is empty: the same assignment :meth:`stitch` applies, as
        provenance rather than copied data. With ``return_stats``, also the
        linking statistics :meth:`stitch` returns.
        """
        pieces, stats = self._assign(tracks, positions)
        plan = np.full((tracks.shape[0], self._max_animals), -1, dtype=np.int64)
        for slot, src, s, e in pieces:
            plan[s:e + 1, slot] = src
        return (plan, stats) if return_stats else plan

    # ── internals ──

    def _positions(self, tracks):
        from sleap_pipeline.body import body_positions
        try:
            pos, _ = body_positions(tracks, self.node_names, self.cfg, self._anchor)
            return pos
        except ValueError as exc:
            # No geometry to judge agreement by (e.g. a lone part): fall back to
            # the anchor alone, as the stitcher always used to.
            logging.warning(f"Body placement unavailable ({exc}); linking on the anchor")
            return tracks[:, :, self._anchor, :].astype(np.float32)

    @staticmethod
    def _fragments(pos):
        frags = []
        for t in range(pos.shape[1]):
            valid = ~np.isnan(pos[:, t, 0])
            if not valid.any():
                continue
            runs = np.diff(np.concatenate([[0], valid.astype(int), [0]]))
            for s, e in zip(np.flatnonzero(runs == 1), np.flatnonzero(runs == -1)):
                if e - s >= 2:
                    frags.append({"track": t, "start": int(s), "end": int(e - 1)})
        return frags

    @staticmethod
    def _heading(pos, frag, end):
        t = frag["track"]
        if end:
            f1, f2 = max(frag["start"], frag["end"] - 5), frag["end"]
        else:
            f1, f2 = frag["start"], min(frag["end"], frag["start"] + 5)
        window = pos[f1:f2 + 1, t, :]
        pts = window[~np.isnan(window[:, 0])]
        if len(pts) < 2:
            return np.zeros(2)
        d = pts[-1] - pts[0]
        n = np.linalg.norm(d)
        return d / n if n > 1e-6 else np.zeros(2)

    def _cost_matrix(self, pos, frags):
        n = len(frags)
        cost = np.full((n, n), _INF)
        for i, fi in enumerate(frags):
            end_xy = pos[fi["end"], fi["track"]]
            end_head = self._heading(pos, fi, end=True)
            for j, fj in enumerate(frags):
                if i == j:
                    continue
                gap = fj["start"] - fi["end"]
                if gap < 1 or gap > self._max_gap:
                    continue
                start_xy = pos[fj["start"], fj["track"]]
                dist = float(np.linalg.norm(end_xy - start_xy))
                if not np.isfinite(dist) or dist > self._dist_thresh:
                    continue
                cos_sim = float(np.dot(end_head, self._heading(pos, fj, end=False)))
                # Dimensionless weight, scaled to distance by the threshold.
                cost[i, j] = dist + self._head_weight * (1 - cos_sim) / 2 * self._dist_thresh
        aug = np.full((2 * n, 2 * n), _INF)
        aug[:n, :n] = cost
        idx = np.arange(n)
        aug[idx, n + idx] = self._no_link
        aug[n + idx, idx] = self._no_link
        aug[n:, n:] = np.where(cost < _INF, 0.0, _INF).T
        return aug

    @staticmethod
    def _chains(frags, links):
        chains, assigned = [], set()
        for i in range(len(frags)):
            if i in assigned:
                continue
            chain, cur = [i], i
            assigned.add(i)
            while cur in links and links[cur] not in assigned:
                cur = links[cur]
                chain.append(cur)
                assigned.add(cur)
            chains.append(chain)
        return chains

    @staticmethod
    def _continuation_cost(held, start, end, start_xy, end_xy, empty_cost):
        """How far a chain would jump to continue the animal already in a slot."""
        jumps = []
        before = [h for h in held if h[1] < start]
        after = [h for h in held if h[0] > end]
        if before:
            jumps.append(np.linalg.norm(max(before, key=lambda h: h[1])[3] - start_xy))
        if after:
            jumps.append(np.linalg.norm(min(after, key=lambda h: h[0])[2] - end_xy))
        jumps = [j for j in jumps if np.isfinite(j)]
        return float(np.mean(jumps)) if jumps else float(empty_cost)

    def _assign(self, tracks, positions):
        """The linking itself: (slot, source track, start, end) pieces + stats."""
        pos = positions if positions is not None else self._positions(tracks)
        frags = self._fragments(pos)
        # n_packed_joins: chains placed after another chain in the same slot.
        # Those joins were made by continuation cost, not a confident link,
        # so each is one place a person may have to check the identity.
        stats = {"n_fragments_in": len(frags), "n_links_made": 0,
                 "n_fragments_dropped": 0, "n_chains": 0, "n_packed_joins": 0}
        if not frags:
            logging.warning("No valid fragments found.")
            return [], stats

        aug = self._cost_matrix(pos, frags)
        n = len(frags)
        rows, cols = linear_sum_assignment(aug)
        links = {int(r): int(c) for r, c in zip(rows, cols)
                 if r < n and c < n and aug[r, c] < _INF / 2}
        stats["n_links_made"] = len(links)
        chains = self._chains(frags, links)
        stats["n_chains"] = len(chains)

        ordered = sorted(
            chains, key=lambda ch: -sum(frags[k]["end"] - frags[k]["start"] + 1 for k in ch))
        occupied = np.zeros((self._max_animals, pos.shape[0]), dtype=bool)
        slot_chains = [[] for _ in range(self._max_animals)]
        pieces, dropped_frames = [], 0
        for chain in ordered:
            spans = [(frags[k]["start"], frags[k]["end"]) for k in chain]
            first = min(chain, key=lambda k: frags[k]["start"])
            last = max(chain, key=lambda k: frags[k]["end"])
            start, end = frags[first]["start"], frags[last]["end"]
            start_xy = pos[start, frags[first]["track"]]
            end_xy = pos[end, frags[last]["track"]]

            best_slot, best_cost = None, np.inf
            for slot in range(self._max_animals):
                if any(occupied[slot, s:e + 1].any() for s, e in spans):
                    continue
                c = self._continuation_cost(slot_chains[slot], start, end,
                                            start_xy, end_xy, self._no_link)
                if c < best_cost:
                    best_slot, best_cost = slot, c
            if best_slot is None:
                stats["n_fragments_dropped"] += len(chain)
                dropped_frames += sum(e - s + 1 for s, e in spans)
                continue
            for k in chain:
                s, e = frags[k]["start"], frags[k]["end"]
                pieces.append((best_slot, frags[k]["track"], s, e))
                occupied[best_slot, s:e + 1] = True
            if slot_chains[best_slot]:
                stats["n_packed_joins"] += 1
            slot_chains[best_slot].append((start, end, start_xy, end_xy))

        logging.info(f"  Fragments: {n}, links: {len(links)}, chains: {len(chains)}, "
                     f"packed into {self._max_animals} tracks")
        if dropped_frames:
            logging.warning(f"  {stats['n_fragments_dropped']} fragment(s) covering "
                            f"{dropped_frames} track-frames overlapped every slot "
                            f"and were dropped")
        return pieces, stats


# ── Interpolation ────────────────────────────────────────────────────────────

def _best_rotation(offsets_a: np.ndarray, offsets_b: np.ndarray) -> float:
    """Angle that best rotates one centred pose onto another (2-D Kabsch)."""
    cross = float(np.sum(offsets_a[:, 0] * offsets_b[:, 1]
                         - offsets_a[:, 1] * offsets_b[:, 0]))
    dot = float(np.sum(offsets_a * offsets_b))
    return float(np.arctan2(cross, dot))


def _rigid_fill(pose_before: np.ndarray, pose_after: np.ndarray,
                n_missing: int) -> np.ndarray:
    """Poses across a gap that keep the animal's shape.

    Interpolating each node's x and y on its own treats the body as a set of
    unrelated points, so an animal that rotates across a gap gets squashed:
    every node takes the straight-line shortcut while the real body swings
    round an arc. Measured on a 180-degree turn, head-thorax distance collapsed
    by 32%, which is exactly the "implausible segment length" the pose
    plausibility check flags -- the skeleton prior's work undone downstream.

    Instead the body is carried across the gap: the centroid moves linearly,
    the pose rotates by the angle that best maps one end onto the other, and
    the two ends are blended. For a rigid body both terms agree at every step,
    so lengths are preserved exactly; for a deforming one the blend still ends
    on the real pose at both anchors.
    """
    c0 = np.nanmean(pose_before, axis=0)
    c1 = np.nanmean(pose_after, axis=0)
    off0 = pose_before - c0
    off1 = pose_after - c1
    theta = _best_rotation(off0, off1)

    out = np.empty((n_missing, pose_before.shape[0], 2), dtype=pose_before.dtype)
    for i in range(n_missing):
        alpha = (i + 1) / (n_missing + 1)
        centre = c0 * (1.0 - alpha) + c1 * alpha

        fwd = _rotate(off0, alpha * theta)
        back = _rotate(off1, (alpha - 1.0) * theta)
        out[i] = centre + (1.0 - alpha) * fwd + alpha * back
    return out


def _rotate(offsets: np.ndarray, angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.stack([
        offsets[:, 0] * c - offsets[:, 1] * s,
        offsets[:, 0] * s + offsets[:, 1] * c,
    ], axis=1)


def interpolate_gaps(tracks: np.ndarray, max_gap: int) -> Tuple[np.ndarray, dict]:
    """Linearly interpolate interior NaN gaps up to *max_gap* long."""
    clean = tracks.copy()
    nf, nt, nn, nd = clean.shape
    x_all = np.arange(nf)
    total_interp = 0
    max_gap_found = 0
    n_gaps_found = 0
    for t in range(nt):
        # Identify gap frames at the track level (any node/dim is NaN).
        # Counting happens here — once per (frame, track), not per (frame, track, node, dim).
        nan_mask = np.any(np.isnan(clean[:, t, :, :]), axis=(-1, -2))  # shape (nf,)
        if nan_mask.all() or not nan_mask.any():
            pass  # no valid frames or no gaps — skip counting, still run interp below
        else:
            nan_idx = np.where(nan_mask)[0]
            groups = np.split(nan_idx,
                              np.where(np.diff(nan_idx) != 1)[0] + 1)
            for grp in groups:
                if (len(grp) > 0 and len(grp) <= max_gap
                        and grp[0] > 0 and grp[-1] < nf - 1):
                    gap_len = len(grp)
                    total_interp += gap_len
                    if gap_len > max_gap_found:
                        max_gap_found = gap_len
                    n_gaps_found += 1

        # Whole-animal gaps first, carrying the body across rather than
        # letting each node cut the corner independently. Partial gaps fall
        # through to the per-node path below, where the nodes that were
        # detected already hold the shape in place.
        all_missing = np.all(np.isnan(clean[:, t, :, 0]), axis=1)
        if all_missing.any() and not all_missing.all():
            idx = np.where(all_missing)[0]
            for grp in np.split(idx, np.where(np.diff(idx) != 1)[0] + 1):
                if len(grp) == 0 or len(grp) > max_gap:
                    continue
                before, after = grp[0] - 1, grp[-1] + 1
                if before < 0 or after >= nf:
                    continue
                pose_before = clean[before, t, :, :]
                pose_after = clean[after, t, :, :]
                if np.isnan(pose_before).any() or np.isnan(pose_after).any():
                    continue
                clean[grp, t, :, :] = _rigid_fill(
                    pose_before, pose_after, len(grp))

        # Perform the actual interpolation per (node, dim).
        for n in range(nn):
            for d in range(nd):
                y = clean[:, t, n, d]
                nans = np.isnan(y)
                if nans.all() or not nans.any():
                    continue
                vx, vy = x_all[~nans], y[~nans]
                if len(vx) < 2:
                    continue
                fn = interp1d(vx, vy, kind="linear",
                              bounds_error=False, fill_value=np.nan)
                nan_idx_nd = np.where(nans)[0]
                groups_nd = np.split(nan_idx_nd,
                                     np.where(np.diff(nan_idx_nd) != 1)[0] + 1)
                fill: List[int] = []
                for grp in groups_nd:
                    if (len(grp) > 0 and len(grp) <= max_gap
                            and grp[0] > 0 and grp[-1] < nf - 1):
                        fill.extend(grp.tolist())
                if fill:
                    idx = np.array(fill)
                    clean[idx, t, n, d] = fn(idx)
    return clean, {
        "total_frames_interpolated": total_interp,
        "mean_gap_frames": total_interp / max(1, n_gaps_found),
        "max_gap_frames": max_gap_found,
    }


# ── Bout / transition helpers ────────────────────────────────────────────────

def bout_stats(arr: np.ndarray) -> dict:
    """Compute bout count, mean duration, and max duration from a boolean array."""
    durations, in_bout, cur_len = [], False, 0
    for val in arr:
        if val:
            in_bout = True
            cur_len += 1
        else:
            if in_bout:
                durations.append(cur_len)
            in_bout = False
            cur_len = 0
    if in_bout:
        durations.append(cur_len)
    if not durations:
        return {"count": 0, "mean_dur": 0.0, "max_dur": 0.0}
    return {"count": len(durations),
            "mean_dur": float(np.mean(durations)),
            "max_dur": float(np.max(durations))}


def count_transitions(arr: np.ndarray) -> int:
    """Count False->True transitions in a boolean array."""
    if len(arr) < 2:
        return 0
    return int(np.sum((arr[1:] == True) & (arr[:-1] == False)))


def discrete_frechet(P: np.ndarray, Q: np.ndarray) -> float:
    """Compute the discrete Frechet distance between two point sequences."""
    n, m = len(P), len(Q)
    dists = cdist(P, Q)
    ca = np.full((n, m), np.inf)
    ca[0, 0] = dists[0, 0]
    for j in range(1, m):
        ca[0, j] = max(ca[0, j - 1], dists[0, j])
    for i in range(1, n):
        ca[i, 0] = max(ca[i - 1, 0], dists[i, 0])
    for i in range(1, n):
        for j in range(1, m):
            ca[i, j] = max(min(ca[i - 1, j], ca[i - 1, j - 1], ca[i, j - 1]),
                           dists[i, j])
    return float(ca[-1, -1])
