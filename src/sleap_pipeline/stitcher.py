"""Track stitching: chunk ID harmonisation, global fragment linking, interpolation."""

import logging
import warnings
from typing import Dict, List, Tuple

import numpy as np
from scipy.interpolate import interp1d
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from sleap_pipeline.utils import node_idx


# ── Chunk ID harmonisation ───────────────────────────────────────────────────

def harmonise_ids(last_frame: np.ndarray, first_frame: np.ndarray,
                  node_names: list, max_dist: float) -> dict:
    """Match track IDs at a chunk boundary using Hungarian assignment.

    Parameters
    ----------
    last_frame, first_frame : ndarray, shape (n_tracks, n_nodes, 2)
        Median positions over a short window at the boundary.
    node_names : list of str
    max_dist : float
        Maximum distance to accept a match.

    Returns
    -------
    dict
        ``{prev_track_id: curr_track_id}`` mapping.
    """
    ti = node_names.index("thorax") if "thorax" in node_names else 0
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
                mapping = harmonise_ids(prev_med, next_med,
                                        all_nodes, self._max_link_dist)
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

class GlobalStitcher:
    """Globally optimal fragment linking via Hungarian algorithm."""

    def __init__(self, node_names: List[str], cfg: dict) -> None:
        self.node_names = node_names
        self._max_animals = cfg["tracking"]["max_real_animals"]
        self._max_gap = cfg["stitching"]["max_stitch_gap"]
        self._dist_thresh = cfg["stitching"]["stitch_dist_thresh"]
        self._head_weight = cfg["stitching"]["heading_weight"]
        self._no_link = cfg["stitching"]["no_link_cost"]

    def stitch(self, tracks: np.ndarray) -> Tuple[np.ndarray, dict]:
        stitch_stats: dict = {"n_fragments_in": 0, "n_links_made": 0, "n_fragments_dropped": 0}
        F, T, N, D = tracks.shape
        fragments = self._extract_fragments(tracks)
        n_frags = len(fragments)
        stitch_stats["n_fragments_in"] = n_frags
        if n_frags == 0:
            logging.warning("No valid fragments found.")
            return tracks[:, :self._max_animals], stitch_stats
        if not self._needs_stitching(fragments) and T <= self._max_animals:
            logging.info("No stitching needed.")
            return tracks, stitch_stats
        logging.info(f"Global stitching: {n_frags} fragments -> {self._max_animals} tracks")
        aug_cost, LARGE = self._build_cost_matrix(fragments)
        row_ind, col_ind = linear_sum_assignment(aug_cost)
        links: dict = {}
        for r, c in zip(row_ind, col_ind):
            if r < n_frags and c < n_frags and aug_cost[r, c] < LARGE / 2:
                links[r] = c
        stitch_stats["n_links_made"] = len(links)
        stitch_stats["n_fragments_dropped"] = max(0, n_frags - len(links))
        logging.info(f"  {len(links)} linkable pairs found.")
        merged = self._follow_chains(fragments, links, tracks)
        merged.sort(key=lambda f: f["count"], reverse=True)
        top = merged[:self._max_animals]
        final = np.full((F, self._max_animals, N, D), np.nan, dtype=tracks.dtype)
        for new_id, frag in enumerate(top):
            final[:, new_id] = frag["data"]
        return final, stitch_stats

    def _needs_stitching(self, fragments) -> bool:
        for fa in fragments:
            for fb in fragments:
                if fa is not fb and 0 < (fb["start"] - fa["end"]) <= self._max_gap:
                    return True
        return False

    def _extract_fragments(self, tracks):
        F, T, N, D = tracks.shape
        ti = node_idx(self.node_names, "thorax")
        fragments = []
        window = 5
        for i in range(T):
            any_valid = np.any(~np.isnan(tracks[:, i, :, 0]), axis=1)
            if not np.any(any_valid):
                continue
            valid_idx = np.where(any_valid)[0]
            sf, ef = int(valid_idx[0]), int(valid_idx[-1])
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
                "end_heading": self._mean_heading(tracks, i, er),
                "count": len(valid_idx),
            })
        return fragments

    def _build_cost_matrix(self, fragments):
        n = len(fragments)
        LARGE = 1e9
        link = np.full((n, n), LARGE)
        for i, fa in enumerate(fragments):
            for j, fb in enumerate(fragments):
                if i == j or fb["start"] <= fa["end"]:
                    continue
                gap = fb["start"] - fa["end"]
                if gap > self._max_gap:
                    continue
                ep, sp = fa["end_pos"], fb["start_pos"]
                if np.any(np.isnan(ep)) or np.any(np.isnan(sp)):
                    continue
                dist = float(np.linalg.norm(ep - sp))
                if dist > self._dist_thresh:
                    continue
                h1, h2 = fa["end_heading"], fb["start_heading"]
                if np.any(np.isnan(h1)) or np.any(np.isnan(h2)):
                    hp = 0.0
                else:
                    hp = (1.0 - float(np.dot(h1, h2))) / 2.0
                link[i, j] = dist + self._head_weight * hp
        death = np.full((n, n), LARGE)
        np.fill_diagonal(death, self._no_link)
        birth = np.full((n, n), LARGE)
        np.fill_diagonal(birth, self._no_link)
        br = np.where(link < LARGE, 0.0, LARGE).T
        return np.block([[link, death], [birth, br]]), LARGE

    def _chain_indices(self, fragments, links):
        """Fragment chains, plus the fragments no chain reached.

        Shared by :meth:`_follow_chains`, which merges their data, and
        :meth:`stitch_plan`, which records where each frame came from instead.
        Both must walk the links identically or the plan would describe an
        assignment the stitcher did not make.
        """
        targets = set(links.values())
        roots = [i for i in range(len(fragments)) if i not in targets]
        chains, visited = [], set()
        for root in roots:
            chain, cur = [], root
            while cur is not None and cur not in visited:
                chain.append(cur)
                visited.add(cur)
                cur = links.get(cur)
            if chain:
                chains.append(chain)
        orphans = [i for i in range(len(fragments)) if i not in visited]
        return chains, orphans

    def stitch_plan(self, tracks: np.ndarray) -> np.ndarray:
        """Where each output slot's data comes from, per frame.

        Returns an ``(n_frames, max_animals)`` array holding the source track
        id feeding each output slot, or -1 where the slot is empty. This is the
        same assignment :meth:`stitch` applies, expressed as provenance rather
        than copied data, so it can be replayed onto DIPLOMAT's state file --
        letting the correction editor show the identities the analysis actually
        uses instead of the raw per-chunk ones.
        """
        n_frames = tracks.shape[0]
        plan = np.full((n_frames, self._max_animals), -1, dtype=np.int64)

        fragments = self._extract_fragments(tracks)
        if not fragments:
            return plan
        if not self._needs_stitching(fragments) and tracks.shape[1] <= self._max_animals:
            # stitch() returns the input untouched here, so the plan is the
            # identity assignment.
            for i in range(min(tracks.shape[1], self._max_animals)):
                plan[:, i] = i
            return plan

        aug_cost, LARGE = self._build_cost_matrix(fragments)
        row_ind, col_ind = linear_sum_assignment(aug_cost)
        links = {
            r: c for r, c in zip(row_ind, col_ind)
            if r < len(fragments) and c < len(fragments)
            and aug_cost[r, c] < LARGE / 2
        }
        chains, orphans = self._chain_indices(fragments, links)
        groups = chains + [[i] for i in orphans]

        # Ordered by frames held, largest first, exactly as stitch() does.
        def held(group):
            mask = np.zeros(n_frames, dtype=bool)
            for idx in group:
                mask |= fragments[idx]["mask"]
            return int(mask.sum())

        groups.sort(key=held, reverse=True)

        for slot, group in enumerate(groups[:self._max_animals]):
            for idx in group:
                frag = fragments[idx]
                # Later fragments in a chain overwrite earlier ones, matching
                # the assignment order in _follow_chains.
                plan[frag["mask"], slot] = frag["orig_id"]
        return plan

    def _follow_chains(self, fragments, links, tracks):
        chains, orphans = self._chain_indices(fragments, links)
        merged = []
        for chain in chains:
            base = {
                "orig_id": fragments[chain[0]]["orig_id"],
                "data": fragments[chain[0]]["data"].copy(),
                "mask": fragments[chain[0]]["mask"].copy(),
            }
            for idx in chain[1:]:
                frag = fragments[idx]
                base["data"][frag["mask"]] = frag["data"][frag["mask"]]
                base["mask"] |= frag["mask"]
            base["count"] = int(np.sum(base["mask"]))
            merged.append(base)
        for i in orphans:
            frag = fragments[i].copy()
            frag["count"] = int(np.sum(frag.get("mask", np.zeros(1, bool))))
            merged.append(frag)
        return merged

    def _mean_heading(self, tracks, track_id, frame_indices):
        hi = node_idx(self.node_names, "head")
        ti = node_idx(self.node_names, "thorax")
        heads = tracks[frame_indices, track_id, hi]
        thoraxs = tracks[frame_indices, track_id, ti]
        vecs = heads - thoraxs
        mean_v = np.nanmean(vecs, axis=0)
        if np.any(np.isnan(mean_v)):
            return np.array([np.nan, np.nan])
        norm = np.linalg.norm(mean_v)
        return mean_v / norm if norm > 0 else np.array([np.nan, np.nan])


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
