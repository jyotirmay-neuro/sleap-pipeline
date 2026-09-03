"""Triage tracking errors by how much they damage the resulting metrics.

DIPLOMAT's built-in scorers rank frames by *model uncertainty* — transition
entropy, and jump size in standard deviations. That is the wrong objective for
someone whose job is to get usable behavioural statistics out of a recording
with the least manual work:

* A **confident but wrong identity swap** scores low on entropy, yet it
  corrupts two animals' trajectories from that frame until the next swap.
  Every per-animal metric downstream — velocity, distance, zone occupancy,
  inter-animal distance — is wrong for both animals.
* A **jittery low-confidence point** on a resting animal scores high, and
  changes essentially nothing in the statistics.

So uncertainty-ranking surfaces the cheap-to-ignore errors and buries the
expensive ones. This module ranks by estimated damage instead, in a unit that
can be compared across error types, so a reviewer can work top-down and stop
when the returns stop justifying the time.

The common unit is **corrupted trajectory-frames**: one animal being wrong for
one frame. A swap costs (frames until it is undone) x (2 animals). A gap costs
its length. A teleport costs the number of frames of ordinary movement its
spurious displacement imitates, so a jump that fakes 200 frames' worth of
travel ranks above a 50-frame gap — which is the right call for any
distance- or velocity-based measure.

Nothing here touches wx, so it can be tested headlessly.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

# Error kinds, worst-first by typical damage.
SWAP = "swap"
TELEPORT = "teleport"
GAP = "gap"
FLAGGED = "flagged"          # from DIPLOMAT's own score engines

KIND_LABELS = {
    SWAP: "identity swap",
    TELEPORT: "teleport",
    GAP: "gap",
    FLAGGED: "flagged",
}


@dataclass
class Issue:
    """One candidate problem, with an estimate of what it costs you."""

    kind: str
    frame: int
    #: Animals involved (indices into the body/track axis).
    bodies: Tuple[int, ...] = ()
    #: Estimated corrupted trajectory-frames. The ranking key.
    impact: float = 0.0
    #: Human-readable specifics, e.g. "1240 px in one frame".
    detail: str = ""
    #: Frame span this issue covers, for the ribbon and for "apply from here".
    end_frame: Optional[int] = None
    #: Extra data a fix needs (e.g. the body pair to exchange).
    payload: dict = field(default_factory=dict)
    resolved: bool = False
    #: Whether a human at this editor can actually repair it. A swap or a
    #: teleport mis-assigns a detection that exists, so it can be corrected
    #: here. A long gap means the detector never found the animal - there is
    #: nothing on screen to drag, and reviewing cannot create missing data.
    #: Sending a reviewer at those wastes their time; they are still reported
    #: so the damage is visible, but flagged so the queue can hide them.
    actionable: bool = True

    @property
    def label(self) -> str:
        return KIND_LABELS.get(self.kind, self.kind)


def poses_to_array(flat: np.ndarray, n_bodies: int, n_parts: int) -> np.ndarray:
    """Reshape DIPLOMAT's flat pose table into (frames, bodies, parts, 3).

    ``Pose.get_all()`` returns (frames, n_parts * n_bodies * 3) laid out
    part-major with the body index varying fastest — the same convention
    ``diplomat.utils.track_formats.to_diplomat_table`` undoes.
    """
    n_frames = flat.shape[0]
    arr = flat.reshape((n_frames, n_parts, n_bodies, 3))
    return np.swapaxes(arr, 1, 2)


def _anchor_xy(poses: np.ndarray, anchor: int) -> Tuple[np.ndarray, np.ndarray]:
    """x, y of the anchor body part per (frame, body), NaN where not present."""
    x = poses[:, :, anchor, 0].astype(float).copy()
    y = poses[:, :, anchor, 1].astype(float).copy()
    prob = poses[:, :, anchor, 2]
    missing = ~np.isfinite(prob) | (prob <= 0)
    x[missing] = np.nan
    y[missing] = np.nan
    return x, y


def _typical_step(x: np.ndarray, y: np.ndarray) -> float:
    """Median frame-to-frame movement, the yardstick for 'normal' motion.

    Median rather than mean: the outliers are exactly what we are hunting, and
    they would drag a mean far enough to hide themselves.
    """
    d = np.sqrt(np.diff(x, axis=0) ** 2 + np.diff(y, axis=0) ** 2)
    finite = d[np.isfinite(d)]
    if finite.size == 0:
        return 1.0
    step = float(np.median(finite))
    # A median of 0 (animals mostly still) would make every movement look
    # infinitely surprising.
    return max(step, 0.5)


def find_teleports(
    x: np.ndarray,
    y: np.ndarray,
    typical: float,
    sigma_mult: float = 12.0,
    min_px: float = 40.0,
) -> List[Issue]:
    """Single-frame displacements too large to be real movement.

    Threshold is relative to the animals' own typical step, with an absolute
    floor so that a recording of near-motionless animals does not flag every
    twitch.
    """
    issues: List[Issue] = []
    n_frames, n_bodies = x.shape
    limit = max(typical * sigma_mult, min_px)

    for b in range(n_bodies):
        dx = np.diff(x[:, b])
        dy = np.diff(y[:, b])
        d = np.sqrt(dx ** 2 + dy ** 2)
        for t in np.flatnonzero(np.isfinite(d) & (d > limit)):
            excess = float(d[t] - typical)
            issues.append(Issue(
                kind=TELEPORT,
                frame=int(t) + 1,
                bodies=(b,),
                # How many frames of ordinary movement this fakes.
                impact=excess / typical,
                detail=f"{d[t]:.0f} px in one frame ({d[t] / typical:.0f}x typical)",
                end_frame=int(t) + 1,
            ))
    return issues


def find_swaps(
    x: np.ndarray,
    y: np.ndarray,
    typical: float,
    window: int = 5,
    min_ratio: float = 2.5,
) -> List[Issue]:
    """Frames where two animals' identities look exchanged.

    Comparing only frame t-1 with frame t cannot find the swaps that matter.
    Identities are lost when two animals *meet*, and at the moment of contact
    both assignments explain that single frame equally well — the positions
    coincide. A one-frame test therefore misses exactly the case it is for.

    What does distinguish them is momentum. Each animal arrives at the crossing
    with a heading and keeps it afterwards, so the correct assignment is the one
    that continues each animal's motion. This extrapolates every animal from its
    velocity before the event and asks which pairing better predicts the frames
    after it.

    Damage runs to the pair's *next* swap rather than to the end of the
    recording: a second swap restores the original identities, and counting both
    to the end would double-count the frames between them.
    """
    n_frames, n_bodies = x.shape
    if n_frames < 2 * window + 2:
        return []

    # The ratio test above supplies the *relative* evidence; this is the
    # absolute floor that stops sub-pixel noise being reported as a swap. It is
    # applied per predicted frame (hence the later multiplication by `window`),
    # so it reads as: the swap must explain at least two typical steps of motion
    # in every frame it predicts. Set higher and genuine crossings are missed —
    # two animals parting at a couple of pixels per frame after a crossing is
    # unambiguous when the ratio is large, and is exactly the case this
    # detector exists for.
    min_gain = max(2.0 * typical, 10.0)
    per_pair: Dict[Tuple[int, int], List[Tuple[int, float]]] = {}

    for i in range(n_bodies):
        for j in range(i + 1, n_bodies):
            # Velocity entering the candidate frame, averaged over the window
            # to be robust to a single noisy point.
            vi_x = (x[window:-window, i] - x[:-2 * window, i]) / window
            vi_y = (y[window:-window, i] - y[:-2 * window, i]) / window
            vj_x = (x[window:-window, j] - x[:-2 * window, j]) / window
            vj_y = (y[window:-window, j] - y[:-2 * window, j]) / window

            base_i_x, base_i_y = x[window:-window, i], y[window:-window, i]
            base_j_x, base_j_y = x[window:-window, j], y[window:-window, j]

            err_keep = np.zeros_like(base_i_x)
            err_swap = np.zeros_like(base_i_x)

            for k in range(1, window + 1):
                pred_i_x, pred_i_y = base_i_x + vi_x * k, base_i_y + vi_y * k
                pred_j_x, pred_j_y = base_j_x + vj_x * k, base_j_y + vj_y * k
                act_i_x = x[window + k:n_frames - window + k, i]
                act_i_y = y[window + k:n_frames - window + k, i]
                act_j_x = x[window + k:n_frames - window + k, j]
                act_j_y = y[window + k:n_frames - window + k, j]

                err_keep += (np.hypot(act_i_x - pred_i_x, act_i_y - pred_i_y)
                             + np.hypot(act_j_x - pred_j_x, act_j_y - pred_j_y))
                err_swap += (np.hypot(act_j_x - pred_i_x, act_j_y - pred_i_y)
                             + np.hypot(act_i_x - pred_j_x, act_i_y - pred_j_y))

            with np.errstate(invalid="ignore", divide="ignore"):
                ratio = err_keep / np.maximum(err_swap, 1e-6)
            hit = (np.isfinite(ratio) & (ratio > min_ratio)
                   & ((err_keep - err_swap) > min_gain * window))

            # A swap smears across neighbouring frames; keep the single best
            # candidate in each neighbourhood so one event yields one row.
            hits = np.flatnonzero(hit)
            picked: List[Tuple[int, float]] = []
            for idx in hits:
                frame = int(idx) + window
                score = float(ratio[idx])
                if picked and frame - picked[-1][0] <= window:
                    if score > picked[-1][1]:
                        picked[-1] = (frame, score)
                    continue
                picked.append((frame, score))
            if picked:
                per_pair[(i, j)] = picked

    issues: List[Issue] = []
    for (i, j), events in per_pair.items():
        for n, (frame, score) in enumerate(events):
            # Identities stay exchanged until this pair swaps again.
            end = events[n + 1][0] if n + 1 < len(events) else n_frames
            affected = end - frame
            issues.append(Issue(
                kind=SWAP,
                frame=frame,
                bodies=(i, j),
                impact=float(affected * 2),
                detail=(f"animals {i + 1} and {j + 1}; continuing their motion "
                        f"fits {score:.0f}x better if swapped"),
                end_frame=int(end - 1),
                payload={"pair": (i, j)},
            ))
    return issues


def find_gaps(
    x: np.ndarray,
    min_len: int = 5,
) -> List[Issue]:
    """Runs of frames where an animal has no position at all."""
    issues: List[Issue] = []
    n_frames, n_bodies = x.shape

    for b in range(n_bodies):
        missing = ~np.isfinite(x[:, b])
        if not missing.any():
            continue
        # Boundaries of each contiguous missing run.
        padded = np.concatenate([[False], missing, [False]])
        starts = np.flatnonzero(~padded[:-1] & padded[1:])
        ends = np.flatnonzero(padded[:-1] & ~padded[1:])
        for s, e in zip(starts, ends):
            length = int(e - s)
            if length < min_len:
                continue
            issues.append(Issue(
                kind=GAP,
                frame=int(s),
                bodies=(b,),
                impact=float(length),
                detail=f"animal {b + 1} missing for {length} frames",
                end_frame=int(e) - 1,
                # Short dropouts are bridgeable by interpolation and worth a
                # look; long ones mean the detector never saw the animal, which
                # is a model/data problem rather than a correction problem.
                actionable=length <= 15,
            ))
    return issues


def analyse(
    poses: np.ndarray,
    anchor_part: int = 0,
    include: Sequence[str] = (SWAP, TELEPORT, GAP),
) -> List[Issue]:
    """Rank every detected problem by estimated corrupted trajectory-frames."""
    x, y = _anchor_xy(poses, anchor_part)
    typical = _typical_step(x, y)

    issues: List[Issue] = []
    if SWAP in include:
        issues += find_swaps(x, y, typical)
    if TELEPORT in include:
        issues += find_teleports(x, y, typical)
    if GAP in include:
        issues += find_gaps(x)

    issues.sort(key=lambda i: (-i.impact, i.frame))
    return issues


def total_trajectory_frames(poses: np.ndarray) -> int:
    return int(poses.shape[0] * poses.shape[1])


def cumulative_impact(issues: Sequence[Issue], total: int) -> List[float]:
    """Running share of estimated damage addressed, fixing in list order.

    Lets the panel answer the only question that matters for effort budgeting:
    *how much of the problem do the first N fixes remove?*
    """
    if total <= 0:
        return [0.0] * len(issues)
    out, run = [], 0.0
    for issue in issues:
        run += issue.impact
        out.append(min(run / total, 1.0))
    return out


def effort_summary(issues: Sequence[Issue], total: int,
                   seconds_per_fix: float = 30.0) -> str:
    """Tell the reviewer where to stop, and what is not worth starting.

    Reports the knee of the curve rather than the total, because fixing
    everything is almost never the right call. Damage from missing detections
    is separated out and excluded from the effort estimate: it is real damage
    to the statistics, but no amount of manual correction removes it.
    """
    live = [i for i in issues if not i.resolved]
    if not live:
        return "No issues detected."

    fixable = [i for i in live if i.actionable]
    unfixable = [i for i in live if not i.actionable]
    lost = sum(i.impact for i in unfixable)

    note = ""
    if unfixable and total > 0:
        note = (f"  Separately, {lost / total * 100:.0f}% of trajectory-frames "
                f"are missing detections across {len(unfixable)} gaps - not "
                f"repairable here; that needs a better detector or more "
                f"training data.")

    if not fixable:
        return "Nothing here is repairable by hand." + note

    cum = cumulative_impact(fixable, total)
    knee = next((n for n, c in enumerate(cum, 1) if c >= 0.8 * cum[-1]),
                len(fixable))
    mins = knee * seconds_per_fix / 60.0

    return (f"{len(fixable)} repairable issues. Top {knee} cover "
            f"{cum[knee - 1] / max(cum[-1], 1e-9) * 100:.0f}% of the repairable "
            f"damage (~{mins:.0f} min)." + note)


def ribbon_states(
    poses: np.ndarray,
    issues: Sequence[Issue],
    anchor_part: int = 0,
) -> Dict[str, np.ndarray]:
    """Per-animal, per-frame state for the timeline ribbon.

    0 = missing, 1 = tracked. Swap and teleport frames are returned separately
    so the ribbon can mark them without hiding the underlying coverage.
    """
    x, _ = _anchor_xy(poses, anchor_part)
    tracked = np.isfinite(x).astype(np.uint8)

    n_frames, n_bodies = x.shape
    marks = np.zeros((n_bodies, n_frames), dtype=np.uint8)
    for issue in issues:
        if issue.kind == GAP:
            continue
        for b in issue.bodies:
            if 0 <= b < n_bodies and 0 <= issue.frame < n_frames:
                marks[b, issue.frame] = 2 if issue.kind == SWAP else 1

    return {"tracked": tracked.T, "marks": marks}


def swap_order(n_bodies: int, n_parts: int, a: int, b: int) -> List[int]:
    """Slot permutation that exchanges two animals' identities.

    DIPLOMAT stores one slot per (body part, animal), part-major with the
    animal index varying fastest, and ``IdentitySwapper.do`` consumes a list
    mapping *new* slot to *old* slot. Exchanging two animals therefore means
    exchanging their slot within every part group, not just one.

    Returned as the identity permutation when ``a == b`` or either index is out
    of range, so a caller acting on a malformed issue does nothing rather than
    scrambling the tracks.
    """
    order = list(range(n_parts * n_bodies))
    if a == b or not (0 <= a < n_bodies) or not (0 <= b < n_bodies):
        return order
    for group in range(n_parts):
        base = group * n_bodies
        order[base + a], order[base + b] = order[base + b], order[base + a]
    return order


def kinematics(poses: np.ndarray, anchor_part: int = 0) -> Dict[str, np.ndarray]:
    """Speed and acceleration per animal, shaped (bodies, frames).

    DIPLOMAT's own scorers measure how confident the *tracker* is. These
    measure what the animal appears to have done, which is what the metrics
    downstream are actually made of — a speed trace that spikes where nothing
    should have moved is a tracking error you can see without trusting any
    model's self-assessment.

    Returned with NaN where the anchor is missing, so gaps do not read as
    zero movement.
    """
    x, y = _anchor_xy(poses, anchor_part)
    x, y = x.T, y.T                                  # -> (bodies, frames)

    speed = np.full(x.shape, np.nan)
    speed[:, 1:] = np.hypot(np.diff(x, axis=1), np.diff(y, axis=1))

    accel = np.full(x.shape, np.nan)
    accel[:, 1:] = np.abs(np.diff(np.nan_to_num(speed, nan=0.0), axis=1))

    return {"speed": speed, "acceleration": accel}


def issue_regions(
    issues: Sequence["Issue"],
    n_bodies: int,
    n_frames: int,
    kinds: Optional[Sequence[str]] = None,
    actionable_only: bool = True,
) -> np.ndarray:
    """Per-animal mask of frames a detected issue covers, (bodies, frames).

    Feeds the ribbon's error lane, so the marks a reviewer is asked to act on
    come from the same triage that ranks the worklist — two views disagreeing
    about where the problems are would be worse than having only one.

    Long unrepairable gaps are excluded by default: marking half the recording
    as "an error to fix" trains the reviewer to ignore the lane.
    """
    mask = np.zeros((max(n_bodies, 0), max(n_frames, 0)), dtype=bool)
    if mask.size == 0:
        return mask

    for issue in issues:
        if kinds is not None and issue.kind not in kinds:
            continue
        if actionable_only and not issue.actionable:
            continue
        start = max(int(issue.frame), 0)
        end = issue.end_frame if issue.end_frame is not None else issue.frame
        end = min(int(end) + 1, n_frames)
        if end <= start:
            end = min(start + 1, n_frames)
        for b in issue.bodies or range(n_bodies):
            if 0 <= b < n_bodies:
                mask[b, start:end] = True
    return mask
