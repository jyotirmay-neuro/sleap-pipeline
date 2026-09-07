"""Carry post-processing's identity assignment back into DIPLOMAT's state file.

The correction editor works on a ``.dipui``, which holds the raw per-chunk
tracking: the sparse probability frames plus whichever body slot the tracker
happened to assign. The tracks a user actually analyses come out of Step 5,
after :class:`~sleap_pipeline.stitcher.GlobalStitcher` has linked fragments and
repacked them into consistent animals. Those two disagree about which animal is
"Body 3", so a reviewer opening the editor was correcting identities that no
downstream file uses.

Most of Step 5 cannot be pushed back into the state file, but the part that
matters can:

* **Fragment linking is a piecewise permutation of body slots.** Every frame's
  data is copied unchanged from one source track to one output slot, so it can
  be replayed onto the state file exactly.
* **The likelihood cutoff** discards occluded points. Deliberately not
  replayed -- the editor should keep showing them, because seeing *why* a gap
  exists is the reviewer's main clue about what to fix.
* **Interpolation invents points** that were never tracked. It cannot be
  replayed and should not be: those frames have no probability data to re-solve,
  so a reviewer must fix the real detections bracketing a gap instead.
* **Timeline expansion** is a frame-index remap, a display concern rather than
  a change to the data.

So this module replays the identity assignment, and leaves the rest to be
recomputed after correction -- which Step 5 does anyway, and which the state
file now correctly marks as required.
"""

import logging
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np


def plan_to_permutation(plan_row: Sequence[int], n_bodies: int) -> List[int]:
    """Turn one frame of a stitch plan into a full permutation of body slots.

    ``plan_row[k]`` is the source track feeding output slot ``k``, or -1 where
    the slot is empty. The result maps *new slot -> old slot* for every slot,
    which the caller applies as ``new[k] = old[perm[k]]``.

    A plan is not a permutation on its own: it names at most ``max_animals``
    sources and leaves the rest unspoken. Sources it does not mention are still
    real detections, so they are parked in the leftover slots rather than
    dropped -- a reviewer can still see and re-assign them, and nothing in the
    state file is lost.

    Raises ValueError if a plan names the same source twice, which would make
    the assignment ambiguous rather than merely partial.
    """
    perm: List[Optional[int]] = [None] * n_bodies
    taken = set()

    for slot, src in enumerate(plan_row):
        if slot >= n_bodies:
            break
        src = int(src)
        if src < 0:
            continue
        if src >= n_bodies:
            raise ValueError(
                f"plan names source track {src}, but only {n_bodies} exist")
        if src in taken:
            raise ValueError(
                f"plan assigns source track {src} to more than one slot")
        perm[slot] = src
        taken.add(src)

    spare = [i for i in range(n_bodies) if i not in taken]
    for slot in range(n_bodies):
        if perm[slot] is None:
            perm[slot] = spare.pop(0)
    return [int(p) for p in perm]


def plan_change_points(plan: np.ndarray) -> np.ndarray:
    """Frames where the assignment differs from the frame before.

    The plan is piecewise constant -- it only changes where a fragment starts
    or ends -- so rewriting every frame would do far more I/O than the
    assignment requires.
    """
    if plan.shape[0] == 0:
        return np.zeros(0, dtype=np.int64)
    changed = np.any(plan[1:] != plan[:-1], axis=1)
    return np.concatenate(([0], np.flatnonzero(changed) + 1)).astype(np.int64)


def is_identity(plan: np.ndarray) -> bool:
    """True when the plan leaves every slot where it already is."""
    if plan.size == 0:
        return True
    ident = np.arange(plan.shape[1])[None, :]
    return bool(np.all((plan == ident) | (plan < 0)))


def apply_plan_to_state(
    state_path: Path,
    plan: np.ndarray,
    n_bodies: int,
    n_parts: int,
) -> int:
    """Reorder a ``.dipui``'s body slots to match a stitch plan.

    Returns the number of frames rewritten. The state file keeps its
    probability data untouched; only which slot owns which body is changed, so
    re-running frame passes afterwards behaves exactly as before.

    DIPLOMAT stores one entry per (body part, animal), part-major with the
    animal index varying fastest, so a body swap must move that animal's slot
    within every part group.
    """
    from diplomat.predictors.sfpe.disk_sparse_storage import (
        DiskBackedForwardBackwardData,
    )
    from diplomat.predictors.sfpe.file_io import DiplomatFPEState

    if is_identity(plan):
        logging.info(f"  {state_path.name}: stitch plan is identity, no change")
        return 0

    n_slots = n_bodies * n_parts
    rewritten = 0

    with open(state_path, "r+b") as fh:
        state = DiplomatFPEState(fh)
        n_frames = min(len(state) // max(n_slots, 1), plan.shape[0])
        holder = DiskBackedForwardBackwardData(n_frames, n_slots, state)

        # Each frame carries its own permutation and must be permuted with it,
        # so the only frames that can be skipped are those the plan leaves
        # alone. On a piecewise-constant plan that is still most of them.
        identity = list(range(n_bodies))
        with state.bulk_writes():
            for frame in range(n_frames):
                perm = plan_to_permutation(plan[frame], n_bodies)
                if perm == identity:
                    continue

                row = [holder.frames[frame][i] for i in range(n_slots)]
                for group in range(n_parts):
                    base = group * n_bodies
                    for new_slot, old_slot in enumerate(perm):
                        holder.frames[frame][base + new_slot] = row[base + old_slot]
                rewritten += 1

        holder.close()

    logging.info(
        f"  {state_path.name}: applied stitch identities to {rewritten} frame(s)")
    return rewritten
