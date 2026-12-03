"""Expand linked tracks to the original timeline, recording where each position came from.

Ported from the workflow scripts (``03_post_processing.reconstruct_full_timeline``).

Every animal gets a position in every frame (tracks stay intact), but not every
position was seen. ``position_source`` says which were:

=============  ====  ==========================================================
MISSING        0     no position (only when an animal was never placed at all)
TRACKED        1     tracking placed it in this frame
INTERPOLATED   2     a short gap filled between the positions either side
HELD           3     the nearest position carried over: frames motion detection
                     removed, gaps too long to interpolate, and the stretch
                     before an animal is first seen
=============  ====  ==========================================================

A plot or a number that should only count what was really seen filters on
TRACKED. Saved as ``data/position_source.npy`` beside the full-length tracks.
"""

from pathlib import Path
from typing import Optional, Sequence, Tuple

import numpy as np

MISSING, TRACKED, INTERPOLATED, HELD = 0, 1, 2, 3
SOURCE_CODES = {"missing": MISSING, "tracked": TRACKED,
                "interpolated": INTERPOLATED, "held": HELD}
SOURCE_FILE = "position_source.npy"


def has_position(tracks: np.ndarray) -> np.ndarray:
    """(frames, animals): at least one part placed."""
    return np.any(~np.isnan(tracks[:, :, :, 0]), axis=2)


def hold_positions(tracks: np.ndarray) -> np.ndarray:
    """Carry each part's last position forward, then the first one back.

    Per part, so a part that was not detected keeps its own last position
    rather than the animal's.
    """
    filled = tracks.copy()
    n_frames = filled.shape[0]
    if n_frames == 0:
        return filled
    last = filled[0].copy()
    for f in range(1, n_frames):
        gap = np.isnan(filled[f, ..., 0])
        filled[f][gap] = last[gap]
        last = filled[f]
    first = filled[-1].copy()
    for f in range(n_frames - 2, -1, -1):
        gap = np.isnan(filled[f, ..., 0])
        filled[f][gap] = first[gap]
        first = filled[f]
    return filled


def expand_to_timeline(short_tracks: np.ndarray,
                       kept_frames: Optional[Sequence[int]],
                       total_frames: Optional[int],
                       max_interp_frames: int,
                       ) -> Tuple[np.ndarray, np.ndarray]:
    """Full-length tracks and their ``position_source``.

    1. Each shortened frame goes back to its original index (``kept_frames``;
       None means the timeline was never shortened).
    2. Short gaps are interpolated, carrying the body rigidly through
       whole-animal gaps. This runs *before* holding: holding first leaves no
       gaps, so ``max_interp_frames`` would do nothing and every gap would read
       as zero velocity followed by one large jump.
    3. Everything else is held.
    """
    from sleap_pipeline.stitcher import interpolate_gaps

    n_short = short_tracks.shape[0]
    if kept_frames is None:
        full = short_tracks.astype(np.float32, copy=True)
    else:
        total = int(total_frames) if total_frames is not None else (
            int(max(kept_frames)) + 1 if len(kept_frames) else n_short)
        full = np.full((total,) + short_tracks.shape[1:], np.nan, dtype=np.float32)
        kept = np.asarray(kept_frames[:n_short], dtype=np.int64)
        ok = kept < total
        full[kept[ok]] = short_tracks[:len(kept)][ok]

    placed = has_position(full)
    full, _ = interpolate_gaps(full, max_interp_frames)
    interpolated = has_position(full) & ~placed
    full = hold_positions(full)
    source = np.where(placed, TRACKED,
                      np.where(interpolated, INTERPOLATED,
                               np.where(has_position(full), HELD, MISSING)))
    return full, source.astype(np.uint8)


def summarise_sources(source: np.ndarray) -> str:
    """'tracked 71%, interpolated 3%, held 26%, missing 0%'."""
    if source.size == 0:
        return "no frames"
    return ", ".join(f"{name} {100 * int(np.sum(source == code)) / source.size:.0f}%"
                     for name, code in SOURCE_CODES.items() if name != "missing"
                     ) + f", missing {100 * int(np.sum(source == MISSING)) / source.size:.0f}%"


def save_position_source(output_dir: Path, source: np.ndarray) -> Path:
    path = Path(output_dir) / "data" / SOURCE_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, source.astype(np.uint8))
    return path


def load_position_source(output_dir: Path) -> Optional[np.ndarray]:
    """(frames, animals) source codes, or None for a run that predates them."""
    path = Path(output_dir) / "data" / SOURCE_FILE
    return np.load(path) if path.exists() else None
