"""Hand correction of the linked tracks in ``diplomat tweak``.

Ported from the workflow scripts (``03_post_processing.py``, correction stage).

Step 5 links fragments into animals A1..An. Correcting the *raw* tracker output
instead (``diplomat interact`` on the ``.dipui``) means Step 5 must re-link
afterwards, and linking is not idempotent: a fixed swap can be undone, and the
animal you renamed gets a different number. So the linked tracks are exported
in DIPLOMAT's CSV layout, edited in its light editor, and taken back as they
are, with no re-linking.

Layout of ``<session>/correction/``::

    tracks_NNN.csv    linked tracks of motion_shortened_NNN, Body<k> = A<k>
    baseline.npz      the tracks as exported, to tell edits from round-off
    README.txt        the tweak commands for this session
    applied.csv       per animal and part, what the last correction changed
"""

import logging
import shutil
import time
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

CORRECTION_DIR = "correction"
EDIT_TOLERANCE_PX = 1e-3


def correction_dir(output_dir: Path) -> Path:
    return Path(output_dir) / CORRECTION_DIR


def to_diplomat_frame(tracks: np.ndarray, node_names: Sequence[str]) -> pd.DataFrame:
    """Tracks in DIPLOMAT's CSV layout, the way DIPLOMAT itself writes them.

    DIPLOMAT never writes NaN: a part it did not find has likelihood 0 *and* a
    position. Exporting NaN makes ``tweak`` save (0, 0) with a NaN likelihood,
    a phantom part in the image corner. So a missing part gets likelihood 0 at
    its last known position (the next one before it is first seen; 0 if never).
    """
    n_frames, n_tracks, n_nodes, _ = tracks.shape
    present = ~np.isnan(tracks).any(axis=-1)
    flat = pd.DataFrame(tracks.reshape(n_frames, -1))
    filled = flat.ffill().bfill().fillna(0.0).to_numpy(np.float32)
    filled = filled.reshape(n_frames, n_tracks, n_nodes, 2)
    data = np.concatenate([filled, present[..., None].astype(np.float32)], axis=-1)
    columns = pd.MultiIndex.from_tuples(
        [(f"Body{t + 1}", node, coord)
         for t in range(n_tracks) for node in node_names
         for coord in ("x", "y", "likelihood")])
    return pd.DataFrame(data.reshape(n_frames, -1), columns=columns)


def same_tracks(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Per (frame, animal, part): True where a and b hold the same position."""
    a_nan, b_nan = np.isnan(a).any(axis=-1), np.isnan(b).any(axis=-1)
    with np.errstate(invalid="ignore"):
        close = (np.abs(a - b) <= EDIT_TOLERANCE_PX).all(axis=-1)
    return (a_nan & b_nan) | (~a_nan & ~b_nan & close)


def correction_files(cdir: Path) -> List[Path]:
    return sorted(Path(cdir).glob("tracks_*.csv"))


def chunk_frame_counts(output_dir: Path, n_frames: int) -> List[int]:
    """Frames per motion-shortened video, so each export lines up with its video."""
    from sleap_pipeline.frame_remap import FrameRemap
    path = Path(output_dir) / "data" / "frame_remap.json"
    if path.exists():
        try:
            remap = FrameRemap.load(path)
            lengths = [int(n) for n in remap._chunk_lengths]
            if not remap.is_identity and lengths and sum(lengths) == n_frames:
                return lengths
        except Exception as exc:
            log.warning(f"  could not read chunk lengths from {path.name}: {exc}")
    return [n_frames]


def export_for_correction(output_dir: Path, tracks: np.ndarray,
                          node_names: Sequence[str], chunk_frames: List[int],
                          videos: Sequence[Path]) -> List[Path]:
    """Write the linked tracks for ``diplomat tweak``, one CSV per video."""
    cdir = correction_dir(output_dir)
    cdir.mkdir(parents=True, exist_ok=True)
    for old in correction_files(cdir):
        old.unlink()
    np.savez_compressed(cdir / "baseline.npz", tracks=tracks,
                        node_names=np.array(list(node_names)),
                        chunk_frames=np.array(chunk_frames))
    lines = [
        "Hand correction for this session",
        "================================",
        "",
        "Each tracks_NNN.csv holds the linked tracks of one motion-shortened video,",
        "in DIPLOMAT's CSV layout. Body<k> in the file is animal A<k> everywhere",
        "else. Step 6 opens them in `diplomat tweak`; by hand:",
        "",
    ]
    out_paths, start = [], 0
    for i, n in enumerate(chunk_frames):
        out = cdir / f"tracks_{i:03d}.csv"
        to_diplomat_frame(tracks[start:start + n], node_names).to_csv(out, index=False)
        start += n
        out_paths.append(out)
        video = videos[i] if i < len(videos) else Path(f"motion_shortened_{i:03d}.avi")
        lines.append(f'  diplomat tweak -v "{video}" -c "{out}"')
    lines += [
        "",
        "Re-run Step 6 to apply the edits (or Step 7 after editing by hand).",
        "Edited files are taken as they are, with no re-linking, so the animals",
        "keep the numbers you gave them. The tracks from before the first",
        "correction are kept as stitched_shortened_tracks.uncorrected.slp, and",
        "applied.csv lists what changed per animal and part.",
    ]
    (cdir / "README.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    log.info(f"  Exported {len(out_paths)} file(s) to {CORRECTION_DIR}/ for diplomat tweak")
    return out_paths


def read_corrections(output_dir: Path, node_names: Sequence[str]) -> Optional[dict]:
    """What correction/ holds, or None if nothing was exported there.

    ``{"baseline", "tracks", "edited", "chunk_frames"}``: the tracks as exported,
    as they are now, and whether they differ beyond round-off.
    """
    from sleap_pipeline.io_utils import load_diplomat_csv

    cdir = correction_dir(output_dir)
    baseline_path = cdir / "baseline.npz"
    files = correction_files(cdir)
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
        arr, nodes, _ = load_diplomat_csv(path)
        if list(nodes) != list(node_names):
            raise ValueError(f"{path.name} has parts {list(nodes)}, "
                             f"expected {list(node_names)}")
        pieces.append(arr)
    tracks = np.concatenate(pieces, axis=0) if len(pieces) > 1 else pieces[0]
    if tracks.shape != baseline.shape:
        raise ValueError(f"{CORRECTION_DIR}/ holds tracks of shape {tracks.shape}, "
                         f"exported {baseline.shape}: an animal or frames were added "
                         f"or removed, which cannot be reconciled")
    edited = not bool(same_tracks(tracks, baseline).all())
    return {"baseline": baseline, "tracks": tracks, "edited": edited,
            "chunk_frames": chunk_frames}


def set_aside(output_dir: Path, reason: str) -> Optional[Path]:
    """Move correction/ and the uncorrected tracks to correction.<timestamp>/."""
    cdir = correction_dir(output_dir)
    if not cdir.exists():
        return None
    kept = cdir.with_name(f"{CORRECTION_DIR}.{time.strftime('%Y%m%d-%H%M%S')}")
    shutil.move(str(cdir), str(kept))
    for p in (Path(output_dir) / "data").glob("*.uncorrected.*"):
        shutil.move(str(p), str(kept / p.name))
    log.warning(f"  {reason}: hand edits kept in {kept.name}/")
    return kept


def guard_relink(output_dir: Path, node_names: Optional[Sequence[str]]) -> None:
    """Before Step 5 re-links: keep hand edits aside rather than orphan them."""
    cdir = correction_dir(output_dir)
    if not cdir.exists():
        return
    edited = True                     # unreadable or mismatched: assume edits
    try:
        found = read_corrections(output_dir, node_names) if node_names else None
        edited = bool(found and found["edited"])
    except (ValueError, KeyError, OSError) as exc:
        log.warning(f"  could not compare {CORRECTION_DIR}/ with its export: {exc}")
    if edited:
        set_aside(output_dir, "re-linking replaces the tracks they were made on")
    else:
        shutil.rmtree(cdir)


def edits_table(before: np.ndarray, after: np.ndarray, node_names: Sequence[str],
                track_names: Sequence[str]) -> pd.DataFrame:
    """Per animal and part: frames a correction moved, added, removed."""
    b_has = ~np.isnan(before).any(axis=-1)
    a_has = ~np.isnan(after).any(axis=-1)
    same = same_tracks(before, after)
    rows = []
    for ti, animal in enumerate(track_names):
        for ni, part in enumerate(node_names):
            b, a, s = b_has[:, ti, ni], a_has[:, ti, ni], same[:, ti, ni]
            rows.append({"animal": animal, "part": part,
                         "frames_changed": int((~s).sum()),
                         "moved": int((b & a & ~s).sum()),
                         "added": int((~b & a).sum()),
                         "removed": int((b & ~a).sum())})
    return pd.DataFrame(rows)
