"""Frame remapping between motion-shortened and original video frames.

Parses CSV files produced by argos capture (columns: inframe, outframe, timestamp)
and provides bidirectional mapping between shortened chunk frames and original frames.
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from sleap_pipeline.utils import natural_sort_key


class FrameRemap:
    """Bidirectional frame mapping between shortened and original video.

    Argos capture produces per-chunk CSVs with columns ``inframe, outframe, timestamp``.
    - ``inframe``: frame index in the *input* (original merged) video
    - ``outframe``: frame index in the *output* (shortened chunk) video

    This class aggregates all chunk CSVs into a unified mapping and handles
    the offset arithmetic so that downstream code works with either coordinate
    system.

    Parameters
    ----------
    total_original_frames : int
        Total number of frames in the original merged video.
    """

    def __init__(self, total_original_frames: int = 0) -> None:
        self.total_original_frames = total_original_frames
        # Each entry: (chunk_id, chunk_frame) -> original_frame
        self._short_to_orig: Dict[Tuple[int, int], int] = {}
        # Flat shortened index -> original frame
        self._flat_short_to_orig: List[int] = []
        # original_frame -> (chunk_id, chunk_frame)
        self._orig_to_short: Dict[int, Tuple[int, int]] = {}
        # Per-chunk metadata
        self._chunk_offsets: List[int] = []  # cumulative frame offset per chunk
        self._chunk_lengths: List[int] = []
        self._chunk_csv_paths: List[str] = []
        self._is_identity = False

    @classmethod
    def from_argos_csvs(cls, csv_paths: List[Path],
                        total_original_frames: int = 0) -> "FrameRemap":
        """Build a FrameRemap from argos capture CSV files.

        Parameters
        ----------
        csv_paths : list of Path
            Paths to argos CSV files, one per chunk, in order.
        total_original_frames : int
            Total frames in the original merged video.
        """
        remap = cls(total_original_frames)
        if not csv_paths:
            logging.warning("No argos CSV files provided; using identity remap.")
            remap._is_identity = True
            return remap

        csv_paths = sorted(csv_paths, key=lambda p: natural_sort_key(p.name))
        cum_offset = 0

        for chunk_id, csv_path in enumerate(csv_paths):
            df = pd.read_csv(csv_path)
            # Normalise column names (strip whitespace, lowercase)
            df.columns = [c.strip().lower() for c in df.columns]

            if "inframe" not in df.columns or "outframe" not in df.columns:
                raise ValueError(
                    f"{csv_path.name}: expected columns 'inframe' and 'outframe', "
                    f"got {list(df.columns)}")

            remap._chunk_csv_paths.append(str(csv_path))
            remap._chunk_offsets.append(cum_offset)
            chunk_len = len(df)
            remap._chunk_lengths.append(chunk_len)

            for _, row in df.iterrows():
                orig_frame = int(row["inframe"])
                chunk_frame = int(row["outframe"])
                remap._short_to_orig[(chunk_id, chunk_frame)] = orig_frame
                remap._orig_to_short[orig_frame] = (chunk_id, chunk_frame)
                remap._flat_short_to_orig.append(orig_frame)

            cum_offset += chunk_len
            logging.info(
                f"FrameRemap: chunk {chunk_id} ({csv_path.name}): "
                f"{chunk_len} frames, inframe range "
                f"[{df['inframe'].min()}, {df['inframe'].max()}]")

        logging.info(
            f"FrameRemap: {len(csv_paths)} chunks, "
            f"{len(remap._flat_short_to_orig)} shortened frames total")
        return remap

    @classmethod
    def identity(cls, n_frames: int) -> "FrameRemap":
        """Create an identity (pass-through) remap for *n_frames*."""
        remap = cls(n_frames)
        remap._is_identity = True
        remap._flat_short_to_orig = list(range(n_frames))
        remap._chunk_offsets = [0]
        remap._chunk_lengths = [n_frames]
        for f in range(n_frames):
            remap._short_to_orig[(0, f)] = f
            remap._orig_to_short[f] = (0, f)
        return remap

    # ── Queries ─────────────────────────────────────────────────────────────

    @property
    def is_identity(self) -> bool:
        return self._is_identity

    @property
    def n_shortened_frames(self) -> int:
        return len(self._flat_short_to_orig)

    @property
    def n_chunks(self) -> int:
        return len(self._chunk_lengths)

    def chunk_to_original(self, chunk_id: int, chunk_frame: int) -> int:
        """Map a (chunk_id, chunk_frame) to the original merged-video frame."""
        if self._is_identity:
            return chunk_frame
        return self._short_to_orig[(chunk_id, chunk_frame)]

    def flat_to_original(self, flat_idx: int) -> int:
        """Map a flat shortened-video frame index to the original frame."""
        if self._is_identity:
            return flat_idx
        return self._flat_short_to_orig[flat_idx]

    def original_to_chunk(self, orig_frame: int) -> Optional[Tuple[int, int]]:
        """Map an original frame to (chunk_id, chunk_frame), or None if removed."""
        if self._is_identity:
            return (0, orig_frame)
        return self._orig_to_short.get(orig_frame)

    def get_removed_frames(self) -> np.ndarray:
        """Return sorted array of original frame indices that were removed."""
        if self._is_identity:
            return np.array([], dtype=np.int64)
        kept = set(self._flat_short_to_orig)
        all_frames = set(range(self.total_original_frames))
        removed = sorted(all_frames - kept)
        return np.array(removed, dtype=np.int64)

    def get_kept_frames(self) -> np.ndarray:
        """Return array of original frame indices that were kept, in order."""
        return np.array(self._flat_short_to_orig, dtype=np.int64)

    def chunk_frame_range(self, chunk_id: int) -> Tuple[int, int]:
        """Return (start, end) flat indices for a chunk."""
        start = self._chunk_offsets[chunk_id]
        end = start + self._chunk_lengths[chunk_id]
        return start, end

    # ── Serialisation ───────────────────────────────────────────────────────

    def save(self, path: Path) -> None:
        """Save remap to JSON."""
        data = {
            "total_original_frames": self.total_original_frames,
            "is_identity": self._is_identity,
            "chunk_csv_paths": self._chunk_csv_paths,
            "chunk_offsets": self._chunk_offsets,
            "chunk_lengths": self._chunk_lengths,
            "flat_short_to_orig": self._flat_short_to_orig,
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as fh:
            json.dump(data, fh)
        logging.info(f"FrameRemap saved -> {path.name}")

    @classmethod
    def load(cls, path: Path) -> "FrameRemap":
        """Load remap from JSON."""
        with open(path) as fh:
            data = json.load(fh)
        remap = cls(data["total_original_frames"])
        remap._is_identity = data["is_identity"]
        remap._chunk_csv_paths = data.get("chunk_csv_paths", [])
        remap._chunk_offsets = data["chunk_offsets"]
        remap._chunk_lengths = data["chunk_lengths"]
        remap._flat_short_to_orig = data["flat_short_to_orig"]

        # Rebuild dicts
        cum = 0
        for chunk_id, length in enumerate(remap._chunk_lengths):
            for local_f in range(length):
                flat_idx = cum + local_f
                orig = remap._flat_short_to_orig[flat_idx]
                remap._short_to_orig[(chunk_id, local_f)] = orig
                remap._orig_to_short[orig] = (chunk_id, local_f)
            cum += length

        logging.info(
            f"FrameRemap loaded <- {path.name} "
            f"({remap.n_shortened_frames} shortened frames, "
            f"{remap.n_chunks} chunks)")
        return remap
