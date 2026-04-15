"""StitchQCReport: instrumentation data from Step 5 stitching pipeline."""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field, asdict
from pathlib import Path

logger = logging.getLogger(__name__)

QC_FILENAME = "stitch_qc.json"


@dataclass
class StitchQCReport:
    # Chunk-level
    n_chunks: int
    n_boundaries: int           # = n_chunks - 1
    n_links_made: int           # Hungarian matches accepted at boundaries
    n_links_failed: int         # boundaries with no accepted match

    # Per-track fragment counts (before global stitching)
    fragments_per_track: dict[int, int]

    # NaN fractions per track
    nan_fraction_before_interp: dict[int, float]
    nan_fraction_final: dict[int, float]

    # Global stitching
    n_global_fragments_in: int
    n_global_links_made: int
    n_global_links_dropped: int

    # Interpolation
    interpolated_frames_per_track: dict[int, int]
    mean_gap_size_frames: float
    max_gap_size_frames: int

    @property
    def identity_consistency_score(self) -> float:
        """Fraction of chunk boundaries where IDs were successfully linked (0-1)."""
        if self.n_boundaries == 0:
            return 1.0
        return self.n_links_made / self.n_boundaries

    @property
    def overall_quality(self) -> str:
        """Rule-based quality label: good | moderate | poor."""
        max_nan = max(self.nan_fraction_final.values(), default=0.0)
        link_fail_rate = (self.n_links_failed / self.n_boundaries
                          if self.n_boundaries > 0 else 0.0)
        if max_nan > 0.3 or link_fail_rate > 0.5:
            return "poor"
        if max_nan > 0.15 or link_fail_rate > 0.2:
            return "moderate"
        return "good"

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        data = asdict(self)
        # Convert int keys to strings for JSON
        for key in ("fragments_per_track", "nan_fraction_before_interp",
                    "nan_fraction_final", "interpolated_frames_per_track"):
            data[key] = {str(k): v for k, v in data[key].items()}
        path.write_text(json.dumps(data, indent=2))
        logger.info(f"Stitch QC report saved: {path}")

    @classmethod
    def build(
        cls,
        n_chunks: int,
        merge_stats: dict,
        stitch_stats: dict,
        interp_stats: dict,
        tracks_before_interp: "np.ndarray",
        tracks_final: "np.ndarray",
    ) -> "StitchQCReport":
        """Construct from raw stats dicts collected during step05."""
        import numpy as np

        F, T = tracks_final.shape[:2]

        nan_before: dict = {}
        nan_final: dict = {}
        interp_per_track: dict = {}
        frags_per_track: dict = {}

        # Note: nan_fraction_before_interp uses shortened-timeline frames;
        # nan_fraction_final uses full-length reconstructed frames.
        # These are on different timelines and are not directly comparable as
        # absolute fractions, but both correctly reflect their respective state.
        for t in range(T):
            nan_before[t] = float(
                np.isnan(tracks_before_interp[:, t, 0, 0]).mean()
                if F > 0 else 0.0
            )
            nan_final[t] = float(
                np.isnan(tracks_final[:, t, 0, 0]).mean()
                if F > 0 else 0.0
            )
            # Approximate interpolated frames per track from diff
            was_nan = np.isnan(tracks_before_interp[:, t, 0, 0])
            now_valid = ~np.isnan(tracks_final[:, t, 0, 0])
            min_F = min(len(was_nan), len(now_valid))
            interp_per_track[t] = int((was_nan[:min_F] & now_valid[:min_F]).sum())
            # Approximation: n_fragments_in is total across all tracks; per-track distribution unknown
            frags_per_track[t] = max(1, int(stitch_stats.get(
                "n_fragments_in", T) // T))

        return cls(
            n_chunks=n_chunks,
            n_boundaries=merge_stats.get("n_boundaries", 0),
            n_links_made=merge_stats.get("n_links_made", 0),
            n_links_failed=merge_stats.get("n_links_failed", 0),
            fragments_per_track=frags_per_track,
            nan_fraction_before_interp=nan_before,
            nan_fraction_final=nan_final,
            n_global_fragments_in=stitch_stats.get("n_fragments_in", 0),
            n_global_links_made=stitch_stats.get("n_links_made", 0),
            n_global_links_dropped=stitch_stats.get("n_fragments_dropped", 0),
            interpolated_frames_per_track=interp_per_track,
            mean_gap_size_frames=float(interp_stats.get("mean_gap_frames", 0.0)),
            max_gap_size_frames=int(interp_stats.get("max_gap_frames", 0)),
        )

    @classmethod
    def load(cls, path: Path) -> "StitchQCReport":
        data = json.loads(path.read_text())
        # Restore int keys
        for key in ("fragments_per_track", "nan_fraction_before_interp",
                    "nan_fraction_final", "interpolated_frames_per_track"):
            if key in data:
                data[key] = {int(k): v for k, v in data[key].items()}
        return cls(**data)

    def to_rich_table(self) -> "rich.table.Table":
        from rich.table import Table
        table = Table(title="Stitching QC Report", show_header=True)
        table.add_column("Metric", style="cyan")
        table.add_column("Value", style="white")
        table.add_row("Chunks", str(self.n_chunks))
        table.add_row("Boundary links made / total",
                      f"{self.n_links_made} / {self.n_boundaries}")
        table.add_row("Identity consistency", f"{self.identity_consistency_score:.2f}")
        table.add_row("Global fragments in / linked",
                      f"{self.n_global_fragments_in} / {self.n_global_links_made}")
        table.add_row("Max NaN fraction (final)",
                      f"{max(self.nan_fraction_final.values(), default=0.0):.3f}")
        table.add_row("Mean gap (frames)", f"{self.mean_gap_size_frames:.1f}")
        color = {"good": "green", "moderate": "yellow", "poor": "red"}[self.overall_quality]
        table.add_row("Overall quality", f"[{color}]{self.overall_quality}[/{color}]")
        return table
