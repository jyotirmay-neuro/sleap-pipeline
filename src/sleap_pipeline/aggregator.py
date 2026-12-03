"""Cross-video metrics aggregator.

Reads per-video metric CSVs, applies per-video observation-window trimming,
concatenates into long-form DataFrames, and writes aggregate CSVs to
``<exp>/aggregate/``.

Usage::

    from sleap_pipeline.aggregator import Aggregator
    from sleap_pipeline.experiment import Experiment
from sleap_pipeline.io_utils import read_metrics_csv

    exp = Experiment.load(Path("/data/my_exp"))
    agg = Aggregator(exp)
    agg.build()
"""

import logging
from pathlib import Path
from typing import List, Optional

import pandas as pd

from sleap_pipeline.experiment import Experiment
from sleap_pipeline.io_utils import read_metrics_csv

logger = logging.getLogger(__name__)

# Per-video CSV files to collect (relative to <vid_dir>/data/)
_PERFRAME_CSV = "metrics_perframe.csv"
_ROLLING_CSV = "metrics_rolling.csv"
_CUMULATIVE_CSV = "metrics_cumulative.csv"
_SUMMARY_CSV = "session_summary.csv"
_INTERANIMAL_CSV = "interanimal_metrics.csv"
_ZONE_TRANS_CSV = "zone_transitions.csv"


class Aggregator:
    """Collect per-video metrics and produce experiment-level aggregates."""

    def __init__(self, exp: Experiment) -> None:
        self.exp = exp
        self.agg_dir = exp.aggregate_dir
        self.agg_dir.mkdir(exist_ok=True)

    def build(self, video_ids: Optional[List[str]] = None) -> None:
        """Build aggregate CSVs for *video_ids* (default: all videos).

        Reads per-video CSVs, trims to observation window, concatenates,
        writes outputs to ``<exp>/aggregate/``, and updates experiment
        aggregate metadata.
        """
        all_videos = self.exp.list_videos()
        if video_ids is not None:
            videos = [v for v in all_videos if v["id"] in video_ids]
        else:
            videos = all_videos

        if not videos:
            logger.warning("No videos to aggregate.")
            return

        defaults = self.exp.defaults

        perframe_parts: List[pd.DataFrame] = []
        rolling_parts: List[pd.DataFrame] = []
        cumulative_parts: List[pd.DataFrame] = []
        summary_parts: List[pd.DataFrame] = []
        interanimal_parts: List[pd.DataFrame] = []
        zone_trans_parts: List[pd.DataFrame] = []

        included_ids: List[str] = []

        for v in videos:
            vid_id = v["id"]
            vid_dir = self.exp.get_video_dir(vid_id)
            if vid_dir is None or not vid_dir.exists():
                logger.warning(f"Directory missing for {vid_id}; skipping.")
                continue

            data_dir = vid_dir / "data"
            if not data_dir.exists():
                logger.warning(
                    f"No data/ dir for {vid_id}; may not have run metrics yet.")
                continue

            # Resolve per-video observation window
            accust = v.get("accustomisation_sec")
            if accust is None:
                accust = defaults.get("accustomisation_sec", 0.0)
            exp_dur = v.get("exp_duration_sec")
            if exp_dur is None:
                exp_dur = defaults.get("exp_duration_sec")

            fps = (v.get("detected_fps")
                   or self.exp.expected_fps
                   or defaults.get("fps", 25.0))
            accust_frame = int(accust * fps)
            end_frame = (
                int((accust + exp_dur) * fps) if exp_dur is not None else None
            )

            # Meta columns appended to every row
            meta = {
                "video_id": vid_id,
                "label": v.get("label", vid_id),
                "condition": v["condition"],
                "replicate": v["replicate"],
            }

            def _load_and_tag(filename: str,
                              frame_col: Optional[str] = "frame"
                              ) -> Optional[pd.DataFrame]:
                p = data_dir / filename
                if not p.exists():
                    return None
                try:
                    df = read_metrics_csv(p)
                except Exception as exc:
                    logger.warning(f"Cannot read {p}: {exc}")
                    return None
                # Trim to observation window
                if frame_col and frame_col in df.columns:
                    df = df[df[frame_col] >= accust_frame]
                    if end_frame is not None:
                        df = df[df[frame_col] < end_frame]
                for k, val in meta.items():
                    df.insert(0, k, val)
                return df

            pf = _load_and_tag(_PERFRAME_CSV, "frame")
            if pf is not None:
                # Add time_sec column
                if "frame" in pf.columns and "time_sec" not in pf.columns:
                    pf.insert(pf.columns.get_loc("frame") + 1,
                              "time_sec", pf["frame"] / fps)
                perframe_parts.append(pf)

            ro = _load_and_tag(_ROLLING_CSV, "frame")
            if ro is not None:
                rolling_parts.append(ro)

            cu = _load_and_tag(_CUMULATIVE_CSV, "frame")
            if cu is not None:
                cumulative_parts.append(cu)

            su = _load_and_tag(_SUMMARY_CSV, frame_col=None)
            if su is not None:
                summary_parts.append(su)

            ia = _load_and_tag(_INTERANIMAL_CSV, "frame")
            if ia is not None:
                interanimal_parts.append(ia)

            zt = _load_and_tag(_ZONE_TRANS_CSV, "frame")
            if zt is not None:
                zone_trans_parts.append(zt)

            included_ids.append(vid_id)
            logger.info(f"Aggregated {vid_id} ({v['condition']} rep{v['replicate']})")

        # Write outputs
        self._write_csv(perframe_parts, "metrics_long.csv")
        self._write_csv(rolling_parts, "metrics_rolling_all.csv")
        self._write_csv(cumulative_parts, "metrics_cumulative_all.csv")
        self._write_csv(summary_parts, "session_summary_all.csv")
        self._write_csv(interanimal_parts, "interanimal_all.csv")
        self._write_csv(zone_trans_parts, "zone_transitions_all.csv")

        # Update experiment aggregate metadata
        self.exp.mark_aggregate_built(included_ids)
        logger.info(
            f"Aggregate built: {len(included_ids)} videos → {self.agg_dir}")

        # Auto-run stats report if analysis config is present
        if self.exp.analysis_comparison_pairs:
            try:
                from sleap_pipeline.experiment_analyzer import ExperimentAnalyzer
                analyzer = ExperimentAnalyzer(self.exp)
                json_p, csv_p = analyzer.export_stats_report()
                logger.info(f"  → Stats report: {json_p.name}")
            except Exception as exc:
                logger.warning(f"Stats report failed (non-fatal): {exc}")

    def is_stale(self) -> bool:
        return self.exp.aggregate_is_stale()

    def stale_count(self) -> int:
        return self.exp.stale_video_count()

    # ── Internals ────────────────────────────────────────────────────────────

    def _write_csv(
        self, parts: List[pd.DataFrame], filename: str
    ) -> Optional[Path]:
        if not parts:
            return None
        combined = pd.concat(parts, ignore_index=True)
        out = self.agg_dir / filename
        combined.to_csv(out, index=False)
        logger.info(
            f"  → {filename} ({len(combined)} rows, "
            f"{combined.get('video_id', pd.Series()).nunique()} videos)")
        return out
