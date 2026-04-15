"""Managed/user cell notebook regeneration protocol.

Cells are tagged with ``cell.metadata["pipeline_managed"] = True`` when
owned by the pipeline.  On rebuild, only managed cells are replaced; all
other cells are preserved verbatim.

Usage::

    from sleap_pipeline.notebook_template import build_experiment_notebook
    from sleap_pipeline.experiment import Experiment

    exp = Experiment.load(Path("/data/my_exp"))
    nb_path = build_experiment_notebook(exp)
"""

import logging
import shutil
from pathlib import Path
from typing import Dict, List, Optional

from sleap_pipeline.experiment import Experiment

logger = logging.getLogger(__name__)

try:
    import nbformat
    _HAS_NBFORMAT = True
except ImportError:
    _HAS_NBFORMAT = False


# ── Cell constructors ────────────────────────────────────────────────────────

def _managed_code(source: str, anchor: Optional[str] = None) -> dict:
    """Return an nbformat code cell dict tagged as pipeline-managed."""
    banner = "# === PIPELINE-MANAGED — DO NOT EDIT (overwritten on rebuild) ===\n"
    cell = nbformat.v4.new_code_cell(source=banner + source)
    cell["metadata"]["pipeline_managed"] = True
    if anchor:
        cell["metadata"]["pipeline_anchor"] = anchor
    return cell


def _managed_markdown(source: str, anchor: Optional[str] = None) -> dict:
    """Return an nbformat markdown cell tagged as pipeline-managed."""
    banner = "> 🚫 **PIPELINE-MANAGED** — edits lost on rebuild. Copy to a new cell to customize.\n\n"
    cell = nbformat.v4.new_markdown_cell(source=banner + source)
    cell["metadata"]["pipeline_managed"] = True
    if anchor:
        cell["metadata"]["pipeline_anchor"] = anchor
    return cell


def _anchor_cell(anchor_id: str) -> dict:
    """Hidden managed markdown cell used as a section anchor."""
    cell = nbformat.v4.new_markdown_cell(
        source=f"<!-- SECTION: {anchor_id} -->")
    cell["metadata"]["pipeline_managed"] = True
    cell["metadata"]["pipeline_anchor"] = anchor_id
    return cell


def _user_code(source: str) -> dict:
    """Return a plain (user) code cell — never modified by pipeline."""
    return nbformat.v4.new_code_cell(source=source)


def _user_markdown(source: str) -> dict:
    """Return a plain (user) markdown cell — never modified by pipeline."""
    return nbformat.v4.new_markdown_cell(source=source)


# ── Template definitions ─────────────────────────────────────────────────────

def _experiment_notebook_cells(exp: Experiment) -> List[dict]:
    """Return the full cell list for a fresh experiment-level notebook."""
    name = exp.name
    agg_dir = str(exp.aggregate_dir)
    conditions = exp.conditions

    cells: List[dict] = []

    # ── Section: Setup (managed) ──────────────────────────────────────
    cells.append(_anchor_cell("setup"))
    cells.append(_managed_markdown(
        f"# Experiment: {name}\n\n"
        "Cross-video analysis notebook. "
        "**PIPELINE-MANAGED cells** reload data and must not be edited. "
        "Add your own cells anywhere — they will survive rebuilds."
    ))
    cells.append(_managed_code(
        f"""\
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

AGG_DIR = Path(r"{agg_dir}")
CONDITIONS = {conditions!r}

# Load aggregate data
metrics = pd.read_csv(AGG_DIR / "metrics_long.csv") if (AGG_DIR / "metrics_long.csv").exists() else pd.DataFrame()
summary = pd.read_csv(AGG_DIR / "session_summary_all.csv") if (AGG_DIR / "session_summary_all.csv").exists() else pd.DataFrame()
interanimal = pd.read_csv(AGG_DIR / "interanimal_all.csv") if (AGG_DIR / "interanimal_all.csv").exists() else pd.DataFrame()
zone_trans = pd.read_csv(AGG_DIR / "zone_transitions_all.csv") if (AGG_DIR / "zone_transitions_all.csv").exists() else pd.DataFrame()

print(f"Videos: {{metrics['video_id'].nunique() if not metrics.empty else 0}}")
print(f"Conditions: {{list(metrics['condition'].unique()) if not metrics.empty else []}}")
""",
        anchor="setup",
    ))

    # ── Section: Integrity checks (managed) ──────────────────────────
    cells.append(_anchor_cell("integrity"))
    cells.append(_managed_markdown("## Data Integrity Checks"))
    cells.append(_managed_code(
        """\
# Check for missing data, FPS consistency, zone name alignment
if not metrics.empty:
    print("Videos in aggregate:")
    for vid_id, grp in metrics.groupby("video_id"):
        row = grp.iloc[0]
        print(f"  {vid_id} | {row['condition']} rep{row['replicate']} | frames: {len(grp)}")
    print()
    # Zone names present
    if "zone" in metrics.columns:
        print("Zones:", sorted(metrics["zone"].dropna().unique()))
else:
    print("No aggregate data. Run --aggregate first.")
""",
        anchor="integrity",
    ))

    # ── Section: Time-course plots (user — one-time generation) ───────
    cells.append(_anchor_cell("timecourse"))
    cells.append(_user_markdown(
        "## Time-Course Plots\n\n"
        "Velocity and zone occupancy over time, grouped by condition. "
        "Edit freely — this cell is yours."
    ))
    cells.append(_user_code(
        """\
# Time-course: mean velocity per condition
if not metrics.empty and "velocity" in metrics.columns:
    fig, ax = plt.subplots(figsize=(12, 4))
    for cond, grp in metrics.groupby("condition"):
        by_time = grp.groupby("time_sec")["velocity"].mean()
        ax.plot(by_time.index, by_time.values, label=cond)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Mean velocity (px/frame)")
    ax.set_title("Velocity over time by condition")
    ax.legend()
    plt.tight_layout()
    plt.show()
"""
    ))

    # ── Section: Summary statistics (user — one-time generation) ──────
    cells.append(_anchor_cell("summary_stats"))
    cells.append(_user_markdown(
        "## Summary Statistics\n\n"
        "Per-video scalar summaries grouped by condition. Edit freely."
    ))
    cells.append(_user_code(
        """\
# Boxplot: total distance by condition
if not summary.empty and "total_distance_px" in summary.columns:
    fig, ax = plt.subplots(figsize=(6, 5))
    summary.boxplot(column="total_distance_px", by="condition", ax=ax)
    ax.set_title("Total distance by condition")
    ax.set_xlabel("Condition")
    ax.set_ylabel("Distance (px)")
    plt.suptitle("")
    plt.tight_layout()
    plt.show()
"""
    ))

    # ── Section: Inter-animal (user — one-time generation) ────────────
    cells.append(_anchor_cell("interanimal"))
    cells.append(_user_markdown(
        "## Inter-Animal Metrics\n\n"
        "Distance between animals over time. Edit freely."
    ))
    cells.append(_user_code(
        """\
if not interanimal.empty and "distance_px" in interanimal.columns:
    fig, ax = plt.subplots(figsize=(12, 4))
    for cond, grp in interanimal.groupby("condition"):
        by_time = grp.groupby("time_sec")["distance_px"].mean()
        ax.plot(by_time.index, by_time.values, label=cond)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Inter-animal distance (px)")
    ax.legend()
    plt.tight_layout()
    plt.show()
"""
    ))

    # ── Section: Export (user — one-time generation) ──────────────────
    cells.append(_anchor_cell("export"))
    cells.append(_user_markdown(
        "## Save Figures\n\n"
        "Run cells below to export plots. Edit paths and DPI as needed."
    ))
    cells.append(_user_code(
        """\
# Example: save last figure
# fig.savefig(AGG_DIR / "my_plot.pdf", dpi=300, bbox_inches="tight")
print("Uncomment the line above to save a figure.")
"""
    ))

    return cells


def _per_video_notebook_cells(exp: Experiment, vid_id: str) -> List[dict]:
    """Return cells for a fresh per-video notebook."""
    entry = exp.get_video(vid_id)
    if entry is None:
        raise ValueError(f"Video '{vid_id}' not in experiment.")

    vid_dir = exp.get_video_dir(vid_id)
    data_dir = str(vid_dir / "data")
    label = entry.get("label", vid_id)
    cond = entry["condition"]
    rep = entry["replicate"]
    fps = entry.get("detected_fps") or 25.0

    cells: List[dict] = []

    # ── Setup (managed) ──────────────────────────────────────────────────────
    cells.append(_anchor_cell("setup"))
    cells.append(_managed_markdown(
        f"# {label} — {cond} rep{rep}\n\n"
        f"Per-video analysis notebook for `{vid_id}`.\n\n"
        "**PIPELINE-MANAGED** setup cell loads tracks and metric CSVs. "
        "All plot cells below are yours — edit freely."
    ))
    cells.append(_managed_code(
        f"""\
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

try:
    import sleap_io as sio
    _HAS_SIO = True
except ImportError:
    _HAS_SIO = False
    print("sleap-io not installed; track array unavailable. pip install sleap-io")

DATA_DIR = Path(r"{data_dir}")
FPS = {fps}
VIDEO_ID = "{vid_id}"
CONDITION = "{cond}"
REPLICATE = {rep}

# Load full-length tracks from .slp
tracks, node_names, track_names = None, [], []
if _HAS_SIO:
    _slp = DATA_DIR / "full_length_tracks.slp"
    if not _slp.exists():
        _slp = DATA_DIR / "stitched_shortened_tracks.slp"
    if _slp.exists():
        _labels = sio.load_slp(str(_slp))
        tracks = _labels.numpy()      # (frames, animals, nodes, 2)
        node_names = [n.name for n in _labels.skeletons[0].nodes]
        track_names = [t.name for t in _labels.tracks]
        print(f"Tracks: {{tracks.shape}}  nodes={{node_names}}  animals={{track_names}}")
    else:
        print("No .slp file found in data/ — run Step 5 first.")

# Load metric CSVs
perframe = pd.read_csv(DATA_DIR / "metrics_perframe.csv") if (DATA_DIR / "metrics_perframe.csv").exists() else pd.DataFrame()
rolling = pd.read_csv(DATA_DIR / "metrics_rolling.csv") if (DATA_DIR / "metrics_rolling.csv").exists() else pd.DataFrame()
cumulative = pd.read_csv(DATA_DIR / "metrics_cumulative.csv") if (DATA_DIR / "metrics_cumulative.csv").exists() else pd.DataFrame()
summary = pd.read_csv(DATA_DIR / "session_summary.csv") if (DATA_DIR / "session_summary.csv").exists() else pd.DataFrame()
interanimal = pd.read_csv(DATA_DIR / "interanimal_metrics.csv") if (DATA_DIR / "interanimal_metrics.csv").exists() else pd.DataFrame()

if not perframe.empty and "time_sec" not in perframe.columns and "frame" in perframe.columns:
    perframe["time_sec"] = perframe["frame"] / FPS
if not interanimal.empty and "time_sec" not in interanimal.columns and "frame" in interanimal.columns:
    interanimal["time_sec"] = interanimal["frame"] / FPS

print(f"Per-frame rows: {{len(perframe)}}   Summary rows: {{len(summary)}}")
""",
        anchor="setup",
    ))

    # ── Trajectories (user) ───────────────────────────────────────────────────
    cells.append(_anchor_cell("trajectories"))
    cells.append(_user_markdown(
        "## Trajectories\n\nEdit freely — this cell is yours."
    ))
    cells.append(_user_code(
        """\
if tracks is not None:
    thorax_idx = node_names.index("thorax") if "thorax" in node_names else 0
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    ax = axes[0]
    for t, name in enumerate(track_names):
        x = tracks[:, t, thorax_idx, 0]
        y = tracks[:, t, thorax_idx, 1]
        ax.plot(x, y, alpha=0.5, lw=0.4, label=name)
    ax.set_title("All Trajectories")
    ax.set_xlabel("X (px)"); ax.set_ylabel("Y (px)")
    ax.invert_yaxis(); ax.legend(fontsize=8)

    ax = axes[1]
    for t, name in enumerate(track_names):
        valid = ~np.isnan(tracks[:, t, thorax_idx, 0])
        ax.plot(np.where(valid)[0], [t] * valid.sum(), "|",
                markersize=1, alpha=0.3, label=name)
    ax.set_title("Track Presence Over Time")
    ax.set_xlabel("Frame")
    ax.set_yticks(range(len(track_names)))
    ax.set_yticklabels(track_names)
    plt.tight_layout(); plt.show()
"""
    ))

    # ── Velocity (user) ───────────────────────────────────────────────────────
    cells.append(_anchor_cell("velocity"))
    cells.append(_user_markdown(
        "## Velocity\n\nEdit freely."
    ))
    cells.append(_user_code(
        """\
if not perframe.empty and "velocity" in perframe.columns:
    fig, axes = plt.subplots(1, 2, figsize=(14, 4))
    # Time-series
    ax = axes[0]
    if "animal_id" in perframe.columns:
        for aid, grp in perframe.groupby("animal_id"):
            ax.plot(grp.get("time_sec", grp.index), grp["velocity"],
                    lw=0.6, alpha=0.7, label=str(aid))
    else:
        ax.plot(perframe.get("time_sec", perframe.index), perframe["velocity"], lw=0.6)
    ax.set_xlabel("Time (s)"); ax.set_ylabel("Velocity (px/frame)")
    ax.set_title("Velocity over time"); ax.legend(fontsize=8)
    # Distribution
    ax = axes[1]
    if "animal_id" in perframe.columns:
        for aid, grp in perframe.groupby("animal_id"):
            grp["velocity"].dropna().hist(bins=80, alpha=0.5, ax=ax, label=str(aid))
    else:
        perframe["velocity"].dropna().hist(bins=80, ax=ax)
    ax.set_xlabel("Velocity (px/frame)"); ax.set_ylabel("Count")
    ax.set_title("Velocity distribution"); ax.legend(fontsize=8)
    plt.tight_layout(); plt.show()
"""
    ))

    # ── Zone occupancy (user) ─────────────────────────────────────────────────
    cells.append(_anchor_cell("zones"))
    cells.append(_user_markdown(
        "## Zone Occupancy\n\nEdit freely."
    ))
    cells.append(_user_code(
        """\
if not perframe.empty:
    zone_cols = [c for c in perframe.columns if c.startswith("zone_")]
    if zone_cols:
        occ = perframe[zone_cols].mean()
        occ.plot.bar(figsize=(10, 4))
        plt.title("Mean zone occupancy (fraction of time)")
        plt.ylabel("Fraction"); plt.xticks(rotation=45, ha="right")
        plt.tight_layout(); plt.show()
    else:
        print("No zone columns in perframe CSV.")
"""
    ))

    # ── Inter-animal (user) ───────────────────────────────────────────────────
    cells.append(_anchor_cell("interanimal"))
    cells.append(_user_markdown(
        "## Inter-Animal Distance\n\nEdit freely."
    ))
    cells.append(_user_code(
        """\
if not interanimal.empty:
    dist_cols = [c for c in interanimal.columns if "dist" in c.lower()]
    if dist_cols:
        t_col = "time_sec" if "time_sec" in interanimal.columns else interanimal.index
        interanimal.set_index(t_col)[dist_cols].plot(figsize=(12, 4), alpha=0.8)
        plt.title("Inter-animal distance over time")
        plt.xlabel("Time (s)"); plt.ylabel("Distance (px)")
        plt.tight_layout(); plt.show()
"""
    ))

    # ── Session summary (user) ────────────────────────────────────────────────
    cells.append(_anchor_cell("summary"))
    cells.append(_user_markdown(
        "## Session Summary\n\nEdit freely."
    ))
    cells.append(_user_code("display(summary.T) if not summary.empty else print('No summary data.')"))

    # ── Export (user) ─────────────────────────────────────────────────────────
    cells.append(_anchor_cell("export"))
    cells.append(_user_markdown("## Save Figures / Export\n\nEdit freely."))
    cells.append(_user_code(
        """\
# Save a figure
# fig.savefig(DATA_DIR / "my_plot.pdf", dpi=300, bbox_inches="tight")

# Export tracks to HDF5 (for external tools)
# import h5py
# with h5py.File(DATA_DIR / "tracks.h5", "w") as f:
#     f.create_dataset("tracks", data=tracks, compression="gzip")
#     f.attrs["node_names"] = node_names
print("Uncomment the lines above to save outputs.")
"""
    ))

    return cells


# ── Build / rebuild ──────────────────────────────────────────────────────────

def build_experiment_notebook(exp: Experiment) -> Path:
    """Build or rebuild the experiment-level notebook."""
    if not _HAS_NBFORMAT:
        raise ImportError("nbformat is required. Install with: pip install nbformat")
    path = exp.aggregate_dir / "experiment_notebook.ipynb"
    return _build_notebook(path, lambda: _experiment_notebook_cells(exp))


def build_per_video_notebook(exp: Experiment, vid_id: str) -> Path:
    """Build or rebuild a per-video notebook."""
    if not _HAS_NBFORMAT:
        raise ImportError("nbformat is required. Install with: pip install nbformat")
    vid_dir = exp.get_video_dir(vid_id)
    if vid_dir is None:
        raise ValueError(f"Video '{vid_id}' not in experiment.")
    path = vid_dir / "notebook.ipynb"
    return _build_notebook(path, lambda: _per_video_notebook_cells(exp, vid_id))


def _build_notebook(path: Path, cell_factory) -> Path:
    """Create or update a notebook at *path* using managed/user protocol."""
    if path.exists():
        _backup(path)
        existing_user_cells = _extract_user_cells(path)
        fresh_cells = cell_factory()
        merged = _merge_cells(fresh_cells, existing_user_cells)
        nb = nbformat.v4.new_notebook(cells=merged)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        nb = nbformat.v4.new_notebook(cells=cell_factory())

    nbformat.write(nb, str(path))
    logger.info(f"Notebook written: {path}")
    return path


def _backup(path: Path) -> None:
    backup = path.with_name(path.stem + ".backup.ipynb")
    shutil.copy2(path, backup)


def _extract_user_cells(path: Path) -> Dict[str, List[dict]]:
    """Load existing notebook, return non-managed cells keyed by section anchor."""
    try:
        nb = nbformat.read(str(path), as_version=4)
    except Exception as exc:
        logger.warning(f"Cannot read existing notebook: {exc}. Starting fresh.")
        return {}

    # Group user cells by the section they follow
    user_cells_by_section: Dict[str, List[dict]] = {}
    current_section = "__top__"
    for cell in nb.cells:
        meta = cell.get("metadata", {})
        if meta.get("pipeline_managed"):
            anchor = meta.get("pipeline_anchor")
            if anchor:
                current_section = anchor
        else:
            user_cells_by_section.setdefault(current_section, []).append(cell)

    return user_cells_by_section


def _merge_cells(
    fresh_cells: List[dict],
    user_cells_by_section: Dict[str, List[dict]],
) -> List[dict]:
    """Interleave fresh managed cells with preserved user cells."""
    result: List[dict] = []
    current_anchor = "__top__"

    for cell in fresh_cells:
        meta = cell.get("metadata", {})
        if meta.get("pipeline_managed"):
            anchor = meta.get("pipeline_anchor")
            if anchor and anchor != current_anchor:
                # Flush user cells accumulated under previous section
                result.extend(user_cells_by_section.pop(current_anchor, []))
                current_anchor = anchor
            result.append(cell)
        else:
            # One-time user cell (from template, no tag) — keep as-is
            result.append(cell)

    # Flush remaining user cells from last section
    result.extend(user_cells_by_section.pop(current_anchor, []))

    # Append any orphan user sections (anchors were deleted)
    for section, cells in user_cells_by_section.items():
        if cells:
            logger.warning(
                f"Section anchor '{section}' missing in new template; "
                "appending orphan user cells at end.")
            result.extend(cells)

    return result
