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
from sleap_pipeline.notebook_blocks import load_blocks_for_notebook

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
from sleap_pipeline.io_utils import read_metrics_csv
import seaborn as sns
from pathlib import Path

AGG_DIR = Path(r"{agg_dir}")
CONDITIONS = {conditions!r}

# Load aggregate data
metrics = read_metrics_csv(AGG_DIR / "metrics_long.csv") if (AGG_DIR / "metrics_long.csv").exists() else pd.DataFrame()
summary = read_metrics_csv(AGG_DIR / "session_summary_all.csv") if (AGG_DIR / "session_summary_all.csv").exists() else pd.DataFrame()
interanimal = read_metrics_csv(AGG_DIR / "interanimal_all.csv") if (AGG_DIR / "interanimal_all.csv").exists() else pd.DataFrame()
zone_trans = read_metrics_csv(AGG_DIR / "zone_transitions_all.csv") if (AGG_DIR / "zone_transitions_all.csv").exists() else pd.DataFrame()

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

    # ── User block library ────────────────────────────────────────────────────
    blocks = load_blocks_for_notebook("experiment")
    if blocks:
        cells.append(_anchor_cell("user_blocks"))
        cells.append(_user_markdown(
            "## Custom Blocks\n\n"
            "Cells below are injected from your block library "
            "(`~/.sleap_pipeline/blocks/`). "
            "Edit freely — they are yours."
        ))
        for title, source in blocks:
            cells.append(_user_code(f"# {title}\n{source}"))

    return cells


def _per_video_notebook_cells(exp: Experiment, vid_id: str,
                              anchor_node: Optional[str] = None) -> List[dict]:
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
from sleap_pipeline.io_utils import read_metrics_csv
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

# The part positions are reported at (tracking.anchor_node, else thorax, else
# the middle of the body).
from sleap_pipeline.body import resolve_anchor
ANCHOR = resolve_anchor(node_names, {{"tracking": {{"anchor_node": {anchor_node!r}}}}}) if node_names else 0

# Load metric CSVs
perframe = read_metrics_csv(DATA_DIR / "metrics_perframe.csv") if (DATA_DIR / "metrics_perframe.csv").exists() else pd.DataFrame()
rolling = read_metrics_csv(DATA_DIR / "metrics_rolling.csv") if (DATA_DIR / "metrics_rolling.csv").exists() else pd.DataFrame()
cumulative = read_metrics_csv(DATA_DIR / "metrics_cumulative.csv") if (DATA_DIR / "metrics_cumulative.csv").exists() else pd.DataFrame()
summary = read_metrics_csv(DATA_DIR / "session_summary.csv") if (DATA_DIR / "session_summary.csv").exists() else pd.DataFrame()
interanimal = read_metrics_csv(DATA_DIR / "interanimal_metrics.csv") if (DATA_DIR / "interanimal_metrics.csv").exists() else pd.DataFrame()

if not perframe.empty and "time_sec" not in perframe.columns and "frame" in perframe.columns:
    perframe["time_sec"] = perframe["frame"] / FPS
if not interanimal.empty and "time_sec" not in interanimal.columns and "frame" in interanimal.columns:
    interanimal["time_sec"] = interanimal["frame"] / FPS

print(f"Per-frame rows: {{len(perframe)}}   Summary rows: {{len(summary)}}")
""",
        anchor="setup",
    ))

    # ── Trajectories & presence (user) ───────────────────────────────────────
    cells.append(_anchor_cell("trajectories"))
    cells.append(_user_markdown(
        "## Trajectories\n\nEdit freely — this cell is yours."
    ))
    cells.append(_user_code(
        """\
if tracks is not None:
    ki = ANCHOR
    colours = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    ax = axes[0]
    for t, name in enumerate(track_names):
        x = tracks[:, t, ki, 0]; y = tracks[:, t, ki, 1]
        ax.plot(x, y, alpha=0.5, lw=0.5, color=colours[t % len(colours)], label=name)
    ax.set_title("Trajectories"); ax.set_xlabel("X (px)"); ax.set_ylabel("Y (px)")
    ax.invert_yaxis(); ax.legend(fontsize=8)
    ax = axes[1]
    for t, name in enumerate(track_names):
        valid = ~np.isnan(tracks[:, t, ki, 0])
        ax.plot(np.where(valid)[0] / FPS, [t] * valid.sum(), "|",
                ms=1, alpha=0.3, color=colours[t % len(colours)], label=name)
    ax.set_title("Track Presence"); ax.set_xlabel("Time (s)")
    ax.set_yticks(range(len(track_names))); ax.set_yticklabels(track_names)
    plt.tight_layout(); plt.show()
else:
    print("tracks is None — run pipeline steps first.")
"""
    ))

    # ── Velocity & immobility (user) ─────────────────────────────────────────
    cells.append(_anchor_cell("velocity"))
    cells.append(_user_markdown(
        "## Velocity & Immobility\n\nEdit freely."
    ))
    cells.append(_user_code(
        """\
vel_col = "velocity_px_s" if "velocity_px_s" in perframe.columns else \
          next((c for c in perframe.columns if "veloc" in c.lower()), None)
if not perframe.empty and vel_col:
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    # Time-series
    ax = axes[0]
    for tid, grp in perframe.groupby("track_id"):
        lbl = track_names[tid] if tid < len(track_names) else f"track_{tid}"
        ax.plot(grp["time_sec"], grp[vel_col], lw=0.5, alpha=0.7, label=lbl)
    ax.set_xlabel("Time (s)"); ax.set_ylabel("Speed (px/s)")
    ax.set_title("Speed over time"); ax.legend(fontsize=8)
    # Distribution
    ax = axes[1]
    for tid, grp in perframe.groupby("track_id"):
        lbl = track_names[tid] if tid < len(track_names) else f"track_{tid}"
        grp[vel_col].dropna().hist(bins=60, alpha=0.55, ax=ax, label=lbl)
    ax.set_xlabel("Speed (px/s)"); ax.set_ylabel("Count")
    ax.set_title("Speed distribution"); ax.legend(fontsize=8)
    # Immobility fraction per track
    ax = axes[2]
    if "freezing" in perframe.columns:
        frz = perframe.groupby("track_id")["freezing"].mean()
        labels = [track_names[t] if t < len(track_names) else f"track_{t}" for t in frz.index]
        ax.bar(labels, frz.values * 100, alpha=0.8)
        ax.set_ylabel("Immobility (%)"); ax.set_title("Immobility fraction")
        ax.set_ylim(0, 100)
    else:
        ax.set_title("(no freezing column)")
    plt.tight_layout(); plt.show()
"""
    ))

    # ── Zone occupancy & spatial heatmap (user) ───────────────────────────────
    cells.append(_anchor_cell("zones"))
    cells.append(_user_markdown(
        "## Zone Occupancy & Heatmap\n\nEdit freely."
    ))
    cells.append(_user_code(
        """\
if not perframe.empty and "zone" in perframe.columns:
    zones = [z for z in perframe["zone"].unique() if z != "None"]
    if zones:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        # Occupancy fraction per zone per animal
        occ = perframe[perframe["zone"] != "None"].groupby(
            ["track_id", "zone"]).size().unstack(fill_value=0)
        occ = occ.div(perframe.groupby("track_id").size(), axis=0)
        occ.index = [track_names[t] if t < len(track_names) else f"track_{t}" for t in occ.index]
        occ.plot(kind="bar", ax=axes[0], alpha=0.8)
        axes[0].set_title("Zone occupancy fraction"); axes[0].set_ylabel("Fraction")
        axes[0].tick_params(axis="x", rotation=30); axes[0].legend(fontsize=8)
        # Position heatmap (first animal)
        if "x_px" in perframe.columns:
            sub0 = perframe[perframe["track_id"] == perframe["track_id"].iloc[0]]
            hm, xe, ye = np.histogram2d(
                sub0["x_px"].dropna(), sub0["y_px"].dropna(), bins=40)
            axes[1].imshow(hm.T, origin="lower", aspect="auto", cmap="hot",
                           extent=[xe[0], xe[-1], ye[0], ye[-1]])
            axes[1].set_title(f"Position heatmap — {sub0['track_id'].iloc[0]}")
            axes[1].set_xlabel("X (px)"); axes[1].set_ylabel("Y (px)")
        plt.tight_layout(); plt.show()
    else:
        print("No zones defined. Draw zones in Step 1 ROI selection.")
"""
    ))

    # ── Locomotion summary (user) ─────────────────────────────────────────────
    cells.append(_anchor_cell("locomotion_summary"))
    cells.append(_user_markdown(
        "## Locomotion Summary\n\n"
        "Path length, net displacement, straightness index per animal. Edit freely."
    ))
    cells.append(_user_code(
        """\
if tracks is not None:
    ki = ANCHOR
    rows = []
    for t, name in enumerate(track_names):
        xy = tracks[:, t, ki, :]
        valid = ~np.isnan(xy[:, 0])
        if valid.sum() < 5:
            continue
        x, y = xy[valid, 0], xy[valid, 1]
        L = float(np.sum(np.sqrt(np.diff(x)**2 + np.diff(y)**2)))
        D = float(np.sqrt((x[-1]-x[0])**2 + (y[-1]-y[0])**2))
        rows.append({"animal": name,
                     "path_length_px": round(L, 1),
                     "net_displacement_px": round(D, 1),
                     "straightness_index": round(D/L if L > 0 else 0, 3),
                     "tortuosity": round(L/max(D, 1), 2)})
    df_loco = pd.DataFrame(rows).set_index("animal")
    display(df_loco)
    df_loco[["path_length_px", "net_displacement_px"]].plot(
        kind="bar", figsize=(10, 4), alpha=0.8)
    plt.title("Path length vs net displacement"); plt.tight_layout(); plt.show()
"""
    ))

    # ── Inter-animal (user) ───────────────────────────────────────────────────
    cells.append(_anchor_cell("interanimal"))
    cells.append(_user_markdown(
        "## Inter-Animal Distance & Proximity\n\nEdit freely."
    ))
    cells.append(_user_code(
        """\
if not interanimal.empty and "distance_px" in interanimal.columns:
    PROX_THRESH = 80  # px — adjust to your arena/animal size
    fig, axes = plt.subplots(1, 2, figsize=(14, 4))
    # Distance time-series per dyad
    ax = axes[0]
    for (a, b), grp in interanimal.groupby(["track_a", "track_b"]):
        la = track_names[a] if a < len(track_names) else f"t{a}"
        lb = track_names[b] if b < len(track_names) else f"t{b}"
        ax.plot(grp["time_sec"], grp["distance_px"], lw=0.6, alpha=0.8, label=f"{la}↔{lb}")
    ax.axhline(PROX_THRESH, color="r", ls="--", lw=1, label=f"prox={PROX_THRESH}px")
    ax.set_xlabel("Time (s)"); ax.set_ylabel("Distance (px)")
    ax.set_title("Inter-animal distance"); ax.legend(fontsize=8)
    # Proximity time summary
    ax = axes[1]
    dyad_prox = interanimal.groupby(["track_a", "track_b"]).apply(
        lambda g: (g["distance_px"] < PROX_THRESH).sum() / FPS)
    labels = [f"t{a}↔t{b}" for a, b in dyad_prox.index]
    ax.bar(labels, dyad_prox.values, alpha=0.8)
    ax.set_ylabel("Proximity time (s)"); ax.set_title(f"Time within {PROX_THRESH}px")
    ax.tick_params(axis="x", rotation=30)
    plt.tight_layout(); plt.show()
"""
    ))

    # ── Session summary (user) ────────────────────────────────────────────────
    cells.append(_anchor_cell("summary"))
    cells.append(_user_markdown(
        "## Session Summary\n\nEdit freely."
    ))
    cells.append(_user_code(
        """\
if not summary.empty:
    display(summary.T)
    # Quick bar chart of key scalar metrics
    scalar_cols = [c for c in summary.columns
                   if c not in ("track_id", "starting_zone") and
                   summary[c].dtype in (float, int, "float64", "int64")][:6]
    if scalar_cols:
        fig, axes = plt.subplots(1, len(scalar_cols), figsize=(3*len(scalar_cols), 4))
        if len(scalar_cols) == 1:
            axes = [axes]
        for ax, col in zip(axes, scalar_cols):
            labels = [track_names[int(t)] if int(t) < len(track_names) else f"t{int(t)}"
                      for t in summary["track_id"]]
            ax.bar(labels, summary[col], alpha=0.8)
            ax.set_title(col.replace("_", " "), fontsize=8)
            ax.tick_params(axis="x", rotation=30, labelsize=7)
        plt.suptitle("Session summary metrics", fontweight="bold")
        plt.tight_layout(); plt.show()
else:
    print("No summary data. Run Step 5 (metrics) first.")
"""
    ))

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

    # ── User block library ────────────────────────────────────────────────────
    blocks = load_blocks_for_notebook("per_video")
    if blocks:
        cells.append(_anchor_cell("user_blocks"))
        cells.append(_user_markdown(
            "## Custom Blocks\n\n"
            "Cells below are injected from your block library "
            "(`~/.sleap_pipeline/blocks/`). "
            "Edit freely — they are yours."
        ))
        for title, source in blocks:
            cells.append(_user_code(f"# {title}\n{source}"))

    return cells


# ── Build / rebuild ──────────────────────────────────────────────────────────

def build_experiment_notebook(exp: Experiment) -> Path:
    """Build or rebuild the experiment-level notebook."""
    if not _HAS_NBFORMAT:
        raise ImportError("nbformat is required. Install with: pip install nbformat")
    path = exp.aggregate_dir / "experiment_notebook.ipynb"
    return _build_notebook(path, lambda: _experiment_notebook_cells(exp))


def build_per_video_notebook(exp: Experiment, vid_id: str,
                             anchor_node: Optional[str] = None) -> Path:
    """Build or rebuild a per-video notebook."""
    if not _HAS_NBFORMAT:
        raise ImportError("nbformat is required. Install with: pip install nbformat")
    vid_dir = exp.get_video_dir(vid_id)
    if vid_dir is None:
        raise ValueError(f"Video '{vid_id}' not in experiment.")
    path = vid_dir / "notebook.ipynb"
    return _build_notebook(
        path, lambda: _per_video_notebook_cells(exp, vid_id, anchor_node))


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
