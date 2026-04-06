"""Step 11: Generate a Jupyter notebook for interactive analysis.

Loads data from .slp files (native SLEAP format) and metric CSVs.
Includes an optional cell for exporting tracks to HDF5 format.
"""

import logging
from pathlib import Path


def run(output_dir: Path, cfg: dict, vid_id: str = "") -> Path:
    """Generate a pre-populated Jupyter analysis notebook.

    Parameters
    ----------
    output_dir : Path
        Session output directory.
    cfg : dict
        Pipeline config.
    vid_id : str
        Session identifier.

    Returns
    -------
    Path
        Path to the generated notebook.
    """
    import nbformat

    nb_path = output_dir / f"analysis_{vid_id or 'session'}.ipynb"

    if nb_path.exists():
        logging.info(f"Notebook exists: {nb_path.name} — skipping")
        return nb_path

    nb = nbformat.v4.new_notebook()
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }

    cells = [
        _md_cell(f"# SLEAP Pipeline Analysis: {vid_id or 'Session'}\n\n"
                 "Auto-generated notebook for exploring tracking results.\n\n"
                 "**Data format:** SLEAP `.slp` files (loaded via `sleap-io`).\n"
                 "Use `labels.numpy()` to get tracks as a "
                 "`(frames, animals, nodes, 2)` array."),

        _code_cell(
            "# --- Imports & Data Loading ---\n"
            "import numpy as np\n"
            "import pandas as pd\n"
            "import matplotlib.pyplot as plt\n"
            "import sleap_io as sio\n"
            "from pathlib import Path\n"
            "\n"
            f"OUTPUT_DIR = Path(r'{output_dir}')\n"
            "DATA_DIR = OUTPUT_DIR / 'data'\n"
            "\n"
            "# Load tracks from .slp file (SLEAP native format)\n"
            "slp_path = DATA_DIR / 'full_length_tracks.slp'\n"
            "if not slp_path.exists():\n"
            "    slp_path = DATA_DIR / 'stitched_shortened_tracks.slp'\n"
            "\n"
            "labels = sio.load_slp(str(slp_path))\n"
            "tracks = labels.numpy()  # shape: (n_frames, n_animals, n_nodes, 2)\n"
            "node_names = [n.name for n in labels.skeletons[0].nodes]\n"
            "track_names = [t.name for t in labels.tracks]\n"
            "n_frames, n_animals, n_nodes, _ = tracks.shape\n"
            "\n"
            "print(f'Loaded: {slp_path.name}')\n"
            "print(f'Tracks shape: {tracks.shape}')\n"
            "print(f'Animals: {track_names}')\n"
            "print(f'Nodes: {node_names}')\n"
            "print(f'Frames: {n_frames}')\n"
            "\n"
            "# Load CSVs\n"
            "perframe = pd.read_csv(DATA_DIR / 'metrics_perframe.csv')\n"
            "rolling = pd.read_csv(DATA_DIR / 'metrics_rolling.csv')\n"
            "summary = pd.read_csv(DATA_DIR / 'session_summary.csv')\n"
            "print(f'Per-frame metrics: {perframe.shape}')\n"
            "print(f'Summary: {summary.shape}')"
        ),

        _md_cell("## SLEAP Labels Metadata\n\n"
                 "Explore the SLEAP Labels object for instance-level details."),
        _code_cell(
            "# SLEAP Labels overview\n"
            "print(f'Videos: {len(labels.videos)}')\n"
            "print(f'Skeletons: {len(labels.skeletons)}')\n"
            "print(f'Tracks: {len(labels.tracks)}')\n"
            "print(f'Labeled frames: {len(labels.labeled_frames)}')\n"
            "print(f'Suggestions: {len(labels.suggestions)}')\n"
            "print(f'Provenance: {labels.provenance}')\n"
            "\n"
            "# Check for user-corrected instances\n"
            "n_user = sum(\n"
            "    1 for lf in labels.labeled_frames\n"
            "    for inst in lf.instances\n"
            "    if type(inst) is sio.Instance\n"
            ")\n"
            "n_pred = sum(\n"
            "    1 for lf in labels.labeled_frames\n"
            "    for inst in lf.instances\n"
            "    if type(inst) is sio.PredictedInstance\n"
            ")\n"
            "print(f'\\nUser-corrected instances: {n_user}')\n"
            "print(f'Predicted instances: {n_pred}')"
        ),

        _md_cell("## Trajectory Visualization"),
        _code_cell(
            "fig, axes = plt.subplots(1, 2, figsize=(16, 7))\n"
            "\n"
            "# All tracks overlaid\n"
            "ax = axes[0]\n"
            "thorax_idx = node_names.index('thorax') if 'thorax' in node_names else 0\n"
            "for t in range(n_animals):\n"
            "    x = tracks[:, t, thorax_idx, 0]\n"
            "    y = tracks[:, t, thorax_idx, 1]\n"
            "    ax.plot(x, y, alpha=0.5, linewidth=0.3, label=track_names[t])\n"
            "ax.set_title('All Trajectories')\n"
            "ax.set_xlabel('X (px)'); ax.set_ylabel('Y (px)')\n"
            "ax.invert_yaxis()\n"
            "ax.legend(fontsize=7)\n"
            "\n"
            "# Per-track presence\n"
            "ax = axes[1]\n"
            "for t in range(n_animals):\n"
            "    valid = ~np.isnan(tracks[:, t, thorax_idx, 0])\n"
            "    ax.plot(np.where(valid)[0], [t] * np.sum(valid), '|',\n"
            "            markersize=1, alpha=0.3, label=track_names[t])\n"
            "ax.set_title('Track Presence Over Time')\n"
            "ax.set_xlabel('Frame')\n"
            "ax.set_yticks(range(n_animals))\n"
            "ax.set_yticklabels(track_names)\n"
            "plt.tight_layout()\n"
            "plt.show()"
        ),

        _md_cell("## Velocity Distributions"),
        _code_cell(
            "fig, ax = plt.subplots(figsize=(10, 5))\n"
            "for t in range(n_animals):\n"
            "    col = f'vel_track{t}'\n"
            "    if col in perframe.columns:\n"
            "        perframe[col].dropna().hist(\n"
            "            bins=100, alpha=0.5, ax=ax, label=track_names[t])\n"
            "ax.set_xlabel('Velocity (px/frame)')\n"
            "ax.set_ylabel('Count')\n"
            "ax.set_title('Velocity Distribution')\n"
            "ax.legend()\n"
            "plt.show()"
        ),

        _md_cell("## Zone Occupancy"),
        _code_cell(
            "zone_cols = [c for c in perframe.columns if c.startswith('zone_')]\n"
            "if zone_cols:\n"
            "    zone_data = perframe[zone_cols].mean()\n"
            "    zone_data.plot.bar(figsize=(10, 4))\n"
            "    plt.title('Mean Zone Occupancy')\n"
            "    plt.ylabel('Fraction of time')\n"
            "    plt.xticks(rotation=45, ha='right')\n"
            "    plt.tight_layout()\n"
            "    plt.show()\n"
            "else:\n"
            "    print('No zone columns found.')"
        ),

        _md_cell("## Inter-Animal Distances"),
        _code_cell(
            "try:\n"
            "    inter = pd.read_csv(DATA_DIR / 'interanimal_metrics.csv')\n"
            "    dist_cols = [c for c in inter.columns if 'dist' in c.lower()]\n"
            "    if dist_cols:\n"
            "        inter[dist_cols].plot(figsize=(14, 4), alpha=0.7)\n"
            "        plt.title('Inter-Animal Distances Over Time')\n"
            "        plt.xlabel('Frame')\n"
            "        plt.ylabel('Distance (px)')\n"
            "        plt.legend(fontsize=7)\n"
            "        plt.show()\n"
            "except FileNotFoundError:\n"
            "    print('No interanimal metrics file found.')"
        ),

        _md_cell("## Session Summary"),
        _code_cell("summary.T"),

        _md_cell("## Export to HDF5 (Optional)\n\n"
                 "Run this cell to export the SLEAP tracks to HDF5 format "
                 "for use with external tools."),
        _code_cell(
            "# --- Optional: Export to HDF5 ---\n"
            "import h5py\n"
            "\n"
            "h5_path = DATA_DIR / 'exported_tracks.h5'\n"
            "with h5py.File(h5_path, 'w') as f:\n"
            "    f.create_dataset('tracks', data=tracks,\n"
            "                     compression='gzip', compression_opts=4)\n"
            "    f.create_dataset('node_names',\n"
            "                     data=np.array(node_names, dtype='S'))\n"
            "    f.attrs['n_frames'] = n_frames\n"
            "    f.attrs['n_animals'] = n_animals\n"
            "    f.attrs['n_nodes'] = n_nodes\n"
            "    f.attrs['track_names'] = track_names\n"
            "\n"
            "print(f'Exported HDF5 -> {h5_path}')\n"
            "print(f'  tracks: {tracks.shape}')\n"
            "print(f'  node_names: {node_names}')\n"
            "print(f'  track_names: {track_names}')"
        ),

        _md_cell("## Custom Exploration\n\n"
                 "Use the cells below for your own analysis."),
        _code_cell("# Your analysis here\n"),
    ]

    nb.cells = cells
    nbformat.write(nb, str(nb_path))
    logging.info(f"Step 11 complete -> {nb_path.name}")
    return nb_path


def _md_cell(source):
    import nbformat
    return nbformat.v4.new_markdown_cell(source)


def _code_cell(source):
    import nbformat
    return nbformat.v4.new_code_cell(source)
