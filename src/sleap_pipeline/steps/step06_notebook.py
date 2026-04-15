"""Step 6: Generate per-video Jupyter analysis notebook.

Produces (or updates) a notebook at ``<vid_dir>/notebook.ipynb`` using the
managed/user cell protocol from ``notebook_template``.  Managed cells are
refreshed on rebuild; user-added or user-edited cells are preserved.

The notebook contains:
- Managed setup cell: loads tracks from ``.slp`` and metric CSVs
- User-editable plot cells: trajectory, velocity, zone occupancy, inter-animal

This step must run after Step 5 (metrics CSVs must exist).
"""

import logging
from pathlib import Path


def run(output_dir: Path, cfg: dict, state=None,
        exp=None, vid_id: str = "") -> Path:
    """Generate or rebuild the per-video analysis notebook.

    Parameters
    ----------
    output_dir : Path
        Per-video session directory.
    cfg : dict
        Pipeline config (unused; reserved for future cell customisation).
    state : PipelineState, optional
    exp : Experiment, optional
        Parent experiment. Required to call notebook_template.
    vid_id : str
        Video ID within the experiment.

    Returns
    -------
    Path
        Path to the notebook file.
    """
    try:
        from sleap_pipeline.notebook_template import build_per_video_notebook
    except ImportError as exc:
        raise ImportError(
            "nbformat is required for notebook generation. "
            "Install with: pip install nbformat") from exc

    if exp is None or not vid_id:
        logging.warning(
            "Step 6: exp or vid_id not provided — skipping notebook generation.")
        return output_dir / "notebook.ipynb"

    nb_path = build_per_video_notebook(exp, vid_id)
    logging.info(f"Step 6 complete -> {nb_path}")
    return nb_path
