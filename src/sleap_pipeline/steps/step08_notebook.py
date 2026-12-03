"""Step 8: Generate the per-video analysis notebook and standard figures.

Produces (or updates) a notebook at ``<vid_dir>/notebook.ipynb`` using the
managed/user cell protocol from ``notebook_template``.  Managed cells are
refreshed on rebuild; user-added or user-edited cells are preserved.

The notebook contains:
- Managed setup cell: loads tracks from ``.slp`` and metric CSVs
- User-editable plot cells: trajectory, velocity, zone occupancy, inter-animal

It also renders the standard figure set into ``<vid_dir>/plots/`` so a session
can be reviewed (and a QC problem spotted) without launching Jupyter.  Figure
failures are logged, never fatal: a notebook is still worth having if one
figure could not be drawn.

This step must run after Step 7 (metrics CSVs must exist). Step 7 was
split out of Step 5 so manual correction sits between the algorithmic
quality work and everything derived from it.
"""

import logging
from pathlib import Path


def run(output_dir: Path, cfg: dict, state=None,
        exp=None, vid_id: str = "", figures: bool = True) -> Path:
    """Generate or rebuild the per-video analysis notebook and figures.

    Parameters
    ----------
    output_dir : Path
        Per-video session directory.
    cfg : dict
        Pipeline config; drives figure style, palette and metric thresholds.
    state : PipelineState, optional
    exp : Experiment, optional
        Parent experiment. Required to call notebook_template.
    vid_id : str
        Video ID within the experiment.
    figures : bool
        Render the standard figure set into ``plots/``. Set False to rebuild
        only the notebook.

    Returns
    -------
    Path
        Path to the notebook file.
    """
    if figures:
        try:
            from sleap_pipeline.plots import render_session_figures
            render_session_figures(output_dir, cfg)
        except Exception as exc:
            logging.error(f"Step 6: figure generation failed: {exc}")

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

    nb_path = build_per_video_notebook(
        exp, vid_id, anchor_node=(cfg.get("tracking", {}) or {}).get("anchor_node"))
    logging.info(f"Step 8 complete -> {nb_path}")
    return nb_path
