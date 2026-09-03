"""Step 7: interactive track correction in DIPLOMAT's editor.

Replaces the former napari correction window. DIPLOMAT's editor is used instead
because it can **re-run tracking on a corrected fragment** — fix an identity
swap and the Viterbi passes re-solve the frames around it, rather than leaving
you to hand-correct every subsequent frame. It also brings point editing,
identity swapping, per-frame confidence display and undo/redo.

Extensions added for this pipeline live in the vendored copy:
``diplomat/wx_gui/breakpoint_list.py`` adds a ranked, filterable worklist of
flagged frames (Alt+B), so a long video can be worked through systematically
rather than by repeatedly stepping to the next flagged frame.

Requirements
------------
* Step 4 must have run with ``tracking_backend: diplomat`` and a disk-backed
  ``storage_mode``. The editor reloads a ``.dipui`` state file, which is only
  written then — there is no way to reconstruct one from a ``.slp``.
* wxPython, and a display. This opens a desktop window, so run it at the
  machine rather than over a plain SSH session.

After correction the edited poses are written back as
``sleap_predictions/chunk_NNN.predictions.slp``, so Step 5 can be re-run to
regenerate stitched tracks, metrics and the labelled video.
"""

import logging
import shutil
from pathlib import Path
from typing import List, Optional, Tuple

from sleap_pipeline.io_utils import (load_diplomat_csv, numpy_to_labels,
                                     save_slp)


def _find_states(output_dir: Path) -> List[Path]:
    """Locate the ``.dipui`` files written by the DIPLOMAT backend."""
    return sorted((output_dir / "diplomat").glob("chunk_*.dipui"))


def _missing_state_message(output_dir: Path) -> str:
    csvs = sorted((output_dir / "diplomat").glob("chunk_*.csv"))
    slps = sorted((output_dir / "sleap_predictions").glob("*.predictions.slp"))

    if csvs:
        return (
            "DIPLOMAT tracked this session but wrote no .dipui state, so the "
            "correction UI cannot be opened.\n"
            "This happens when diplomat.predictor_settings.storage_mode is "
            "'memory'. Set it to 'hybrid' (or 'disk') and re-run Step 4 with "
            "--force to make the session correctable.")
    if slps:
        return (
            "This session was tracked with the SLEAP backend, which produces no "
            ".dipui state, and DIPLOMAT's editor cannot open it.\n"
            "To correct these tracks, set tracking_backend: diplomat in the "
            "config and re-run Step 4 with --force.")
    return (
        f"No DIPLOMAT state files found in {output_dir / 'diplomat'}. "
        "Run Step 4 first with tracking_backend: diplomat.")


def _require_ui() -> None:
    """Fail early and clearly when the GUI toolkit or a display is absent."""
    try:
        import wx  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "DIPLOMAT's correction UI needs wxPython, which is not installed.\n"
            "    conda install -c conda-forge wxpython\n"
            "(pip often has no usable Linux wheel.)\n"
            f"Original error: {exc}") from exc


def _state_fingerprints(states: List[Path]) -> dict:
    return {p: (p.stat().st_mtime_ns, p.stat().st_size) for p in states}


def _chunk_videos(output_dir: Path) -> List[Path]:
    """Motion-shortened chunks, in the order Step 4 consumed them."""
    from sleap_pipeline.steps.step03_motion_detect import _find_chunks
    return _find_chunks(output_dir / "videos", "motion_shortened") or []


def _localise_state(state: Path, video: Optional[Path], csv: Optional[Path]) -> bool:
    """Repoint a ``.dipui`` at local files when it came from another machine.

    A state file records absolute paths for the source video and the CSV to
    save into. Tracking on a GPU box and correcting on a desktop is the normal
    workflow here, so those paths routinely do not exist on the machine doing
    the correcting: the editor then fails to load the video, and saving writes
    somewhere unexpected. Rewrite them when they are stale, and leave them
    alone when they are not.

    Returns True if anything was changed.
    """
    from diplomat.predictors.sfpe.file_io import DiplomatFPEState

    changed = False
    with open(state, "r+b") as fh:
        with DiplomatFPEState(fh) as st:
            meta = dict(st.get_metadata())
            vm = dict(meta.get("video_metadata", {}))

            orig = vm.get("orig-video-path")
            if video is not None and (not orig or not Path(orig).exists()):
                vm["orig-video-path"] = str(video.resolve())
                changed = True
                logging.info(f"  {state.name}: video path -> {video.name}")

            out = vm.get("output-file-path")
            if csv is not None and (not out or not Path(out).parent.exists()):
                vm["output-file-path"] = str(csv.resolve())
                changed = True
                logging.info(f"  {state.name}: output path -> {csv.name}")

            if changed:
                meta["video_metadata"] = vm
                st.set_metadata(meta)

    return changed


def _csv_for_state(state: Path) -> Optional[Path]:
    """The CSV DIPLOMAT rewrites when the editor saves.

    ``interact`` saves to the ``output-file-path`` recorded at tracking time,
    which is the CSV our Step 4 backend already moved next to the state file.
    """
    candidate = state.with_suffix(".csv")
    return candidate if candidate.exists() else None


def run(output_dir: Path, cfg: dict) -> Tuple[bool, List[Path]]:
    """Open DIPLOMAT's correction editor for this session.

    Parameters
    ----------
    output_dir : Path
        Session output directory.
    cfg : dict
        Pipeline config (uses ``tracking.fps_fallback``).

    Returns
    -------
    changed : bool
        True when at least one chunk's tracks were modified.
    updated : list of Path
        The ``.predictions.slp`` files rewritten from corrected poses.
    """
    _require_ui()

    states = _find_states(output_dir)
    if not states:
        raise RuntimeError(_missing_state_message(output_dir))

    # Imported here, not at module scope: this pulls in torch and the whole
    # tracker, which a user who never corrects should not pay for.
    from sleap_pipeline.diplomat_backend import _require_diplomat
    diplomat = _require_diplomat()

    fps = float((cfg.get("tracking", {}) or {}).get("fps_fallback", 30.0))
    pred_dir = output_dir / "sleap_predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)

    # A state file may have been produced on another machine (tracking on a GPU
    # box, correcting on a desktop is the normal split), in which case the paths
    # baked into it point nowhere here.
    videos = _chunk_videos(output_dir)
    for i, state in enumerate(states):
        _localise_state(
            state,
            videos[i] if i < len(videos) else None,
            _csv_for_state(state),
        )

    logging.info(
        f"Opening DIPLOMAT correction UI for {len(states)} chunk(s). "
        "Close the window when done; edits are saved on exit.")
    logging.info("  Alt+B opens the ranked breakpoint worklist.")

    before = _state_fingerprints(states)

    # interact() opens each state in turn, runs the frame passes on exit, and
    # writes the corrected poses back to that run's CSV.
    diplomat.interact(state=[str(p) for p in states])

    after = _state_fingerprints(_find_states(output_dir))

    updated: List[Path] = []
    changed = False

    for i, state in enumerate(states):
        touched = after.get(state) != before.get(state)
        csv_path = _csv_for_state(state)
        if csv_path is None:
            logging.warning(
                f"  {state.name}: no corrected CSV found; leaving .slp as is")
            continue
        if not touched:
            logging.info(f"  {state.name}: unchanged")
            continue

        changed = True
        stem = state.stem                      # chunk_NNN
        output_slp = pred_dir / f"{stem}.predictions.slp"

        try:
            tracks, node_names, track_names = load_diplomat_csv(csv_path)
            labels = numpy_to_labels(
                tracks, node_names,
                video_path=None,
                track_names=track_names,
                fps=fps,
                provenance={"backend": "diplomat", "corrected": True,
                            "source_csv": str(csv_path)},
            )
            # Keep the pre-correction predictions; correction is destructive and
            # the editor has already overwritten the CSV by this point.
            if output_slp.exists():
                backup = output_slp.with_suffix(".uncorrected.slp")
                if not backup.exists():
                    shutil.copy2(output_slp, backup)
            save_slp(labels, output_slp)
        except Exception as exc:
            logging.error(f"  {stem}: could not write corrected .slp — {exc}")
            continue

        updated.append(output_slp)
        logging.info(f"  {stem}: corrected -> {output_slp.name}")

    if changed:
        logging.info(
            "Corrections applied. Re-run Step 5 to regenerate stitched tracks, "
            "metrics and the labelled video.")
    else:
        logging.info("No changes were saved.")

    return changed, updated
