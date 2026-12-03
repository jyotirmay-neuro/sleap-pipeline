"""Step 6: interactive track correction in DIPLOMAT's editors.

Two modes, set by ``diplomat.correction_mode``:

``tweak`` (default)
    Step 5's *linked* tracks (A1..An) are exported to ``correction/`` and
    opened in ``diplomat tweak``, the light editor. Edits are taken back as
    they are and written over ``data/stitched_shortened_tracks.slp`` (the
    original kept as ``.uncorrected.slp``); Step 7 then expands them. Nothing
    is re-linked, so a fixed swap stays fixed and animals keep their numbers.
    Works for either tracking backend; see :mod:`sleap_pipeline.correction`.

``interact``
    The raw tracking state (``.dipui``) opens in the full editor, which can
    **re-run tracking on a corrected fragment**. The corrected poses replace
    the chunk predictions and Step 5 must re-link them, which can reorder
    identities again. Requirements below apply to this mode only.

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

# Recorded in the .dipui once the stitch identities have been applied. Applying
# a permutation twice scrambles the tracks, and a user can reopen the editor
# any number of times, so this has to be idempotent.
STITCH_APPLIED_KEY = "sleap_pipeline_stitch_applied"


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


def _align_state_to_stitched_identities(state: Path, csv: Optional[Path],
                                        cfg: dict) -> bool:
    """Make the editor show the identities the analysis uses.

    The editor reads raw per-chunk tracking, where "Body 3" is whatever slot
    the tracker happened to use. Step 5 then links fragments and repacks them,
    so the animal a user sees in their metrics is a different one. Correcting
    identities that no downstream file uses is worse than not correcting them.

    Fragment linking is a per-frame permutation of body slots, so it can be
    replayed onto the state file exactly. The rest of Step 5 -- the likelihood
    cutoff, interpolation, timeline expansion -- either should not be replayed
    or cannot be, and is recomputed after correction instead.
    """
    from diplomat.predictors.sfpe.file_io import DiplomatFPEState

    from sleap_pipeline.diplomat_stitch_bridge import apply_plan_to_state
    from sleap_pipeline.stitcher import GlobalStitcher

    if csv is None or not csv.exists():
        logging.warning(f"  {state.name}: no CSV, cannot align identities")
        return False

    with open(state, "r+b") as fh:
        with DiplomatFPEState(fh) as st:
            if dict(st.get_metadata()).get(STITCH_APPLIED_KEY):
                logging.info(f"  {state.name}: identities already aligned")
                return False

    tracks, node_names, track_names = load_diplomat_csv(csv)
    n_bodies, n_parts = len(track_names), len(node_names)

    plan = GlobalStitcher(node_names, cfg).stitch_plan(tracks)
    changed = apply_plan_to_state(state, plan, n_bodies, n_parts)

    with open(state, "r+b") as fh:
        with DiplomatFPEState(fh) as st:
            meta = dict(st.get_metadata())
            meta[STITCH_APPLIED_KEY] = True
            st.set_metadata(meta)
    return changed > 0


def run(output_dir: Path, cfg: dict) -> Tuple[bool, List[Path]]:
    """Correct this session's tracks; see the module docstring for the modes.

    Returns whether anything changed and the files rewritten.
    """
    mode = str((cfg.get("diplomat", {}) or {}).get("correction_mode", "tweak")).lower()
    if mode == "interact":
        return _run_interact(output_dir, cfg)
    if mode != "tweak":
        raise ValueError(f"diplomat.correction_mode must be tweak or interact, got {mode!r}")
    return _run_tweak(output_dir, cfg)


def _run_tweak(output_dir: Path, cfg: dict) -> Tuple[bool, List[Path]]:
    """Edit the linked tracks in ``diplomat tweak`` and take the edits back."""
    from sleap_pipeline import correction as corr
    from sleap_pipeline.steps.step07_expand_metrics import _load_stitched

    stitched, node_names, skeleton, track_names = _load_stitched(output_dir, cfg)
    track_names = track_names or [f"A{t + 1}" for t in range(stitched.shape[1])]
    slp_path = output_dir / "data" / "stitched_shortened_tracks.slp"
    videos = _chunk_videos(output_dir)

    found = corr.read_corrections(output_dir, node_names)
    if found is not None and not corr.same_tracks(found["baseline"], stitched).all() \
            and not corr.same_tracks(found["tracks"], stitched).all():
        # Neither the export nor its edits match the tracks any more: Step 5
        # re-linked since. The edits belong to tracks that no longer exist.
        corr.set_aside(output_dir, "Step 5 re-linked since this export")
        found = None
    if found is None:
        corr.export_for_correction(
            output_dir, stitched, node_names,
            corr.chunk_frame_counts(output_dir, stitched.shape[0]), videos)

    csvs = corr.correction_files(corr.correction_dir(output_dir))
    if len(videos) < len(csvs):
        raise RuntimeError(
            f"{len(csvs)} correction file(s) but {len(videos)} motion-shortened "
            f"video(s) in {output_dir / 'videos'}; tweak needs the video beside each.")

    _require_ui()
    from sleap_pipeline.diplomat_backend import _require_diplomat
    diplomat = _require_diplomat()
    logging.info(f"Opening diplomat tweak for {len(csvs)} file(s). Body<k> is "
                 f"animal A<k>. Save, then close the window to continue.")
    diplomat.tweak(videos=[str(v) for v in videos[:len(csvs)]],
                   csvs=[str(c) for c in csvs])

    return apply_tweaks(output_dir, cfg, stitched, node_names, skeleton, track_names)


def apply_tweaks(output_dir: Path, cfg: dict, stitched, node_names, skeleton,
                 track_names) -> Tuple[bool, List[Path]]:
    """Write correction/ edits over the stitched tracks, if they change them."""
    from sleap_pipeline import correction as corr
    from sleap_pipeline.steps.step05_stitch_merge import _find_video

    found = corr.read_corrections(output_dir, node_names)
    if found is None or not found["edited"]:
        logging.info("No edits in correction/.")
        return False, []
    corrected = found["tracks"]
    if corr.same_tracks(corrected, stitched).all():
        logging.info("Edits already applied.")
        return False, []

    slp_path = output_dir / "data" / "stitched_shortened_tracks.slp"
    backup = slp_path.with_name("stitched_shortened_tracks.uncorrected.slp")
    if slp_path.exists() and not backup.exists():
        shutil.copy2(slp_path, backup)
        logging.info(f"  kept {backup.name}")
    labels = numpy_to_labels(
        corrected.astype(stitched.dtype), node_names,
        video_path=_find_video(output_dir), track_names=track_names,
        skeleton=skeleton,
        provenance={"pipeline_step": "step06_correction", "corrected": True})
    save_slp(labels, slp_path)

    table = corr.edits_table(found["baseline"], corrected, node_names, track_names)
    table.to_csv(corr.correction_dir(output_dir) / "applied.csv", index=False)
    changed = table[table["frames_changed"] > 0]
    for row in changed.itertuples():
        logging.info(f"  {row.animal}/{row.part}: {row.frames_changed} frame(s) "
                     f"(moved {row.moved}, added {row.added}, removed {row.removed})")
    logging.info("Corrections applied to the linked tracks. Run Step 7 to expand "
                 "them and recompute metrics (Step 5 must not re-link them).")
    return True, [slp_path]


def _run_interact(output_dir: Path, cfg: dict) -> Tuple[bool, List[Path]]:
    """Open DIPLOMAT's full correction editor on the raw tracking state.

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
    align = bool((cfg.get("diplomat", {}) or {}).get(
        "apply_stitch_identities", False))
    for i, state in enumerate(states):
        csv_path = _csv_for_state(state)
        _localise_state(
            state,
            videos[i] if i < len(videos) else None,
            csv_path,
        )
        if align:
            try:
                _align_state_to_stitched_identities(state, csv_path, cfg)
            except Exception as exc:
                # Better to correct raw identities than not to open at all.
                logging.warning(
                    f"  {state.name}: could not align identities ({exc}); "
                    f"opening with raw per-chunk tracks")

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
