"""Step 4: pose estimation and tracking on motion-shortened video chunks.

Two backends, selected by ``tracking_backend`` in the config:

``sleap`` (default)
    Runs ``sleap-track`` on each chunk sequentially. Pose estimation, then
    frame-to-frame identity linking by the chosen SLEAP tracker.

``diplomat``
    Delegates to :mod:`sleap_pipeline.diplomat_backend`. DIPLOMAT does pose
    estimation and identity assignment together, running Viterbi over the whole
    video rather than linking frame to frame, which holds identities better
    through occlusions. It also produces a ``.dipui`` state file that
    ``diplomat interact`` reloads for manual correction.

Both write ``sleap_predictions/chunk_NNN.predictions.slp``, so Steps 5-7 do not
care which was used. Both skip chunks that already have non-empty output.

Supported model architectures
------------------------------
``top_down``
    Two models: centroid model + centered-instance model.
    Full tracking and ``max_instances`` supported.

``multi_class_topdown``
    One or two models: multi-class topdown model (required) + optional
    centroid model.  Adds animal identity classification on top of top-down
    pose.  ``max_instances`` is ignored (not supported by SLEAP for this
    type).

``bottom_up``
    One model: PAF/multi-instance model.
    Full tracking and ``max_instances`` supported.
    PAF scoring params (``max_edge_length_ratio``, ``dist_penalty_weight``)
    only apply here.

``multi_class_bottomup``
    One model: multi-class bottom-up model.  Adds animal identity
    classification to bottom-up pose.  ``max_instances`` and PAF scoring
    params are ignored.

``single_instance``
    One model: single-animal model.
    Tracking and ``max_instances`` are ignored.

``movenet``
    One string identifier: ``"movenet-thunder"`` or ``"movenet-lightning"``.
    Downloads Google MoveNet from TF Hub — no disk path needed.
    Tracking and ``max_instances`` are not supported.

Parameter applicability matrix
--------------------------------
.. code-block:: text

    Parameter               top_down  mc_td  bottom_up  mc_bu  single  movenet
    ─────────────────────── ──────────────────────────────────────────────────
    batch_size                  ✓       ✓        ✓        ✓       ✓       ✓
    peak_threshold              ✓       ✓        ✓        ✓       ✓       ✓
    ensure_grayscale            ✓       ✓        ✓        ✓       ✓       ✓
    device                      ✓       ✓        ✓        ✓       ✓       ✓
    max_instances               ✓       ✗        ✓        ✗       ✗       ✗
    tracker / tracking_*        ✓       ✓        ✓        ✓       (opt)   ✗
    max_edge_length_ratio       ✗       ✗        ✓        ✗       ✗       ✗
    dist_penalty_weight         ✗       ✗        ✓        ✗       ✗       ✗

(mc_td = multi_class_topdown, mc_bu = multi_class_bottomup)
"""

import logging
import os
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Callable, List, Optional, Tuple, Union

# ── Model type constants ──────────────────────────────────────────────────────

_MODEL_TYPES = {
    "top_down",
    "multi_class_topdown",
    "bottom_up",
    "multi_class_bottomup",
    "single_instance",
    "movenet",
}

_MOVENET_IDS = {"movenet-thunder", "movenet-lightning"}

# max_instances flag is silently ignored / unsupported by SLEAP for these types
_NO_MAX_INSTANCES = {
    "single_instance",
    "multi_class_topdown",
    "multi_class_bottomup",
    "movenet",
}

# Tracking is unsupported for these types (MoveNetPredictor has no tracker attr)
_NO_TRACKING = {"movenet"}

# PAF scoring params only apply to standard bottom-up (not multi-class variant)
_PAF_TYPES = {"bottom_up"}

_TRACKERS = {"simple", "flow", "simplemaxtracks", "flowmaxtracks"}


# ── Public entry point ────────────────────────────────────────────────────────

def run(chunk_videos: List[Path], output_dir: Path, cfg: dict,
        progress_callback: Optional[Callable[[str], None]] = None,
        ) -> List[Path]:
    """Run SLEAP inference on each video chunk.

    Parameters
    ----------
    chunk_videos : list of Path
        Motion-shortened video chunks from Step 3.
    output_dir : Path
        Session output directory.
    cfg : dict
        Pipeline config (uses ``sleap_inference`` section).
    progress_callback : callable, optional
        Called with each line of SLEAP output for external progress
        tracking (e.g. TUI widget).  When *None*, a
        :class:`SleapProgressTracker` is used for console display.

    Returns
    -------
    list of Path
        Paths to the produced ``.predictions.slp`` files.
    """
    backend = str(cfg.get("tracking_backend", "sleap")).strip().lower()
    if backend == "diplomat":
        # DIPLOMAT does pose estimation and identity tracking in one pass and
        # writes the same .predictions.slp files, so Steps 5-7 are unaffected.
        from sleap_pipeline import diplomat_backend
        return diplomat_backend.run(
            chunk_videos, output_dir, cfg, progress_callback)
    if backend != "sleap":
        raise ValueError(
            f"Unknown tracking_backend {backend!r}. Use 'sleap' or 'diplomat'.")

    sc = cfg.get("sleap_inference", {})
    pred_dir = output_dir / "sleap_predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    log_dir = output_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    model_type, models = _resolve_models(sc)

    slp_outputs: List[Path] = []
    done, skipped, errors = 0, 0, 0

    for i, vid in enumerate(chunk_videos):
        stem = f"chunk_{i:03d}"
        output_slp = pred_dir / f"{stem}.predictions.slp"
        vid_log = log_dir / f"{stem}_sleap.log"

        if output_slp.exists() and output_slp.stat().st_size > 0:
            logging.info(f"  [{i+1}/{len(chunk_videos)}] {stem}: exists — skipping")
            slp_outputs.append(output_slp)
            skipped += 1
            continue

        cmd = _build_command(vid, output_slp, model_type, models, sc)

        logging.info(
            f"  [{i+1}/{len(chunk_videos)}] {stem}: running SLEAP inference "
            f"({model_type})")
        logging.debug(f"  CMD: {' '.join(cmd)}")

        try:
            ok = _run_sleap_with_progress(
                cmd, vid_log, stem, i, len(chunk_videos),
                progress_callback)

            if not ok:
                errors += 1
                continue

            if output_slp.exists() and output_slp.stat().st_size > 0:
                slp_outputs.append(output_slp)
                done += 1
                logging.info(f"  {stem}: done")
            else:
                logging.error(f"  {stem}: output missing or empty after SLEAP")
                errors += 1

        except Exception as exc:
            logging.error(f"  {stem}: exception — {exc}")
            errors += 1

    logging.info(
        f"Step 4 complete: done={done}, skipped={skipped}, errors={errors}")

    if not slp_outputs:
        raise RuntimeError("SLEAP inference produced no output files.")

    return slp_outputs


# ── Model resolution ──────────────────────────────────────────────────────────

def _resolve_models(sc: dict) -> Tuple[str, List[str]]:
    """Return ``(model_type, [model_strings])`` from config.

    Model strings are disk paths for all types except ``movenet``, where
    they are string identifiers (``"movenet-thunder"`` / ``"movenet-lightning"``).

    Accepts both the new ``models`` list and the legacy
    ``centroid_model`` / ``instance_model`` keys.
    """
    models_cfg: List[str] = [str(m) for m in (sc.get("models") or [])]

    # Legacy backward compat: centroid_model + instance_model → top_down
    if not models_cfg:
        centroid = sc.get("centroid_model")
        instance = sc.get("instance_model")
        if centroid and instance:
            models_cfg = [str(centroid), str(instance)]
            logging.warning(
                "sleap_inference.centroid_model / instance_model are deprecated. "
                "Use sleap_inference.models: [centroid_path, instance_path] instead.")
        elif centroid or instance:
            models_cfg = [str(m) for m in [centroid, instance] if m]

    if not models_cfg:
        raise ValueError(
            "sleap_inference.models is not set. Provide model directory paths:\n"
            "  top_down:           models: [centroid_model, centered_instance_model]\n"
            "  multi_class_topdown:models: [multi_class_topdown_model]  # or [centroid, mc_td]\n"
            "  bottom_up:          models: [bottomup_model]\n"
            "  multi_class_bottomup:models: [multi_class_bottomup_model]\n"
            "  single_instance:    models: [single_instance_model]\n"
            "  movenet:            models: [movenet-thunder]  # or movenet-lightning")

    # Determine model type
    explicit_type = sc.get("model_type")
    if explicit_type:
        if explicit_type not in _MODEL_TYPES:
            raise ValueError(
                f"sleap_inference.model_type must be one of "
                f"{sorted(_MODEL_TYPES)}, got {explicit_type!r}")
        model_type = explicit_type
    else:
        # Auto-infer from content / count
        if any(m.lower().startswith("movenet") for m in models_cfg):
            model_type = "movenet"
        elif len(models_cfg) == 2:
            model_type = "top_down"
        elif len(models_cfg) == 1:
            model_type = "bottom_up"
            logging.warning(
                "sleap_inference.model_type not set; inferred 'bottom_up' from "
                "single model path. Set model_type explicitly to suppress this "
                "warning (e.g. 'single_instance' for single-animal recordings).")
        else:
            raise ValueError(
                f"Cannot infer model_type from {len(models_cfg)} model paths. "
                "Set sleap_inference.model_type explicitly.")

    # Validate model count per type
    _validate_model_count(model_type, models_cfg)

    # Validate MoveNet identifiers
    if model_type == "movenet":
        for m in models_cfg:
            if m.lower() not in _MOVENET_IDS:
                raise ValueError(
                    f"movenet model must be 'movenet-thunder' or "
                    f"'movenet-lightning', got {m!r}")
        return model_type, models_cfg   # no disk path check for movenet

    # Check disk paths exist for all other types
    for m in models_cfg:
        if not Path(m).exists():
            raise FileNotFoundError(f"SLEAP model not found: {m}")

    return model_type, models_cfg


def _validate_model_count(model_type: str, models: List[str]) -> None:
    n = len(models)
    if model_type == "top_down" and n != 2:
        raise ValueError(
            "top_down requires exactly 2 model paths: "
            "[centroid_model, centered_instance_model]")
    if model_type == "multi_class_topdown" and n not in (1, 2):
        raise ValueError(
            "multi_class_topdown requires 1 or 2 model paths: "
            "[multi_class_topdown_model] or [centroid_model, multi_class_topdown_model]")
    if model_type in ("bottom_up", "multi_class_bottomup", "single_instance") and n != 1:
        raise ValueError(f"{model_type} requires exactly 1 model path, got {n}")
    if model_type == "movenet" and n != 1:
        raise ValueError("movenet requires exactly 1 identifier, got {n}")


# ── Command building ──────────────────────────────────────────────────────────

def _parse_device_flags(device) -> List[str]:
    """Convert ``sleap_inference.device`` to ``sleap-track`` GPU/CPU flags.

    Accepted values
    ---------------
    ``"auto"`` or ``None``
        ``--gpu auto`` — SLEAP picks the GPU with most free VRAM.
    ``"cpu"``
        ``--cpu``
    ``"0"``, ``"1"``, … or integer
        ``--gpu 0``, ``--gpu 1``, …
    ``"cuda:0"``, ``"cuda:1"``, … (legacy format)
        ``--gpu 0``, ``--gpu 1``, …
    """
    if not device or str(device).lower() == "auto":
        return ["--gpu", "auto"]
    d = str(device).lower().strip()
    if d == "cpu":
        return ["--cpu"]
    if d.startswith("cuda:"):
        return ["--gpu", d.split(":", 1)[1]]
    try:
        int(d)
        return ["--gpu", d]
    except ValueError:
        logging.warning(f"Unrecognised device value {device!r}; using --gpu auto")
        return ["--gpu", "auto"]


def _build_command(vid_path: Path, output_slp: Path,
                   model_type: str, models: List[str],
                   sc: dict) -> list:
    """Build the ``sleap-track`` CLI command.

    Which flags are emitted depends on ``model_type`` — see module docstring
    for the full applicability matrix.
    """
    cmd = ["sleap-track", str(vid_path)]

    for m in models:
        cmd += ["-m", m]

    if sc.get("ensure_grayscale", True):
        cmd.append("--ensure_grayscale")

    # ── Common inference params ───────────────────────────────────────────
    cmd += ["--batch_size", str(sc.get("batch_size", 4))]
    cmd += ["--peak_threshold", str(sc.get("peak_threshold", 0.2))]

    # max_instances: silently unsupported by SLEAP for multi-class and movenet
    if model_type not in _NO_MAX_INSTANCES:
        cmd += ["-n", str(sc.get("max_instances", 8))]

    cmd += _parse_device_flags(sc.get("device", "auto"))

    # ── Bottom-up PAF scoring (bottom_up only) ────────────────────────────
    if model_type in _PAF_TYPES:
        cmd += ["--max_edge_length_ratio",
                str(sc.get("max_edge_length_ratio", 0.25))]
        cmd += ["--dist_penalty_weight",
                str(sc.get("dist_penalty_weight", 1.0))]

    # ── Tracking (not supported by MoveNet) ───────────────────────────────
    tracker = sc.get("tracker")
    if model_type not in _NO_TRACKING and tracker:
        if tracker not in _TRACKERS:
            raise ValueError(
                f"sleap_inference.tracker must be one of "
                f"{sorted(_TRACKERS)} or null, got {tracker!r}")

        cmd += ["--tracking.tracker", tracker]
        cmd += ["--tracking.similarity",
                sc.get("tracking_similarity", "instance")]
        cmd += ["--tracking.match",
                sc.get("tracking_match", "greedy")]
        cmd += ["--tracking.track_window",
                str(sc.get("tracking_window", 5))]
        cmd += ["--tracking.robust",
                str(sc.get("tracking_robust", 1.0))]
        cmd += ["--tracking.min_new_track_points",
                str(sc.get("min_new_track_points", 0))]
        cmd += ["--tracking.min_match_points",
                str(sc.get("min_match_points", 0))]

        if sc.get("target_instance_count", 0):
            cmd += ["--tracking.target_instance_count",
                    str(sc["target_instance_count"])]
        if sc.get("pre_cull_to_target", 0):
            cmd += ["--tracking.pre_cull_to_target",
                    str(sc["pre_cull_to_target"])]
            cmd += ["--tracking.pre_cull_iou_threshold",
                    str(sc.get("pre_cull_iou_threshold", 0.0))]
        if sc.get("post_connect_single_breaks", 0):
            cmd += ["--tracking.post_connect_single_breaks",
                    str(sc["post_connect_single_breaks"])]
        if sc.get("clean_instance_count", 0):
            cmd += ["--tracking.clean_instance_count",
                    str(sc["clean_instance_count"])]
            cmd += ["--tracking.clean_iou_threshold",
                    str(sc.get("clean_iou_threshold", 0.0))]

        # Optical flow params (only for flow / flowmaxtracks tracker)
        if "flow" in tracker:
            cmd += ["--tracking.img_scale",
                    str(sc.get("of_img_scale", 1.0))]
            cmd += ["--tracking.of_window_size",
                    str(sc.get("of_window_size", 21))]
            cmd += ["--tracking.of_max_levels",
                    str(sc.get("of_max_levels", 3))]

    cmd += ["-o", str(output_slp)]
    return cmd


# ── Subprocess helpers ────────────────────────────────────────────────────────

def _run_sleap_with_progress(cmd: list, vid_log: Path, stem: str,
                             chunk_idx: int, total_chunks: int,
                             progress_callback: Optional[Callable] = None,
                             ) -> bool:
    """Run a single SLEAP command with live progress streaming.

    Returns True on success, False on failure.
    """
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"

    with open(vid_log, "w", encoding="utf-8") as lf:
        lf.write(f"START : {datetime.now()}\n")
        lf.write(f"CMD   : {' '.join(cmd)}\n\n")
        lf.flush()

        proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1, env=env)

        if progress_callback is not None:
            _stream_with_callback(proc, lf, progress_callback)
        else:
            _stream_with_tracker(proc, lf, stem, chunk_idx, total_chunks)

    if proc.returncode != 0:
        logging.error(
            f"  {stem}: SLEAP failed (rc={proc.returncode}). See {vid_log}")
        return False
    return True


def _stream_with_callback(proc, lf, callback):
    while True:
        line = proc.stdout.readline()
        if not line and proc.poll() is not None:
            break
        if line:
            lf.write(line)
            lf.flush()
            callback(line.rstrip("\r\n"))
    proc.wait()


def _stream_with_tracker(proc, lf, stem, chunk_idx, total_chunks):
    from sleap_pipeline.terminal_ui import SleapProgressTracker

    label = f"[{chunk_idx + 1}/{total_chunks}] {stem}"
    tracker = SleapProgressTracker(chunk_label=label)

    with tracker:
        while True:
            line = proc.stdout.readline()
            if not line and proc.poll() is not None:
                break
            if line:
                lf.write(line)
                lf.flush()
                tracker.feed_line(line.rstrip("\r\n"))
    proc.wait()
