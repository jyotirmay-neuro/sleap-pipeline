"""DIPLOMAT tracking backend for Step 4.

An alternative to SLEAP inference. DIPLOMAT does pose estimation *and* identity
tracking in one pass, using a Viterbi forward/backward algorithm over the whole
video rather than frame-to-frame linking, which is why it holds identities
better through occlusions.

This module produces exactly what the SLEAP backend produces —
``sleap_predictions/chunk_NNN.predictions.slp`` — so Steps 5-7 are unchanged.
DIPLOMAT's own CSV and its ``.dipui`` UI state are kept alongside in
``diplomat/``, the latter being what ``diplomat interact`` reloads for manual
correction.

Select it with ``tracking_backend: diplomat`` in the pipeline config.

The tracker itself is vendored at ``src/diplomat`` — see
``src/diplomat/VENDORED.md`` for why and what was changed.
"""

# ── Import-order guard ────────────────────────────────────────────────────────
# Importing tensorflow before torchvision segfaults the interpreter (exit 139).
# DIPLOMAT loads every installed frontend at import time and the order varies
# between runs, so a TF-backed frontend can win the race and take the process
# down. Importing torchvision first makes the safe order unconditional. It is a
# hard dependency of the sleap frontend, so this costs nothing.
try:
    import torchvision  # noqa: F401
except ImportError:  # pragma: no cover - surfaced properly in _require_diplomat
    pass

import logging
import shutil
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import cv2

from sleap_pipeline.io_utils import load_diplomat_csv, numpy_to_labels, save_slp

DEFAULT_PREDICTOR = "SegmentedFramePassEngine"


# ── Helpers ───────────────────────────────────────────────────────────────────

def _require_diplomat():
    """Import DIPLOMAT, turning an import failure into an actionable message."""
    try:
        import diplomat
        return diplomat
    except ImportError as exc:
        raise RuntimeError(
            "DIPLOMAT is not importable. It ships with this package "
            "(src/diplomat); reinstall with:\n"
            "    pip install -e \".[sleap]\"\n"
            f"Original error: {exc}") from exc


def _resolve_models(cfg: dict) -> List[str]:
    """Model directories for DIPLOMAT, in the order it expects.

    Reuses ``sleap_inference.models`` so a project does not have to state its
    model paths twice; ``diplomat.models`` overrides when the two backends need
    different models. A top-down setup is [centroid, centered_instance].
    """
    dc = cfg.get("diplomat", {}) or {}
    models = dc.get("models") or cfg.get("sleap_inference", {}).get("models") or []
    models = [str(m) for m in models]

    if not models:
        raise RuntimeError(
            "No models configured. Set sleap_inference.models (shared with the "
            "SLEAP backend) or diplomat.models to your trained SLEAP-NN model "
            "directories, e.g. [<centroid_dir>, <centered_instance_dir>].")

    missing = [m for m in models if not Path(m).is_dir()]
    if missing:
        raise RuntimeError(f"Model directories do not exist: {missing}")

    # DIPLOMAT loads checkpoints natively, so each directory needs the sleap-nn
    # training artefacts rather than an exported model.
    incomplete = [
        m for m in models
        if not (Path(m) / "training_config.yaml").is_file()
        or not (Path(m) / "best.ckpt").is_file()
    ]
    if incomplete:
        raise RuntimeError(
            "These model directories are missing training_config.yaml or "
            f"best.ckpt, which DIPLOMAT needs: {incomplete}")

    return models


def _device_kwargs(cfg: dict) -> dict:
    """Translate the pipeline's device string into DIPLOMAT's arguments.

    Accepts the same spellings as the SLEAP backend: "auto", "cpu", "0",
    "cuda:0".
    """
    dc = cfg.get("diplomat", {}) or {}
    device = dc.get("device")
    if device in (None, "", "auto"):
        device = cfg.get("sleap_inference", {}).get("device", "auto")
    device = str(device).strip().lower()

    if device in ("", "auto"):
        return {}            # let DIPLOMAT pick
    if device == "cpu":
        return {"use_cpu": True}
    if device.startswith("cuda:"):
        device = device.split(":", 1)[1]
    try:
        return {"gpu_index": int(device)}
    except ValueError:
        logging.warning(f"Unrecognised device {device!r}; letting DIPLOMAT choose.")
        return {}


def _video_fps(video: Path, fallback: float) -> float:
    try:
        cap = cv2.VideoCapture(str(video))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        cap.release()
        if 1.0 < fps < 1000.0:
            return fps
    except Exception:
        pass
    return fallback


def _collect_outputs(chunk: Path, csv_dest: Path) -> Optional[Path]:
    """Move DIPLOMAT's CSV (and .dipui, if any) out of the video directory.

    DIPLOMAT names its output ``<video>.diplomat_<Predictor><suffix>.csv`` and
    writes it beside the video, resolving symlinks first — so look next to both
    the given path and its real location.
    """
    csv_dest.parent.mkdir(parents=True, exist_ok=True)

    search_dirs = [chunk.parent]
    real_parent = chunk.resolve().parent
    if real_parent != chunk.parent:
        search_dirs.append(real_parent)

    produced = []
    for d in search_dirs:
        produced += list(d.glob(f"{chunk.name}.diplomat_*.csv"))
        produced += list(d.glob(f"{chunk.resolve().name}.diplomat_*.csv"))
    produced = sorted({p.resolve(): p for p in produced}.values(),
                      key=lambda p: p.stat().st_mtime)
    if not produced:
        return None

    shutil.move(str(produced[-1]), str(csv_dest))

    # The .dipui only exists when storage_mode is disk-backed; it is what
    # `diplomat interact` reloads, so keep it next to the CSV.
    for d in search_dirs:
        found = sorted(d.glob(f"{chunk.stem}*.dipui"))
        if found:
            try:
                shutil.move(str(found[0]), str(csv_dest.with_suffix(".dipui")))
            except OSError as exc:
                logging.warning(f"  could not keep .dipui: {exc}")
            break

    return csv_dest


# ── Entry point ───────────────────────────────────────────────────────────────

def run(chunk_videos: List[Path], output_dir: Path, cfg: dict,
        progress_callback: Optional[Callable[[str], None]] = None,
        ) -> List[Path]:
    """Track each chunk with DIPLOMAT, writing SLEAP-compatible ``.slp``.

    Parameters
    ----------
    chunk_videos : list of Path
        Motion-shortened video chunks from Step 3.
    output_dir : Path
        Session output directory.
    cfg : dict
        Pipeline config; uses the ``diplomat`` section, and falls back to
        ``sleap_inference`` for models and device.
    progress_callback : callable, optional
        Called with progress lines for external display.

    Returns
    -------
    list of Path
        Paths to the produced ``.predictions.slp`` files.
    """
    diplomat = _require_diplomat()

    dc = cfg.get("diplomat", {}) or {}
    tc = cfg.get("tracking", {}) or {}

    models = _resolve_models(cfg)
    num_outputs = int(dc.get("num_outputs") or tc.get("max_real_animals") or 1)
    batch_size = int(dc.get("batch_size")
                     or cfg.get("sleap_inference", {}).get("batch_size", 4))
    predictor = dc.get("predictor") or DEFAULT_PREDICTOR
    predictor_settings = dict(dc.get("predictor_settings") or {})
    fps_fallback = float(tc.get("fps_fallback", 30.0))

    extra = _device_kwargs(cfg)
    for key in ("peak_threshold", "peak_slack", "refinement_kernel_size"):
        if dc.get(key) is not None:
            extra[key] = dc[key]

    pred_dir = output_dir / "sleap_predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    dip_dir = output_dir / "diplomat"
    dip_dir.mkdir(parents=True, exist_ok=True)

    if str(predictor_settings.get("storage_mode", "hybrid")).lower() == "memory":
        logging.warning(
            "  diplomat.predictor_settings.storage_mode is 'memory': no .dipui "
            "will be written, so these runs cannot be reopened with "
            "`diplomat interact`. Use 'hybrid' or 'disk' to allow correction.")

    logging.info(f"Step 4 (DIPLOMAT): {len(chunk_videos)} chunk(s), "
                 f"num_outputs={num_outputs}, predictor={predictor}")

    slp_outputs: List[Path] = []
    done, skipped, errors = 0, 0, 0

    for i, vid in enumerate(chunk_videos):
        stem = f"chunk_{i:03d}"
        output_slp = pred_dir / f"{stem}.predictions.slp"
        csv_dest = dip_dir / f"{stem}.csv"

        if output_slp.exists() and output_slp.stat().st_size > 0:
            logging.info(f"  [{i+1}/{len(chunk_videos)}] {stem}: exists — skipping")
            slp_outputs.append(output_slp)
            skipped += 1
            continue

        msg = f"  [{i+1}/{len(chunk_videos)}] {stem}: DIPLOMAT tracking"
        logging.info(msg)
        if progress_callback:
            progress_callback(msg)

        # Pin the .dipui next to the video so it can be found deterministically;
        # left unset, the predictor appends a timestamp to the stem.
        settings = dict(predictor_settings)
        settings["dipui_file"] = str(vid.with_suffix(".dipui"))

        try:
            diplomat.track_with(
                config=models,
                videos=[str(vid)],
                num_outputs=num_outputs,
                batch_size=batch_size,
                predictor=predictor,
                predictor_settings=settings,
                **extra,
            )
        except SystemExit as exc:
            # DIPLOMAT exits rather than raising when no frontend matches.
            logging.error(f"  {stem}: DIPLOMAT exited (code {exc.code})")
            errors += 1
            continue
        except Exception as exc:
            logging.error(f"  {stem}: DIPLOMAT failed — {type(exc).__name__}: {exc}")
            errors += 1
            continue

        csv_path = _collect_outputs(vid, csv_dest)
        if csv_path is None:
            logging.error(f"  {stem}: DIPLOMAT produced no CSV")
            errors += 1
            continue

        try:
            tracks, node_names, track_names = load_diplomat_csv(csv_path)
            labels = numpy_to_labels(
                tracks,
                node_names,
                video_path=vid,
                track_names=track_names,
                fps=_video_fps(vid, fps_fallback),
                provenance={
                    "backend": "diplomat",
                    "predictor": predictor,
                    "models": models,
                    "num_outputs": num_outputs,
                    "source_csv": str(csv_path),
                },
            )
            save_slp(labels, output_slp)
        except Exception as exc:
            logging.error(f"  {stem}: could not convert CSV to .slp — {exc}")
            errors += 1
            continue

        slp_outputs.append(output_slp)
        done += 1
        logging.info(f"  {stem}: done -> {output_slp.name}")

    logging.info(
        f"Step 4 complete (DIPLOMAT): done={done}, skipped={skipped}, "
        f"errors={errors}")

    if not slp_outputs:
        raise RuntimeError("DIPLOMAT tracking produced no output files.")

    return slp_outputs
