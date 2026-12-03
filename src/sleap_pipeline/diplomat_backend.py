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
import time
from pathlib import Path
from typing import Callable, List, Optional, Tuple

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
    from sleap_pipeline.utils import probe_fps
    return probe_fps(video, fallback)


def raw_csv_path(csv_path: Path) -> Path:
    """The tracker's own CSV, kept because ``diplomat interact`` saves over the original."""
    return csv_path.with_name(csv_path.stem + ".raw.csv")


def _collect_outputs(chunk: Path, csv_dest: Path,
                     dipui_path: Optional[Path] = None,
                     started_at: Optional[float] = None,
                     ) -> Tuple[Optional[Path], bool]:
    """Move DIPLOMAT's CSV and ``.dipui`` out of the video directory.

    DIPLOMAT names its output ``<video>.diplomat_<Predictor><suffix>.csv`` and
    writes it beside the video, resolving symlinks first, so both the given path
    and its real location are searched. A copy of the CSV is kept as
    ``chunk_NNN.raw.csv``: ``diplomat interact`` saves its corrections over the
    original and keeps no copy. Returns the CSV (None if there was none) and
    whether the state file is now beside it.
    """
    from sleap_pipeline.dipui_store import collect_state_file, video_dirs

    csv_dest.parent.mkdir(parents=True, exist_ok=True)
    search_dirs = video_dirs(chunk)
    produced = []
    for d in search_dirs:
        produced += list(d.glob(f"{chunk.name}.diplomat_*.csv"))
        produced += list(d.glob(f"{chunk.resolve().name}.diplomat_*.csv"))
    produced = sorted({p.resolve(): p for p in produced}.values(),
                      key=lambda p: p.stat().st_mtime)
    if not produced:
        return None, False
    if len(produced) > 1:
        logging.warning(f"  several CSVs for {chunk.name}, taking the newest: "
                        f"{[p.name for p in produced]}")

    shutil.move(str(produced[-1]), str(csv_dest))
    shutil.copy2(csv_dest, raw_csv_path(csv_dest))
    kept = collect_state_file(chunk, csv_dest.with_suffix(".dipui"), dipui_path, started_at)
    return csv_dest, kept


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

    from sleap_pipeline import dipui_store
    fast_dir = dipui_store.prepare_dir(dc.get("dipui_dir"), output_dir)
    if predictor_settings.pop("dipui_file", None):
        logging.warning("  ignoring diplomat.predictor_settings.dipui_file: "
                        "the pipeline sets it per chunk (see diplomat.dipui_dir)")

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

        dipui_path = dipui_store.state_file_path(vid, output_dir.name, fast_dir)
        if output_slp.exists() and output_slp.stat().st_size > 0:
            logging.info(f"  [{i+1}/{len(chunk_videos)}] {stem}: exists — skipping")
            dipui_store.retry_collection(vid, csv_dest.with_suffix(".dipui"), dipui_path)
            slp_outputs.append(output_slp)
            skipped += 1
            continue

        # Hybrid storage writes the state file only once every frame is
        # tracked, so running out of room there throws away the whole chunk
        # after all of its GPU time.
        needed = dipui_store.state_file_bytes(vid)
        short = dipui_store.space_shortfalls(
            needed, {"state file": fast_dir or vid.parent, "predictions": dip_dir})
        if short:
            for why in short:
                logging.error(f"  {stem}: skipped — {why}")
            errors += 1
            continue
        lock = dipui_store.claim_state_file(dipui_path, needed)
        if lock is None:
            held = dipui_store.read_claim(dipui_store.lock_path(dipui_path))
            why = ("its state from an earlier run still awaits its move"
                   if held.get("state") == dipui_store.AWAITING
                   else "another run is writing it")
            logging.error(f"  {stem}: skipped — {dipui_path.name} is held ({why})")
            errors += 1
            continue
        if dipui_path.exists():
            logging.info(f"  removing the state file of an earlier run: {dipui_path}")
            dipui_path.unlink()

        msg = f"  [{i+1}/{len(chunk_videos)}] {stem}: DIPLOMAT tracking"
        logging.info(msg)
        if progress_callback:
            progress_callback(msg)

        # Pin the .dipui so it can be found deterministically; left unset, the
        # predictor appends a timestamp to the stem.
        settings = dict(predictor_settings)
        settings["dipui_file"] = str(dipui_path)

        started_at = time.time()
        kept = False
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
            csv_path, kept = _collect_outputs(vid, csv_dest, dipui_path, started_at)
        except SystemExit as exc:
            # DIPLOMAT exits rather than raising when no frontend matches.
            logging.error(f"  {stem}: DIPLOMAT exited (code {exc.code})")
            errors += 1
            continue
        except Exception as exc:
            logging.error(f"  {stem}: DIPLOMAT failed — {type(exc).__name__}: {exc}")
            errors += 1
            continue
        finally:
            # Held until the state file is collected, so nothing removes it in
            # between; a failed move leaves it marked for the next run.
            dipui_store.release(lock, dipui_path, kept,
                                csv_dest.with_suffix(".dipui"))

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
