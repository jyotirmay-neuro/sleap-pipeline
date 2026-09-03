# Workflow Scripts — DIPLOMAT Pipeline

Multi-animal tracking with DIPLOMAT on SLEAP-NN models.

DIPLOMAT loads SLEAP-NN (PyTorch) checkpoints natively through its `sleap`
frontend, so there is no model-conversion step — the trained model directories
are passed straight through.

## Pipeline

| Step | Script | Purpose |
|------|--------|---------|
| 1 | `01_prep_data.py` | Merge → mark regions → crop → OCR → motion-shorten |
| 2 | `02_diplomat_track.py` | DIPLOMAT tracking over the motion-shortened video |
| 3 | `03_post_processing.py` | Link fragments → expand to full length → metrics → labelled video |

Step 1 merges the raw recordings into one video, optionally crops to the arena,
optionally reads the burnt-in timestamp, then motion-shortens — dropping frames
where nothing moves, which is where the compute saving comes from. By default
the result is a **single** `motion_shortened_000.avi`: DIPLOMAT does its own
internal segmentation and needs the whole video in one run. Step 3 maps the
shortened timeline back to full video length using `frame_remap_000.csv`.

```bash
python 01_prep_data.py /path/to/raw_videos            # writes <name>_analysed/
python 02_diplomat_track.py /path/to/session_dir
python 03_post_processing.py /path/to/session_dir
jupyter notebook analysis_notebook.ipynb
```

Each script also takes `--config /path/to/workflow_config.yaml`.

## Configuration

`workflow_config.yaml` is the single source of truth for every parameter in
steps 1–3. Command-line flags exist for one-off overrides and always win, but
nothing needs them. The notebook is the exception — it reads results, not
parameters.

Every DIPLOMAT tracking setting is written out explicitly, including all four
frame passes, rather than being left to DIPLOMAT's defaults. That means a future
DIPLOMAT release cannot silently change how this pipeline behaves, and every
knob is in one place to retune. The values match DIPLOMAT 0.4.x defaults with
one deliberate, measured exception (`include_skeleton: false` — the reason is
documented inline). The step scripts pass the block through verbatim.

After editing, check it before committing to a long run:

```bash
python diagnostics/validate_config.py workflow_config.yaml
```

That resolves every value through DIPLOMAT's own type and range casters and
flags unknown or mistyped keys, including inside each frame pass. To see the
authoritative option list:

```bash
diplomat predictors list_settings SegmentedFramePassEngine
```

Two diagnostics help when retuning: `diagnostics/cmp_bodies.py` reports
bodies-per-frame and slot coverage for one or more output CSVs, and
`diagnostics/audit_csv.py` reports tracking pathologies (node collapse,
duplicate tracks, step sizes).

Three switches in step 1 are independent of one another:

| Setting | Effect |
|---------|--------|
| `skip_gui` | Never open napari; take every region from the config. Use for headless/SSH runs. |
| `skip_crop` | Do not crop. The GUI still opens for zones, objects and the OCR region. |
| `skip_ocr` | No timestamp extraction, and no OCR region is asked for. |

Any number of zones and objects is supported: draw several shapes in one napari
layer (they become `name`, `name_2`, …), or add a `zone_X` / `object_X` layer.
With `skip_gui: true` each entry needs its own `points` list in the config;
a region named but never drawn is reported as a warning.

## Setup

DIPLOMAT is **vendored into this repository** at `src/diplomat`, so installing
the pipeline installs the tracker too — no separate clone, and no dependence on
a fork's branch state. See `src/diplomat/VENDORED.md` for what was changed and
why.

```bash
conda create -n diplomat-pipeline python=3.11
conda activate diplomat-pipeline

cd <repo root>
pip install -e ".[sleap]"          # pipeline + vendored DIPLOMAT + sleap-nn

# Only if you want the correction UI (needs a display):
conda install -c conda-forge wxpython
```

That provides both the `sleap-pipeline` and `diplomat` commands.

> If you previously installed DIPLOMAT from PyPI or a clone, remove it —
> `pip uninstall diplomat-track` — otherwise two copies of the `diplomat`
> package compete on `sys.path`.

> Do **not** install TensorFlow into this environment. Importing it before
> torchvision segfaults the interpreter, and DIPLOMAT loads all installed
> frontends at startup in a non-deterministic order, so the crash is
> intermittent. `02_diplomat_track.py` imports torchvision first to guard
> against it, but not installing TensorFlow is the reliable fix. With TF absent
> you will see harmless `ImportWarning: Can't load frontend …` messages for the
> deeplabcut and sleap_legacy frontends at startup — that is expected.

## Manual correction

Step 2 writes `diplomat_predictions/motion_shortened_000.dipui` alongside the
CSV (this needs a disk-backed `storage_mode`, which the config sets). Open it in
DIPLOMAT's correction UI, which supports re-running tracking on a fragment:

```bash
conda install -n diplomat-pipeline -c conda-forge wxpython
diplomat interact -s <session>/diplomat_predictions/motion_shortened_000.dipui
```

wxPython is a desktop GUI: run this at the machine, not over a plain SSH
session. `interact` saves the corrected CSV back to the original output path, so
re-run step 3 afterwards to regenerate the h5, metrics and labelled video.

## Notes

- Tracking output is `diplomat_predictions/motion_shortened_000.csv`. DIPLOMAT
  names its tracks `Body1..BodyN` and writes no frame-index column; step 3
  handles that and the older indexed format.
- `full_length_tracks.h5` reports a *higher* non-NaN fraction than its input,
  because expansion holds values across removed frames. Judge tracking quality
  on `stitched_shortened_tracks.h5`.
- If you drive the `diplomat track` CLI by hand, two model directories need
  literal-list syntax: `-c "[/path/centroid, /path/instance]"`. Space-separated
  paths get joined into one path and frontend verification then fails.

See `DIPLOMAT_STEP2_ACTIONS.md` for the working log, including the upstream
frontend fixes this pipeline depends on.
