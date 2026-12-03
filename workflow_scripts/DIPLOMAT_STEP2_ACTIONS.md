# DIPLOMAT Step 2 — Actions Log

Working log for DIPLOMAT tracking integration. It is a dated log: sections below
the current status record what was true at the time and are kept for the
measurements, not as instructions. `README.md` describes how the scripts work
now.

---

## Current status (2026-12-03)

**Done.** All seven recording_rl sessions were tracked, post-processed and
analysed with the 5-node `sleap_invert` models and the "settings F" tracking
configuration now in `workflow_config.yaml` (full_block, the longest, finished
2026-09-21; cross-session comparison re-run with all seven on 2026-09-23).
Coverage on full_block was 0.61–0.72, with 18% of frames tracked and 49%
interpolated, and duplicate-track frames high on A3–A5 — worth raising when the
results are discussed.

Since the last entry below:

- Placement by agreeing parts, `position_source`, A1..An naming, the analysis
  notebook's heading/orientation sections, and `04_cross_session.py` landed
  (2026-09-16 to 09-23).
- The fast-disk `.dipui` handling was hardened for unattended runs.
- DIPLOMAT anchors segments on partially detected frames
  (`partial_fix_frames`), so recordings that never show every animal still
  track in parallel.
- **Hand correction is built** (2026-12-03): `03 --stage link` exports the
  linked tracks for `diplomat tweak`, `--stage expand` applies edits without
  re-linking. See README → Manual correction.
- The "Known issue" below (CSV index column) is fixed: 03 detects both layouts.
- The "PICK UP HERE" list below is superseded: the correction UI is
  integrated, and the detection-ceiling options were explored in the sweeps
  that produced settings F.

**Open, not code:**
- Proofread a few minutes per session to measure identity-swap rates.
- `peak_slack` speed A/B (script on the box, not run) and profiling the
  remaining CPU time in inference (sparsify, dense offset transfer).
- The training labels sit mostly at the arena edges, and the end parts c1/c5
  are detected least reliably; more labelled frames in the open would help
  more than further tuning.

---

## Status (2026-09-01)

**Approach changed.** ONNX is dropped. Upstream DIPLOMAT `develop` rewrote the
SLEAP frontend for native `sleap_nn` (PyTorch); we pulled it, fixed it, and
`diplomat track` now runs our top-down models end to end. `02_diplomat_track.py`
becomes a thin wrapper over that CLI.

**Done**
- DIPLOMAT frontend fixed and working — commits `ecedbb9` (correctness) and
  `cc56778` (7.9× speedup) on branch `sleap-nn-frontend-fixes`.
- `00_convert_models.py` deleted; `model_conversion` config block removed.
- `01_prep_data.py`: ONNX prerequisite dropped, chunk default 50000 → 10000.
- `02_diplomat_track.py` rewritten as a thin wrapper over `diplomat.track_with`.
- `03_post_processing.py`: CSV dialect detection fixed.
- **Full pipeline run on 11214_analysed**: step 02 tracked all 9948 frames in
  24 min (exit 0), step 03 stitched, expanded to 11508 frames, wrote
  `full_length_tracks.h5` + `metrics_perframe.csv`, rendered labelled video.

- **`global_stitch` data-loss bug found and fixed** (see below) — it was
  discarding ~95% of surviving detections.

**Next**
- Tracking *quality* on long chunks (see Results) — the structural bugs are
  fixed but confidence coverage collapses over 9948 frames.
- Centroid model under-detection (~4.9 of 6 animals/frame) is the likely root.

---

## 2026-09-02: the real blocker is a length-dependent collapse in SFPE

End-to-end is **confirmed working** (step 03 re-run: exit 0, stitched non-NaN
0.0585 as predicted, `139 fragments → 37 chains → packed into 6 tracks`).

Tracking quality then turned out to be governed by one thing, and it is not a
parameter we chose.

### Chunk length controls everything

Same video, same settings, same models — only the number of frames handed to
DIPLOMAT in one run varies:

| frames per run | bodies/frame (of 6) | slot coverage |
|----------------|---------------------|---------------|
| 300 | 5.11 | 0.69 |
| 1000 | 4.17 | 0.59 |
| 2000 | 4.12 | 0.57 |
| 4000 | **1.50** | **0.18** |
| 9948 | **0.74** | **0.079** |

### It is global, not positional

The 4000-frame clip *contains* the 2000-frame clip, so the same frames can be
compared across runs. Frames 0–500 score:

| measured inside… | bodies/frame |
|------------------|--------------|
| the 2000-frame run | 3.72 |
| the 4000-frame run | 1.23 |
| the 9948-frame run | **0.00** |

Identical pixels, identical settings. Only the amount of video *after* them
differs. So this is neither data noise nor content — it is something global in
SegmentedFramePassEngine that degrades with total frame count.

### Ruled out

- **Our predictor settings.** Stock DIPLOMAT defaults and our
  `workflow_config.yaml` give the same answer on the same 300-frame clip:
  5.10 vs 5.11 bodies/frame. Settings are not the cause.
- **`segment_size`.** On a fixed 4000-frame clip, 1500 (ours) and 200 (stock)
  give 1.50 vs 1.52 bodies/frame. No effect.
- **The "No fix frame found … fallback mode" warning.** It appears in the *good*
  300-frame run as well as the bad 9948-frame one, so it does not discriminate.
- **Sparsification starving Viterbi.** `max_cells_per_frame: 50` does cost
  1–3 blobs per node per frame (500 recovers most, 2000 recovers all), but at 50
  the thorax channel still covers 4–5 of 5 blobs — nowhere near enough to
  explain a drop to 0.74.

### CAUSE FOUND: the skeleton passes

Ablation on a fixed 4000-frame clip:

| 4000-frame run | bodies/frame | coverage | frames with >=1 body |
|----------------|--------------|----------|----------------------|
| our settings | 1.50 | 0.18 | 0.833 |
| stock settings | 2.15 | 0.31 | 0.953 |
| **stock + `include_skeleton: false`** | **3.99** | **0.50** | **1.000** |

Disabling the skeleton term recovers essentially the 2000-frame quality (4.12) at
4000 frames. `CreateSkeleton` is a full-video pass that learns skeletal distance
distributions from every frame; on longer, sparser input those statistics
degrade, MITViterbi's skeleton term then suppresses correct candidates, and bad
skeletons additionally poison fix-frame selection in
`FixFrame.create_fix_frame`, which pushes segments into the degraded
`fix_frame = -1` sequential fallback (`predictors/sfpe/segmentation.py:55`).

Also rejected along the way:

- **`OptimizeStandardDeviation`.** Pinning `standard_deviation: 10` instead of
  `auto` changed nothing at 4000 frames (1.53 vs 1.50).
- **`segment_size`.** 1500 vs 200 on the same clip: 1.50 vs 1.52.

But our own overrides *do* cost real quality at length (1.50 vs stock 2.15).
They were tuned for the old ONNX canvas, which had ~17k cells above threshold per
node; the rebuilt canvas has ~3k and is far sharper, so `threshold: 0.1`,
`max_cells_per_frame: 50` and `obscured_survival_max: 15` are now just throttles.
**Drop our predictor_settings overrides and start from stock.**

Next tuning step once full length is confirmed: rather than disabling the
skeleton outright, try `skeleton_weight` at 0.01-0.05 with `include_skeleton`
left on, to keep some within-animal node coherence without letting it dominate.

---

## Correction-tool requirements (DIPLOMAT `interact`)

Goal: load the **full video** into DIPLOMAT's correction UI, not chunks, with the
fragment re-tracking feature.

| Requirement | Status |
|-------------|--------|
| `diplomat interact --state <f>.dipui` reopens the UI | available |
| A `.dipui` exists | **no** — SFPE only writes one when disk-backed; our `storage_mode: memory` produces none |
| One `.dipui` per video, not per chunk | needs a single full-video tracking run |
| wxPython | **not installed**; `wxpython 4.3.1 py311` exists on conda-forge |
| A display | wxPython is a desktop GUI — it cannot run over plain SSH |

The box is shared and already runs X sessions (`X1`, `X2`, `X3`, other users
logged in at seat0), but no VNC/xrdp is installed. So the split is: run steps
01–03 over SSH, then do correction sitting at the machine, or set up VNC or
`ssh -X`.

Read from the code (`core_ops/__init__.py:526`), `interact()` loops over the
`.dipui` files **sequentially**: it opens the UI for one, runs `on_end`, saves
that run's CSV via `_save_from_restore`, then moves to the next. So passing
several states gives several consecutive correction sessions, never one merged
timeline. A single correction pass over the whole recording therefore requires a
single tracking run over the whole video — there is no way around it from our
side.

### Agreed architecture (2026-09-02)

Stop chunking the video ourselves; let DIPLOMAT do its own internal segmentation
and tune that instead.

| Step | Change |
|------|--------|
| 01 | Keep motion shortening — that is the compute saving, and it is the point. Emit a **single** file: `chunk_frames: 0` already disables chunking. `frame_remap_000.csv` is still written. |
| 02 | Hand DIPLOMAT the whole shortened video in one run. Add `storage_mode: hybrid` so the `.dipui` is written for the correction UI. |
| 03 | Unchanged — expands the shortened timeline back to full video length via the frame remap, then metrics and labelled video. |

This is a config change rather than a rewrite: step 01 and step 03 already handle
the single-chunk case.

---

### Result after the fix (full pipeline, 11214)

Single 9948-frame run, stock settings + `include_skeleton: false` +
`storage_mode: hybrid`, then step 03:

| Measure | before (ours + skeleton) | after |
|---------|--------------------------|-------|
| bodies/frame from DIPLOMAT | 0.74 | **4.14** |
| slot coverage in the CSV | 0.079 | **0.389** |
| frames with at least one body | 0.550 | **1.000** |
| `full_length_tracks.h5` non-NaN | 0.1917 | **0.7636** |
| `full_length_tracks.h5` size | 23 KB | **250 KB** |
| `metrics_perframe.csv` tracks 0-2 | 0.500 / 0.257 / 0.168 | **1.000 each** |
| `.dipui` for the correction UI | none | **788 MB, written** |

Per-track coverage in the expanded file: tracks 0-3 at 0.89-1.00, track 4 at
0.58, track 5 at 0.14. That is consistent with the centroid model finding ~4.9
of 6 animals — we are now extracting close to everything the detector supplies,
and the remaining gap is a detection problem, not a tracking one.

---

## Full-pass audit (2026-09-02)

Swept all three scripts, the config, the notebook and requirements.

**Verified working, not broken:** the analysis notebook. Executed headless
against the real session (`nbconvert --execute`): 11508 frames, 6 animals,
9 figures written to `notebook_plots/`. It reads `full_length_tracks.h5` and
`metrics_perframe.csv`, both still produced.

**Bugs fixed**

| Where | Problem |
|-------|---------|
| `01` `main()` | `--skip-crop` also disabled the napari GUI, so zones, objects and the OCR region could not be marked without cropping. GUI, crop and OCR are now independent. |
| `01` `main()` | Numeric overrides used `x = args.x or cfg.get(...)`, which silently discards a legitimate `0` (a valid threshold, min_area, kernel, ocr_every, chunk_frames). Now `is not None`. |
| `01` `_extract_regions_from_viewer` | Read `viewer.layers["crop_region"]` / `["ocr_region"]` unconditionally — a `KeyError` once those layers became optional. Now tolerant. |
| `01` `_extract_regions_from_viewer` | Only `layer.data[0]` was used, so a second polygon drawn in the same layer was silently dropped. Now every shape becomes its own region (`name`, `name_2`, …). |
| `01` `write_analysis_config` | Docstring referenced `05_post_correction.py`, which no longer exists. Redundant local re-imports of `json`/`logging` shadowed the module logger. A region named but never drawn was written silently with no coordinates; now warns. |
| `03` `main()` | Same `or` bug on `max_animals`. |
| config | `output_codec: "mp4v"` was dead *and* wrong — the renderer hardcodes libx264 and never reads the key. |

**Redundancy removed**

- `00_convert_models.py` and its `model_conversion` config block (ONNX is gone).
- Dead config keys: `device` (now wired up and used), `max_parallel`,
  `output_codec` (all three were read by nothing).
- `--no-chunk`, which duplicated `--chunk-frames 0`.
- Unused imports (`os` in 01, `warnings` in 03), unused locals (`n_nodes`, `n`
  in 03), a redundant second `import pandas as pd` in `extract_timestamps`,
  f-strings with no placeholders, and a duplicated contradictory comment block
  on `DEFAULT_MAX_CHUNK_FRAMES`.
- `requirements_diplomat.txt` rewritten: it still described ONNX export, step 00
  and TensorFlow.
- Stale `__pycache__` (including the deleted step 00).

**Config is now the single source of truth** for steps 1-3. Added and wired:
`skip_gui`, `skip_crop`, `skip_labelled_video`, and under `diplomat`:
`device` (parsed into `gpu_index` / `use_cpu`), `peak_threshold`,
`refinement_kernel_size`. CLI flags still override, but nothing requires them.

**Every DIPLOMAT setting is now explicit.** Leaving most of them to DIPLOMAT's
defaults meant a future release could silently change our results, and left
nothing to tune. All 17 tunable predictor settings are written out (the 18th,
`dipui_file`, is deliberately script-managed so the correction state lands on a
predictable path), plus the full settings of all four frame passes:
ClusterFrames 4/4, OptimizeStandardDeviation 4/4, CreateSkeleton 8/8,
MITViterbi 13/13. Values match DIPLOMAT 0.4.x defaults with one deliberate
exception, `include_skeleton: false`, documented inline with its measurements.
Each setting carries a comment on what it does, and the ones we measured carry
the numbers.

`diagnostics/validate_config.py` resolves the whole block through DIPLOMAT's own
type and range casters and reports unknown or mistyped keys, including inside
each pass. Run it after editing the config.

Side effect worth noting: making the settings explicit *improved* results. On
the 300-frame clip, bodies/frame went 5.10 (stock) and 5.11 (old aggressive
settings) to **6.00 — all six animals in every frame**, coverage 0.88. The gain
is the skeleton being off; the earlier 300-frame runs both had it on.

**Checks run:** `py_compile` and `pyflakes` clean on all three scripts (the one
remaining warning is the deliberate `torchvision` import-order guard, which
carries a `# noqa`); config parses; step 02 confirmed to reach inference with
`device`/`peak_threshold`/`refinement_kernel_size` supplied from the config;
step 03 re-run on the real session reproduces `132 fragments, 44 chains`; ROI
extraction unit-tested against a stubbed viewer for multi-shape, missing-layer
and empty cases.

---

## DIPLOMAT vendored into the repo (2026-09-02)

The fork now lives in the git-tracked repository, so `pip install -e ".[sleap]"`
installs the tracker along with the pipeline. No separate clone, and no
dependence on the state of a branch we are still editing.

| | |
|---|---|
| Location | `src/diplomat/` — installed as the top-level `diplomat` package |
| Forked from | upstream `db7ce36` (branch `develop`) |
| Vendored at | `cc56778` |
| Local changes | 2 commits, both documented in `src/diplomat/VENDORED.md` |
| License | BSD-3-Clause, `src/diplomat/LICENSE`, credited in the repo README |

It is placed at `src/diplomat/` rather than nested inside `sleap_pipeline`
because DIPLOMAT uses absolute `diplomat.*` imports throughout and loads its
plugins by module path; renaming the package would mean rewriting it.

`pyproject.toml` changes: `numba` and `typing_extensions` added to runtime deps
(the rest of DIPLOMAT's requirements were already present); the `sleap` extra
now carries `sleap-nn`, `sleap-io`, `torch`, `torchvision`; a new `diplomat-ui`
extra for wxPython; `diplomat = "diplomat._cli_runner:main"` console script; and
`diplomat` package-data for its LICENSE. We keep `opencv-contrib-python-headless`
rather than upstream's `opencv-python` — nothing here uses cv2's GUI.

**Verified:** the vendored tree is byte-identical to the working install
(per-file md5, 111 files); it imports from the new location with both extractors
present and the predictor resolving; and `pip wheel` produces a wheel containing
all 112 diplomat files, the LICENSE, and both console scripts.

`workflow_scripts/` is no longer gitignored — 11 files are now tracked
(`archive/` and `__pycache__` stay ignored). `requirements_diplomat.txt` was
deleted: it duplicated the dependency list that `pyproject.toml` now owns, which
is exactly the kind of thing that drifts.

**Not done, needs a decision:** DIPLOMAT is packaged and usable, but the main
app's step flow (`src/sleap_pipeline/steps/`) still runs SLEAP inference at
step 04 and knows nothing about DIPLOMAT. Wiring it in as a tracking backend is
a separate design task.

**Pre-existing inconsistency worth resolving:** `pyproject.toml` declares
`license = {text = "MIT"}` while `README.md` states the project is GPL-3.0
(inherited from the vendored Argos code). That predates this work, but adding a
third license (BSD-3-Clause) makes it more visible.

---

## PICK UP HERE (2026-09-03 — superseded, see Current status)

The pipeline is working end to end with good coverage. Two threads remain.

**1. Enable the correction UI.** Everything on our side is ready — the `.dipui`
exists at
`11214_analysed/diplomat_predictions/motion_shortened_000.dipui`. What is left:

```bash
# install the GUI toolkit (py311 build exists on conda-forge)
conda install -n diplomat-pipeline -c conda-forge wxpython

# then, AT A DISPLAY (not over plain SSH):
diplomat interact -s ~/Documents/behaviour-recording-odornotrain/11214_analysed/diplomat_predictions/motion_shortened_000.dipui
```

Note it saves back to the run's original `output-file-path`, so check where the
corrected CSV lands and re-run step 03 afterwards to regenerate the h5, metrics
and labelled video from the corrected tracks.

**2. Detection ceiling.** The tracker is now extracting close to everything the
centroid model gives it, and that model finds only ~4.9 of 6 animals per frame
(30% of frames have all six). Track 5 sits at 0.14 coverage for this reason.
Options, cheapest first:

- Lower `--peak-threshold` on step 02 (frontend default 0.1) and re-measure with
  `diagnostics/cmp_bodies.py`.
- Raise `max_cells_per_frame` above the stock 100 — measured to recover 1-3
  blobs per node per frame at 500, all of them by 2000.
- Try `skeleton_weight` 0.01-0.05 with `include_skeleton: true`, to get some
  within-animal node coherence back without the collapse.
- If those plateau, it is a model problem: reflections and bright light sources
  in the arena mean some animals genuinely are not detectable in some frames,
  and the honest fix is more training data or manual correction.

Useful one-liner for any comparison:

```bash
~/miniconda3/envs/diplomat-pipeline/bin/python \
  ~/Documents/scripts/sleap/workflow_scripts/diagnostics/cmp_bodies.py \
  "label A=/path/to/a.csv" "label B=/path/to/b.csv"
```
(labels must not themselves contain `=`)

Diagnostics live at `~/Documents/scripts/sleap/workflow_scripts/diagnostics/`
(`audit_csv.py`, `verify_e2e.py`, `trace_loss.py`, `test_helpers.py`,
`test_topdown.py`, `centroid_motion.py`, `bench.py`). `/tmp/claude_wf/` has the
same files but does not survive a reboot.

### Environment (SSH box `roach`, 10.70.2.187)

| Item | Value |
|------|-------|
| Python | `~/miniconda3/envs/diplomat-pipeline/bin/python` (3.11.0) |
| GPU | RTX 4090, 24 GB |
| DIPLOMAT | editable from `~/DIPLOMAT`, branch `sleap-nn-frontend-fixes` |
| Key pkgs | sleap_nn 0.2.0, sleap-io 0.7.0, torch 2.12.0+cu130, torchvision 0.27.0 |
| Scripts | `~/Documents/scripts/sleap/workflow_scripts/` (active copy) |
| Test data | `~/Documents/behaviour-recording-odornotrain/11214{,_analysed}/` **only** |

`~/Public/scripts/workflow_scripts/` is a stale Apr-27 copy — **do not touch.**

Env changes 2026-09-01: removed conda envs `sleap-pipeline` (11G) and
`track_analysis` (2.2G); uninstalled `tensorflow`, `keras`, `tf2onnx` from
`diplomat-pipeline` (see the segfault note below). This disables the
`sleap_legacy` and `deeplabcut` frontends in that env, which is intended.

---

## Running `diplomat track` — two traps

**1. The config list needs bracket syntax.** Space-separated paths are collapsed
into a single `PosixPath` containing both, and every frontend then fails to
verify with a misleading "Could not find a frontend" message.

```bash
# WRONG - silently becomes one path
diplomat track -c /path/centroid /path/instance -v clip.avi -no 6

# RIGHT
diplomat track -c "[/path/centroid, /path/instance]" -v clip.avi -no 6 -bs 4
```

**2. TensorFlow before torchvision segfaults.** Confirmed in isolation:

| Import order | Result |
|---|---|
| `tensorflow` then `torchvision` | **segfault, exit 139** |
| `torchvision` then `tensorflow` | fine |

DIPLOMAT loads every frontend at startup and the dict order varies between runs,
so with TF installed this crashes intermittently — the `deeplabcut` /
`sleap_legacy` frontends import TF, then the `sleap` frontend imports torchvision
and the process dies. Fixed by uninstalling TF; `02_diplomat_track.py` should
also `import torchvision` before invoking DIPLOMAT so the guarantee survives an
env where TF comes back.

`No module named 'wx'` on startup is harmless — only the supervised (GUI)
predictor needs it.

---

## Upstream migration

`~/DIPLOMAT` is on branch `sleap-nn-frontend-fixes`, off `develop` @ `db7ce36`.
Revert point tagged **`pre-wip-patch`** → `16cf2ce` (v0.4.0).

> The install is editable, so the checkout **is** the live package.
> `git checkout pre-wip-patch` reverts instantly — and equally, no build step
> will catch a broken checkout.

### What upstream shipped

- `77d0107` — old SLEAP loading moved to `frontends/sleap_legacy/`.
- `db7ce36` — new `frontends/sleap/` targeting `torch` + `sleap_nn` + `sleap_io`.
- `pyproject.toml`: `sleap = ["sleap-nn", "sleap-io", "torch"]`; the TF stack
  demoted to `sleap-legacy`.

It did not run. The module could not even be imported, and the extractors were
still the Keras/ONNX ones copied over unchanged.

### What we fixed (commit `ecedbb9`)

Frontend:

| Area | Problem |
|------|---------|
| `sleap_providers` | `ConfigAndModels` undefined → `NameError` at import |
| `run_utils._load_model_configs` | imported `sleap_nn.inference.loaders`, which does not exist in 0.2.0 |
| `run_utils._dict_get_path` | `isinstance(x, dict)` rejects OmegaConf, so every config lookup returned its default |
| `sleap_metadata_from_config` | read SLEAP v1 paths (`data.labels.skeletons`, `model.heads`) instead of the sleap-nn schema |
| both `can_build` | were handed the model *path* where the *config* belongs |
| `BottomUpModelExtractor.extract` | confmap key was the literal placeholder `outputs["???"]` |
| `TopDownModelExtractor` | never migrated — still called `_keras_to_onnx_model`, `_reset_input_layer`, `PreProcessingLayer`, etc., none of which exist in the new module |
| `load_model.load_models` | referenced undefined `configs`, never imported `PredictorExtractor` |

Shared numpy helpers — these were **byte-identical to legacy**, so DIPLOMAT's
top-down SLEAP path was broken long before the rewrite:

| Helper | Problem |
|--------|---------|
| `_local_peak_estimation` | compared the window argmax against the *padded* image → always raised on shape mismatch |
| `_local_peak_estimation` | `center_idx != argmax` selected every cell that is **not** a local maximum. Almost certainly the source of the "2797 spurious centroid peaks → 167 GB OOM" that our rejected patch C worked around |
| `_local_peak_estimation` | returned `(batch, y-from-column, x-from-row, part)` while every consumer unpacks `(batch, row, column, part)` |
| `_local_peak_estimation` | integral-refinement branch could not broadcast `(M,5,5,1)` against a `(3,1,5,5)` kernel, never divided by the weight channel, and sampled a window offset by one cell |
| `_interpolate_crop` | used `[:-1]` as the unshifted bilinear sample, returning an array one cell larger than the crop it replaces |
| `_create_integral_offsets` | einsum could not broadcast `(B,H,W,C)` against `(3,)`, then sliced a length-1 axis as `[:2]` / `[2:]` |

The top-down extractor also now expands each **(crop, body part)** pair into its
own `_restore_crops` entry. The old call passed rank-4 crops and used the image
channel count as the output channel count, which only works when there is
exactly one body part.

Helper contracts are pinned by `/tmp/claude_wf/test_helpers.py`.

### Not needed after all

`sleap_nn` 0.2.0 `predictors.py:1209` dereferences `preprocess_config["scale"]`
with no `None` guard, so `TopDownPredictor.from_trained_models` crashes on its
own default. We load the LightningModules directly instead, so this never fires.
Still worth reporting upstream to sleap-nn.

---

## Results so far

Verified extractor output on real frames (4 frames from chunk 000):

```
TrackingData scmap=(4, 789, 1191, 3) stride=1.333, offsets present
canvas extent 1052 x 1588 == video 1052 x 1588
distinct blobs per node: 4-5  (centroid finds ~4.9 animals/frame)
```

Peak positions agree with independently measured centroid positions, and
`n>0.1` per node channel dropped from ~17,000 (old ONNX canvas, smeared by our
Gaussian centrality mask) to ~3,000.

### Frozen-track bug — structural pathologies fixed, coverage still poor

Note the confound: the 300-frame column came from a bare `diplomat track` run in
a directory with no `workflow_config.yaml`, so it used DIPLOMAT's **stock**
predictor settings. The 9948-frame column used ours. Chunk length is the obvious
variable but it is not the only one — isolate them before concluding.

| Metric | Old ONNX driver (9948) | New (9948) | New (300-frame clip) |
|--------|------------------------|------------|----------------------|
| all-nodes-collapsed-to-a-point | up to **14.2%** | **0.000** | 0.000 |
| two tracks stacked <5 px apart | 5.8% | **0.000** | 7.5% |
| likelihood > 0.1 | 0.02 – 0.42 | 0.02 – 0.24 | 0.20 – 1.00 |
| unique thorax positions | 98 – 316 | 30 – 471 | — |
| non-NaN fraction (via `03`) | 0.188 | 0.692 (clip) | — |

**Fixed for good:** node collapse and duplicate tracks stacked on one animal are
gone entirely. Output CSV is 7.17 MB against the baseline's 3.83 MB.

**Still wrong:** confidence coverage *degrades with chunk length* — 0.8–1.0 over
300 frames, but 0.02–0.24 over 9948, on identical settings. Thorax step-size
medians are still 0.00 for every body.

Leading hypotheses, in order:

1. **Centroid under-detection.** Only ~30% of sampled frames yield all 6 animals
   (mean 4.91). SFPE reports *"No fix frame found over the entire video! Running
   in fallback mode"* — it never finds a frame where all 6 are confidently
   present, so it cannot anchor identities and falls back.
2. **Sparsification starving Viterbi.** `max_cells_per_frame: 50` with
   `threshold: 0.1` across 3 nodes × 6 animals. Try raising both, and compare a
   run with DIPLOMAT's stock settings (the 300-frame CLI run that scored
   0.2–1.0 likelihood used stock defaults, not ours — worth isolating).
3. **`segment_size: 1500`** interacting with chunk length.

### Where the data actually goes (traced end to end)

Measured with `diagnostics/trace_loss.py` on the full 9948-frame chunk:

| Stage | non-NaN fraction |
|-------|------------------|
| `parse_diplomat_csv` (likelihood ≥ 0.1) | 0.0786 |
| `stitch_chunks` | 0.0786 |
| `global_stitch` — **before** fix | **0.0039** |
| `global_stitch` — after fix | **0.0585** |
| `reconstruct_full_timeline` | 0.1917 *(inflated, see below)* |

Two things this settles:

**1. Our likelihood threshold is irrelevant.** DIPLOMAT's likelihoods are
effectively binary — `>0.01`, `>0.05`, `>0.1` and `>0.5` all give exactly 0.079.
A slot either has a pose or it does not. So the real number is that **DIPLOMAT
emits poses for only 7.9% of (frame, track, node) slots**, and no threshold
tuning in `03` will change that. Fixing it means fixing tracking, not parsing.

**2. `global_stitch` was throwing away ~95% of what survived.** The rebuild step
ended with `for out_t, chain in enumerate(chains[:max_animals])`. Sparse
detections give many short fragments (139 fragments → 37 chains here), and every
chain past the sixth was silently dropped — chosen by fragment index, so
arbitrarily rather than best-first. It now packs chains into the available
tracks largest-first, a chain joining any track whose frames it does not collide
with. Retention went from 5% to 74% of parsed detections.

Residual loss (0.0786 → 0.0585) is chains that collide with all six slots; an
interval-graph colouring would recover more, but this was the 15× win.

**Beware the expansion number.** `full_length_tracks.h5` reports 0.1917 non-NaN,
*higher* than its input, because `reconstruct_full_timeline` holds and
interpolates values across the shortened→original frame mapping. Track 0's 5754
"valid" frames come from 80 real detections, which is why per-track
`median_step` is 0.00. Judge tracking quality on the **stitched** file, never on
the expanded one.

### Tuning experiments to run next

In rough order of expected value:

1. **Stock vs our predictor settings**, same chunk. The one run that scored
   0.8–1.0 likelihood used DIPLOMAT's defaults; ours scored 0.02–0.24 on a
   longer chunk. Two variables changed at once — separate them first.
2. **`max_cells_per_frame`** (currently 50) and **`threshold`** (0.1) in
   `workflow_config.yaml`. With 6 animals × 3 nodes, 50 cells may starve Viterbi.
3. **Centroid detection**: only ~30% of frames yield all 6 animals (mean 4.91),
   so SFPE never finds a "fix frame" and falls back. Try lowering
   `--peak-threshold` (default 0.1 in the frontend) before blaming the model.
4. **Chunk length**: 300 frames behaved far better than 9948. If quality tracks
   chunk length even at fixed settings, lower `chunk_frames` in step 01.

`02_diplomat_track.py` exposes `--peak-threshold` and `--refinement-kernel-size`
for 1 and 3; `audit_csv.py` gives a comparable score for each run.

---

## Known issue in our scripts (2026-09-02 — fixed since)

**`03_post_processing.py` will mis-parse DIPLOMAT's CSV.** `parse_diplomat_csv`
(line 95) reads with `index_col=0`, but `save_diplomat_table` writes
`to_csv(..., index=False)`. Dropping `index_col=0` is required, or the first data
column (`Body1/head/x`) is eaten as the index and every column shifts by one.
Track names are `Body1..BodyN` rather than `track_1..track_N`; the parser derives
names dynamically, so nothing else changes.

**`00_convert_models.py` had a hardcoded `crop_size = 192`** while the model was
trained with `crop_size: 128`, and `02` used that value to cut real crops. Fixed
in passing; the file is slated for deletion anyway.

---

## Model facts (trial4)

| | centroid | centered_instance |
|---|---|---|
| `preprocessing.scale` | 0.5 | 0.75 |
| `crop_size` | — | **128** |
| output stride (orig px) | 2.0 | 1.333 |
| sigma | 5.0 | 8.0 |
| nodes | — | head, thorax, cercal |
| edges | — | (thorax,head), (thorax,cercal) |
| backbone | unet, max_stride 16, output_stride 1 | same |

sleap-nn config layout: `data_config.skeletons`,
`data_config.preprocessing.{scale,crop_size,ensure_grayscale,max_height,max_width}`,
`model_config.head_configs.<type>.confmaps.{sigma,part_names,anchor_part}`,
`trainer_config.train_data_loader.batch_size`.

LightningModules take rank-5 `(B, 1, C, H, W)`, normalise on device (uint8 or
0-255 floats), and return the head tensor directly.

---

## Diagnostic scripts (`/tmp/claude_wf/` on the box)

| Script | Purpose |
|--------|---------|
| `audit_csv.py` | Tracking pathologies in an output CSV (handles both index styles) |
| `test_helpers.py` | Pins the coordinate/shape contracts of the numpy helpers |
| `test_topdown.py` | Builds the frontend extractor and runs it on real frames |
| `centroid_motion.py` | Whether raw centroid detections move across a chunk |
| `diag_extractor.py`, `sweep_nms.py` | Older ONNX-driver diagnostics |
| `probe_sleap_nn.py`, `probe3/4/5.py` | sleap-nn API and config introspection |

---

## Run commands

```bash
PY=~/miniconda3/envs/diplomat-pipeline/bin/python
C=~/Documents/cockroach_in_sleap/models/centroid/trial4
I=~/Documents/cockroach_in_sleap/models/centered_instance/trial4

$PY -m diplomat track -c "[$C, $I]" -v chunk.avi -no 6 -bs 4

# Revert DIPLOMAT to last known-good (editable install, effective immediately)
cd ~/DIPLOMAT && git checkout pre-wip-patch
```

---

## Parameter sweep, 2026-09-02/03 — `max_cells_per_frame` is the quality knob

17 single-parameter variants off the working baseline, one 9948-frame 6-animal
session, run on `roach`. Full table: `/tmp/claude_wf/grid/results.csv`.

The metric that matters is **`frac_frames_all`** — the fraction of frames in
which *every* animal is detected. `FixFrame.compute_single_score` scores a frame
`-inf` unless all `num_outputs` bodies have a location, so only those frames can
seed a segment. Starve that and bodies stay in the occluded state (location
held, likelihood exactly 0.0) for the rest of their segment.

| variant | bodies/f | slot coverage | frames with all 6 | fragments | runtime |
|---|---|---|---|---|---|
| max_cells_2000 | 5.465 | 0.836 | 0.610 | 63 | 14703 s |
| **max_cells_500** | **5.247** | **0.762** | **0.488** | **64** | **1004 s** |
| refinement_off | 4.144 | 0.487 | 0.031 | 109 | 405 s |
| occluded_prob_0.3 | 4.122 | 0.507 | 0.031 | 100 | 625 s |
| peak_threshold_0.05 | 4.029 | 0.501 | 0.035 | 104 | 2053 s |
| segment_size_1000 | 4.007 | 0.500 | 0.030 | **53** | 628 s |
| baseline (cap 100) | 3.993 | 0.501 | 0.034 | 99 | 2212 s |
| skeleton_w0.01 | 2.967 | 0.435 | 0.025 | 112 | 675 s |
| skeleton_w0.05 | 2.179 | 0.317 | 0.025 | 131 | 675 s |

`sparse_threshold_0.01`, `relaxed_max_radius_2`, `survival_max_25/100` and
`assignment_greedy` were bit-identical to baseline on every quality column.

### Conclusions

1. **`max_cells_per_frame: 100 -> 500`.** 14x more usable seed frames
   (0.034 -> 0.488), coverage 0.501 -> 0.762, fragments 99 -> 64 — and it runs
   *faster* than the baseline (1004 s vs 2212 s). Adopted as the default.
2. **2000 is not worth it by default.** +12 points of all-6 for 14.6x the
   runtime (4 h/session). Reserve for a final quality-critical pass.
3. **`peak_threshold` is not the bottleneck.** 0.05 / 0.1 / 0.2 give coverage
   0.5009 / 0.5006 / 0.4978 — indistinguishable. Lowering it only costs runtime.
   An earlier hypothesis that the centroid stage was starving detection is
   **not supported**; the loss is at sparsification, downstream of it.
4. **Skeleton weighting actively hurts**, badly and monotonically. Consistent
   with the earlier length-dependent collapse. Keep `include_skeleton` off.
5. **Larger segments reduce fragmentation** (1000 -> 53 fragments vs 99) at
   unchanged coverage, so a *smaller* `segment_size` is not indicated. Left at
   200; worth re-sweeping now that the cell cap has moved.

### Occlusion convention — do not mistake it for missing detections

`segmented_frame_pass_engine.py:775` returns the occluded location with
probability **exactly 0.0**. DIPLOMAT emits a plausible in-frame position for
every body in every frame; likelihood 0 means "not directly detected here".
On the baseline run, 61.1% of cells were likelihood 0 and only 38.9% were 1.0 —
the value is binary, never intermediate.

Those held positions are **not** useful estimates: 99.9% of consecutive
occluded steps are exactly 0.0 px (max 4.1 px). They are a frozen point, not an
inference. Dropping them at a likelihood threshold and interpolating is
therefore reasonable — but it is why per-animal detection rates looked like
0.32-0.79 and why occlusion runs were uniformly 199 frames at `segment_size`
200. Fixing the seed-frame supply (conclusion 1) attacks the cause; the
threshold only hides it.

---

## Historical: rejected patching attempt (2026-05)

Six patches wedging ONNX into DIPLOMAT's old SLEAP frontend
(`archive/diplomat_patching_attempt/patch_diplomat_all.py`). Rejected as too
fragile. Worth noting that patch C — the OOM workaround that cost centroid
resolution — was compensating for the inverted peak test in
`_local_peak_estimation`, now fixed properly upstream in our branch.
