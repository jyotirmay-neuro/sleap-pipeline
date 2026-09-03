# Vendored DIPLOMAT

This directory is a **vendored copy** of [DIPLOMAT](https://github.com/TravisWheelerLab/DIPLOMAT)
by the Travis Wheeler Lab, licensed BSD-3-Clause (see `LICENSE` beside this
file). It is installed as the top-level `diplomat` package by this project's
`pyproject.toml`, and keeps its own `diplomat` console script.

## Why it is vendored rather than a dependency

The pipeline depends on fixes that are not upstream yet. Pinning a released
version would not work — the code we need does not exist in any release — and
pointing at a git branch would make installs depend on the state of a fork we
are still changing. Vendoring makes `pip install -e .` reproduce the exact
tracker the pipeline was validated against.

## Provenance

| | |
|---|---|
| Upstream | https://github.com/TravisWheelerLab/DIPLOMAT |
| Forked from | `db7ce36` on branch `develop` ("More new sleap frontend work") |
| Vendored at | `cc56778` |
| License | BSD-3-Clause |

Upstream `develop` was mid-rewrite of the SLEAP frontend for native `sleap_nn`
(PyTorch); the old TensorFlow/Keras path had been moved to
`frontends/sleap_legacy/`. That rewrite did not run, so this copy carries the
work needed to make it run.

## Local changes

Two upstream-fix commits on top of `db7ce36`, plus one pipeline-specific
addition (the breakpoint worklist, described after them). The fixes are confined
to `diplomat/frontends/sleap/` except where noted.

**`ecedbb9` — make the sleap-nn frontend load and run top-down models**

The new frontend could not be imported at all, and its extractors were still the
SLEAP≤1.4 Keras/ONNX ones copied across unchanged.

- `ConfigAndModels` was undefined — a `NameError` at import time.
- `_load_model_configs` imported `sleap_nn.inference.loaders`, which no longer
  exists in sleap-nn 0.2.0; it now reads `training_config.yaml` with OmegaConf.
- `_dict_get_path` rejected OmegaConf containers because they are not `dict`
  instances, so every config lookup silently returned its default.
- Metadata was read from the SLEAP v1 schema rather than sleap-nn's.
- Both `can_build` methods were handed the model path where the config belongs.
- `BottomUpModelExtractor` had a literal placeholder, `outputs["???"]`, for the
  confmap key.
- `TopDownModelExtractor` was never migrated. It is now ported to sleap-nn
  LightningModules, and expands each (crop, body part) pair into its own
  `_restore_crops` entry — the previous call passed rank-4 crops and used the
  image channel count as the output channel count, which only works with
  exactly one body part.
- `load_models` referenced an undefined name and never imported
  `PredictorExtractor`.

It also fixes long-standing bugs in the shared numpy helpers. These are
byte-identical in `sleap_legacy`, so the legacy frontend is affected too:

- `_local_peak_estimation` compared the window argmax against the *padded*
  image, so it always raised on a shape mismatch; and it selected cells that
  were **not** local maxima, the likely source of spurious-peak explosions.
- The same function returned `(batch, y-from-column, x-from-row, part)` while
  every consumer unpacks `(batch, row, column, part)`.
- Its integral-refinement branch could not broadcast the neighbourhood against
  the kernel, never divided through by the weight channel, and sampled a window
  offset by one cell.
- `_interpolate_crop` used `[:-1]` as its unshifted bilinear sample, returning
  an array one cell larger than the crop it replaces.
- `_create_integral_offsets` used an einsum that could not broadcast, then
  sliced a length-1 axis as `[:2]` and `[2:]`.

**`cc56778` — compute integral offsets with separable correlations**

`_create_integral_offsets` built a `(batch, height, width, part, k, k)` sliding
window view and contracted it with einsum. On a 790×1192×3 canvas with k=5 that
is ~70M elements per frame, and it dominated the whole pipeline: 5.24 s of the
5.56 s spent on a batch of 8 frames, against 0.12 s for both GPU models
combined. The window is separable, so it reduces to six 1-D correlations.
Output is unchanged (max absolute difference 5e-7, float32 rounding); end to end
went from 1.44 to 11.33 frames/sec on an RTX 4090.

**Correction-UI additions (pipeline additions, not upstream fixes)**

Five related changes, aimed at one problem: the editor could re-run tracking
around a human correction — its central feature — but nothing on screen said so,
and nothing helped decide *which* frames were worth correcting.

1. `wx_gui/triage.py` (new). Ranks tracking errors by estimated **corrupted
   trajectory-frames** rather than by model uncertainty. Detects identity swaps
   (velocity continuity across a crossing, since positions coincide at the
   moment identities are lost), teleports and gaps, and separates damage a
   reviewer can repair from damage they cannot — a long gap means the detector
   never found the animal, and no amount of review creates that data. Pure
   numpy, tested headlessly.

2. `wx_gui/metrics_panel.py` (new), plus `compute_scores_per_body` on
   `ScoreEngine` and both shipped scorers. The score engines already computed a
   value per animal and then collapsed it with `max`; keeping the axis lets the
   panel answer "*which* animal is bad here?". The aggregate is unchanged
   bit-for-bit (asserted in `tests/test_scorer_per_body.py`). The panel adds
   per-animal breakdown, metric/animal filtering, and pop-out to its own window.

3. `wx_gui/track_ribbon.py` (new). One timeline strip per animal: solid where
   tracked, pale where not, ticks at swaps and teleports. Makes per-animal
   coverage legible at a glance, which the per-frame score graphs cannot show.

4. `wx_gui/breakpoint_list.py` (new). Ranked, filterable worklist, now with two
   ranking modes — detector severity, and metric damage from `triage`. Damage
   mode reports where to stop, and offers a one-click repair for identity swaps
   via the existing `IdentitySwapper` (so it is undoable like any other swap).

5. Discoverability fixes in `wx_gui/fpe_editor.py` and
   `predictors/supervised_sfpe/supervised_segmented_frame_pass_engine.py`.
   Pressing **Run Frame Passes** with no pending edits returned silently
   (`if submit_evt and len(self._changed_frames) == 0: return False`), which
   reads as a broken feature; it now explains what is missing and how to make
   an edit. A standing hint bar shows the edit gesture and the count of pending
   edits, and the Help dialog leads with the correction loop.

Toolbar entries: Alt+B worklist, Alt+M metrics, Alt+R coverage ribbon. Also
`probability_displayer.py` gained an optional per-plot accent colour so stacked
per-animal rows can be told apart, leaving flagged/error colours unchanged.

**Breakpoint worklist (original note)**

`wx_gui/breakpoint_list.py` is new, plus a toolbar entry in `wx_gui/fpe_editor.py`
(Alt+B) and two public accessors on `ScoreEngineDisplayer` in `wx_gui/score_lib.py`
(`get_name`, `get_bad_locations`) so the panel does not reach into privates.

DIPLOMAT already computes per-frame scores and draws them as a graph, with
Alt+Left/Right to step between flagged frames. That suits browsing but not
*working through* a video: you cannot see how many problems remain, which are
worst, or which you have already handled. The panel turns the same scores into
a ranked, filterable table — worst first, click a row to jump, mark rows done,
filter by detector. It reads from the editor's existing score displays, so it
adds no computation and cannot disagree with the graph.

Severity is per-detector, split at the 50th and 80th percentiles of that
engine's own flagged scores: engines report on different scales (entropy vs
standard deviations) and a shared absolute cut-off would be meaningless.

Verified interactively against a real 300-frame state: the list populates on
Refresh after a threshold change, ranks severe/moderate/minor correctly, jumps
the video on row click, and Mark done / Hide done behave. The `collect_breakpoints`
logic is unit-tested separately with wx stubbed.

## Upgrading

The upstream fixes are two clean commits, so they can be replayed:

```bash
git clone https://github.com/TravisWheelerLab/DIPLOMAT.git
cd DIPLOMAT && git checkout <new-upstream-commit>
git cherry-pick ecedbb9 cc56778     # from the fork these were made on
```

The correction-UI additions are not in those commits — carry over
`wx_gui/triage.py`, `wx_gui/metrics_panel.py`, `wx_gui/track_ribbon.py` and
`wx_gui/breakpoint_list.py` wholesale, plus in `wx_gui/fpe_editor.py` the three
toolbar entries (Alt+B/M/R) and their `_toggle_*` methods, `_jump_to_frame`,
`_triage_poses`, `_apply_triage_fix`, `set_pending_provider` / `_refresh_hint`
and the `HINT_*` constants, the refresh hooks in `_do_fb_run`, and the two new
Help entries; in `wx_gui/score_lib.py` the four accessors
(`get_name`, `get_bad_locations`, `compute_per_body`, `compute_bad_indexes`)
and `ScoreEngine.compute_scores_per_body`; in
`predictors/supervised_fpe/scorers.py` the `_score_matrix` split on both
engines; in `wx_gui/probability_displayer.py` the accent-colour support; and in
`predictors/supervised_sfpe/supervised_segmented_frame_pass_engine.py` the
empty-edit explanation and `set_pending_provider` call.

Then re-vendor, and re-run `workflow_scripts/diagnostics/validate_config.py`
plus a tracking run before trusting the result. If upstream lands equivalent
fixes, drop the vendored copy and depend on the release instead.

## Do not install `diplomat-track` alongside this

A pip-installed `diplomat-track` provides the same top-level `diplomat` package
and will shadow or be shadowed by this one, depending on path order. If you have
one from earlier work:

```bash
pip uninstall diplomat-track
```

## TensorFlow warning at startup

DIPLOMAT loads every installed frontend at import. With TensorFlow absent — which
is deliberate, see the `sleap` extra in `pyproject.toml` — the `deeplabcut` and
`sleap_legacy` frontends fail to load and print an `ImportWarning` each. That is
expected and harmless. Installing TensorFlow is *not* the fix: importing it
before torchvision segfaults the interpreter, and frontend load order varies
between runs.
