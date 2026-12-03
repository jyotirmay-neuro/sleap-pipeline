# Workflow Scripts — DIPLOMAT Pipeline

Multi-animal tracking with DIPLOMAT on SLEAP-NN models, as four standalone
scripts and a notebook. This is the research path the lab runs on the GPU box;
the packaged `sleap-pipeline` app in `src/sleap_pipeline/` carries the same
methods behind its own CLI (see the top-level README).

DIPLOMAT loads SLEAP-NN (PyTorch) checkpoints natively through its `sleap`
frontend, so there is no model-conversion step — the trained model directories
are passed straight through.

## Pipeline

| Step | Script | Purpose |
|------|--------|---------|
| 1 | `01_prep_data.py` | Merge → mark regions → crop → OCR → motion-shorten |
| 2 | `02_diplomat_track.py` | DIPLOMAT tracking over the motion-shortened video |
| 3 | `03_post_processing.py` | Place animals by agreeing parts → link fragments → (hand correction) → expand to full length → metrics → labelled video |
| — | `analysis_notebook.ipynb` | Per-session analysis: positions, headings, trajectories, occupancy, speed, proximity, zones and objects, orientation towards targets, quality |
| 4 | `04_cross_session.py` | Compare sessions: target-zone use and object interaction, with statistics. **Written for the recording_rl design** (see below) |

```bash
python 01_prep_data.py /path/to/raw_videos            # writes <name>_analysed/
python 02_diplomat_track.py /path/to/session_dir
python 03_post_processing.py /path/to/session_dir     # = --stage all
jupyter notebook analysis_notebook.ipynb               # run from inside the session dir
python 04_cross_session.py --sessions name=DIR ... --out OUT_DIR
```

Each of steps 1–3 also takes `--config /path/to/workflow_config.yaml`.

### Step 1 — preparation

Merges the raw recordings into one video, optionally crops to the arena,
optionally reads the burnt-in timestamp, then motion-shortens — dropping frames
where nothing moves, which is where the compute saving comes from. By default
the result is a **single** `motion_shortened_000.avi`: DIPLOMAT does its own
internal segmentation and needs the whole video in one run, and one state file
per session is what lets the correction UI show the whole recording. Step 3 maps
the shortened timeline back to full length using `frame_remap_000.csv`.

The frame rate is read from the merged video with ffprobe. When the nominal
rate disagrees with frames-over-duration by more than 5% (a stream-copy concat
can leave 59.94 on a 20 fps recording), the measured rate wins, with a warning.

Three switches are independent of one another:

| Setting | Effect |
|---------|--------|
| `skip_gui` | Never open napari; take every region from the config. Use for headless/SSH runs. |
| `skip_crop` | Do not crop. The GUI still opens for zones, objects and the OCR region. |
| `skip_ocr` | No timestamp extraction, and no OCR region is asked for. |

**Marking several sessions in one sitting.** `--regions-only` merges, opens the
GUI, saves `analysis_config.json` and stops, so all sessions can be marked
before any of the long processing starts. A second run without it picks the
saved regions up and needs no display. A saved marking always wins over the
config and is never rewritten; delete `analysis_config.json` to mark again.

Any number of zones and objects is supported: draw several shapes in one napari
layer (they become `name`, `name_2`, …), or add a `zone_X` / `object_X` layer.
With `skip_gui: true` each entry needs its own `points` list in the config; a
region named but never drawn is reported as a warning.

### Step 2 — tracking

A thin wrapper over `diplomat.track_with`. Besides the tracking CSV it writes
the `.dipui` correction state (needs a disk-backed `storage_mode`) and keeps the
tracker's own CSV as `motion_shortened_NNN.raw.csv`.

The state file is written to `dipui_dir` (a fast local disk) and moved beside
the predictions when the chunk finishes: DIPLOMAT's disk storage rewrites its
own bookkeeping on every chunk write, which turned a 4.5 GB state into 1.5 TB of
writes on a slow disk. The move is safe for unattended multi-day runs: each
state file is claimed by the run writing it (PID + start time), its space is
checked on both disks before tracking starts, a failed move is kept and retried
on the next run, orphans of crashed runs are swept at startup, and an unwritable
`dipui_dir` falls back to the video's own directory.

### Step 3 — post-processing

1. **Placement.** Each animal is placed by the group of parts whose distances
   match the labelled skeleton; a part that agrees with nothing is ignored.
   Two agreeing parts place an animal, three spanning it give a heading.
   Positions are read off at `anchor_node` (from the config, else the
   `anchor_part` the models were trained on, else `thorax`, else the middle
   part — each fallback is logged).
2. **Linking.** Fragments are joined on body position and heading (Hungarian
   assignment); an unlinkable chain takes the slot whose animal was last seen
   nearest to it.
3. **Quality.** `track_quality.csv`: coverage, how many parts backed each
   position, duplicate tracks on one animal, jumps — the faults post-processing
   cannot repair and a hand pass has to.
4. **Expansion** to the original timeline. Short gaps are filled with a rigid
   body fit, removed frames hold the last position, and `position_source`
   (saved beside the tracks) says for every frame and animal whether its
   position was *tracked*, *interpolated*, *held* or *missing*.
5. **Metrics** (`metrics_perframe.csv`) and the **labelled video**.

Animals are called **A1..An** in every output (DIPLOMAT's CSV says
Body1..BodyN).

`--stage` splits step 3 around the hand correction:

| Stage | Does |
|-------|------|
| `all` (default) | Everything, for runs with no hand correction. |
| `link` | Placement, linking and quality, then exports the linked tracks to `correction/` and stops. (`quality` is the old name.) |
| `expand` | Applies any edits found in `correction/`, then expansion, metrics and video. |

## Manual correction

Order of work: **tune tracking → let post-processing repair what it can → fix
the rest by hand.** The hand pass edits the *linked* tracks, the ones the
figures use, with DIPLOMAT's light editor:

```bash
python 03_post_processing.py SESSION --stage link
# follow SESSION/correction/README.txt, which has the exact command per video:
diplomat tweak -v SESSION/motion_chunks/motion_shortened_000.avi -c SESSION/correction/tracks_000.csv
python 03_post_processing.py SESSION --stage expand
```

- In `tracks_NNN.csv`, `Body<k>` is animal `A<k>`. `tweak` saves into the same
  file.
- `--stage expand` with an unedited file changes nothing. With edits, it takes
  the file's tracks as they are — **no re-linking**, since linking is not
  idempotent and could renumber the animals you just fixed — keeps the earlier
  outputs as `*.uncorrected.*`, and writes `correction/applied.csv` (frames
  moved, added and removed per animal and part).
- Re-running `--stage link` after an edit refuses. `--force` re-links anyway
  and moves the edits to `correction.<timestamp>/` first.

**`diplomat interact`** is for the heavy cases — an animal lost for a long
stretch, where re-running tracking on a fragment is the point. It opens the raw
state, shows DIPLOMAT's own identities (not A1..An), and writes over
`diplomat_predictions/motion_shortened_NNN.csv`. Use it *before* `--stage link`,
at the box console: opening costs about 0.125 s per frame, and state files are
5–20 GB per session. Step 3 notices the overwrite against the `.raw.csv` copy
and says so.

```bash
conda install -n diplomat-pipeline -c conda-forge wxpython      # once
diplomat interact -s SESSION/diplomat_predictions/motion_shortened_000.dipui
```

Both editors are wxPython desktop GUIs: run them at the machine, not over plain
SSH. On Windows, a script that calls `diplomat.interact` needs an
`if __name__ == "__main__":` guard.

## Step 4 — cross-session comparison (experiment-specific)

`04_cross_session.py` measures every session the same way from its
`full_length_tracks.h5` and regions: time in the target zone, in the neutral
rest of the arena, their ratio, and interaction with the dish (mid-body within
2× the dish's diameter, with 1× and 3× reported for sensitivity), each also
over tracked frames only. Groups are compared with Mann-Whitney U, a
block-bootstrap CI over 10-minute rolling windows, and Theil-Sen slopes per
hour; `methods.md` records the cutoffs and caveats.

The session names (`pre_blocked`, `post_open`, `full_block`, …), the groups and
the comparisons are those of the recording_rl design and are hard-coded in the
script (`build_groups`, `COMPARISONS`, `SESSION_COLOURS`). For another design,
edit those three. The measures themselves are general; the packaged app's
`--zone-use` computes the generic measures across registered conditions.

## Configuration

`workflow_config.yaml` is the single source of truth for steps 1–3. Command-line
flags exist for one-off overrides and always win, but nothing needs them. The
notebook and step 4 read results, not parameters.

Two configs are kept:

| File | For |
|------|-----|
| `workflow_config.yaml` | The 5-node `sleap_invert` models (c1..c5, anchor c3), 5 animals, the recording_rl rig (2560×1440, 20 fps). |
| `workflow_config.trial4_3node.yaml` | The 3-node trial4 models (head/thorax/cercal), 6 animals, 11214 at 15 fps. |

Every DIPLOMAT tracking setting is written out explicitly, including all frame
passes, so a future DIPLOMAT release cannot silently change how this pipeline
behaves. The step scripts pass the block through verbatim. The comments beside
each value record why it was chosen and what was measured.

Pixel and frame thresholds in post-processing are scaled from the 11214 values
by body length (×1.7) and frame rate (×4/3), not tuned on the new rig.

Check the config before committing to a long run:

```bash
python diagnostics/validate_config.py workflow_config.yaml
```

It resolves every value through DIPLOMAT's own type and range casters and flags
unknown or mistyped keys, including inside each frame pass. The authoritative
option list:

```bash
diplomat predictors list_settings SegmentedFramePassEngine
```

## Diagnostics

| Script | Use |
|--------|-----|
| `diagnostics/validate_config.py [yaml]` | Check the config against DIPLOMAT's setting specs. |
| `diagnostics/cmp_bodies.py "A=a.csv" "B=b.csv"` | Bodies per frame and slot coverage, side by side. Labels must not contain `=`. |
| `diagnostics/audit_csv.py <csv> [anchor]` | Tracking pathologies: node collapse, duplicate tracks, step sizes. |
| `diagnostics/pose_plausibility.py <csv>... [--parts ...]` | Pose shape: segment-length consistency, bends, folds, flips. |
| `diagnostics/skeleton_sweep.py --clip <video> --out <dir>` | Re-tune `skeleton_weight` × `segment_size` on a clip, scored on coverage **and** pose shape. Run it whenever the models change. |

Judge tracking settings on continuity and on part redundancy, not on coverage
alone: a run can buy coverage with anatomically impossible poses.

## Setup

DIPLOMAT is **vendored into this repository** at `src/diplomat`, so installing
the pipeline installs the tracker too. See `src/diplomat/VENDORED.md` for what
was changed and why.

```bash
conda create -n diplomat-pipeline python=3.11
conda activate diplomat-pipeline

cd <repo root>
pip install -e ".[sleap]"          # pipeline + vendored DIPLOMAT + sleap-nn

# Only for the correction editors (needs a display):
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

## Outputs, per session

```
<name>_analysed/
  merged.mp4, merged_cropped.mp4
  analysis_config.json            fps, crop, zones, objects, OCR region
  motion_chunks/                  motion_shortened_NNN.avi, frame_remap_NNN.csv
  diplomat_predictions/           motion_shortened_NNN.csv (+ .raw.csv), .dipui
  stitched_shortened_tracks.h5    linked tracks, motion-shortened timeline
  track_quality.csv
  correction/                     tracks_NNN.csv, README.txt, baseline.npz, applied.csv
  full_length_tracks.h5           original timeline, with position_source
  metrics_perframe.csv
  labelled_video.mp4
  *.uncorrected.*                 outputs from before the first applied edit
```

## Notes

- Judge tracking quality on `stitched_shortened_tracks.h5` or
  `track_quality.csv`, not on `full_length_tracks.h5`: expansion fills removed
  frames, so the full-length file always looks more complete than tracking
  was. `position_source` says which frames were actually seen.
- DIPLOMAT writes no frame-index column in its CSV; step 3 also reads the older
  indexed format.
- If you drive the `diplomat track` CLI by hand, two model directories need
  literal-list syntax: `-c "[/path/centroid, /path/instance]"`. Space-separated
  paths get joined into one path and frontend verification then fails.

See `DIPLOMAT_STEP2_ACTIONS.md` for the working log, including the upstream
frontend fixes this pipeline depends on and the measurements behind the
tracking settings.
