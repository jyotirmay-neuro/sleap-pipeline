# SLEAP Tracking Pipeline

End-to-end multi-animal pose tracking pipeline. Uses SLEAP for pose estimation, integrated motion detection (derived from Argos), and track stitching.

---

## What This Pipeline Does

Process multi-video experiments with:
- **Motion-based compression** — skip static frames (60-80% reduction)
- **Multi-video orchestration** — parallel processing with GPU coordination
- **Stitched tracks** — identity tracking across chunks
- **Full reconstruction** — map back to original timeline
- **Metrics & plots** — velocity, zones, distances, ethograms
- **Interactive correction** — edit linked identities in DIPLOMAT tweak
- **Per-video + aggregate analysis** — Jupyter notebooks per-video + cross-video

---

## Pipeline Overview

| Step | Module | Purpose |
|------|--------|---------|
| 1 | step01_roi_selection | ROI zones, objects, crop region (napari GUI) |
| 2 | step02_merge_crop | Merge chunks → OCR timestamps → crop |
| 3 | step03_motion_detect | Motion detection → chunk into shortened videos |
| 4 | step04_sleap_inference | SLEAP-NN pose estimation with DIPLOMAT or SLEAP tracking |
| 5 | step05_stitch_merge | Link fragments on the shortened timeline and write track quality |
| 6 | step06_correction | Edit linked tracks with DIPLOMAT tweak or open tracker state in interact mode |
| 7 | step07_expand_metrics | Expand to the original timeline, fill gaps and compute metrics |
| 8 | step08_notebook | Generate the per-video notebook and figures |

---

## Why This Approach

**Traditional workflow problems:**
- Processing each chunk independently → fragment identities at boundaries
- Processing all frames → SLEAP waste on static frames

**This pipeline:**
- Merge first → eliminate boundary fragmentation
- Motion detection → SLEAP only on moving frames (3-5x faster)
- Reconstruct after → restore full timeline

---

## Quick Start

```bash
# 1. Environment (Python 3.11-3.13)
conda create -n sleap-pipeline python=3.11 -y
conda activate sleap-pipeline

# 2. GPU stack
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

# 3. Install the toolkit with inference and ROI GUI support
pip install -e "/path/to/sleap-pipeline[sleap,gui]"

# 4. Verify
sleap-pipeline --check-deps
```

**Create experiment:**
```bash
sleap-pipeline --new /data/my_exp --name my_exp

# Add videos to experiment
sleap-pipeline /data/my_exp --add-video /raw/vid01 --condition ctrl --rep 1
sleap-pipeline /data/my_exp --add-video /raw/vid02 --condition drug --rep 1

# Edit config
sleap-pipeline /data/my_exp --edit-config
# Set diplomat.models to the trained checkpoint directories

# Run all videos
sleap-pipeline /data/my_exp --video all

# Or launch interactive TUI
sleap-pipeline /data/my_exp
```

---

## Project Structure

```
experiment_root/
├── experiment.yaml          # Experiment metadata, video registry
├── config/
│   └── pipeline_config.yaml # Shared config (auto-synced to videos)
├── videos/                  # Per-video output directories
│   ├── vid01__label__cond__rep01/
│   │   ├── pipeline_state.json
│   │   ├── analysis_config.json   # ROI (zones, objects, crop)
│   │   ├── videos/                # merged, cropped, motion chunks
│   │   ├── data/                  # tracks, frame remap, metrics CSVs
│   │   ├── sleap_predictions/     # SLEAP .predictions.slp
│   │   ├── argos_csv/             # Temp CSVs during processing
│   │   └── logs/
│   └── vid02__label__cond__rep02/  # etc
├── aggregate/               # Cross-video metrics + aggregated notebook
└── logs/
    └── dispatcher.log
```

---

## Video Registry

Videos are registered in `experiment.yaml`:

| Field | Description |
|-------|-------------|
| `id` | Unique ID (vid01, vid02...) |
| `dir_name` | Output directory name |
| `label` | User-friendly label |
| `source_dir` | Source video directory path |
| `condition` | Experimental condition |
| `replicate` | Replicate number |
| `added_at` | Timestamp |
| `detected_fps` | Auto-detected FPS (Step 2) |

**Video selection formats:**
- `all` — all videos
- `vid01` — single video
- `vid01,vid02` — explicit list
- `cond=ctrl,rep=1` — filter by condition + replicate

---

## Configuration

`config/pipeline_config.yaml` sections:
- `tracking` — animal count, skeleton nodes, fallback FPS
- `sleap_inference` — model paths, batch size, device, parameters
- `motion_detection` — threshold, kernel size, chunk parameters
- `stitching` — gap tolerance, distance thresholds, heading weight
- `metrics` — thresholds, zone definitions
- `labelled_video` — trail length, node radius, codec

Run `sleap-pipeline --init-config` to create default config.

---

## CLI Reference

```
# Experiment setup
sleap-pipeline --new <path> --name <name>            Create new experiment at <path>
sleap-pipeline <exp> --add-video <src>               Add video to experiment
    --condition <cond> --rep <n> [--label <label>]

# Run pipeline
sleap-pipeline <exp>                                  Interactive TUI (experiment menu)
sleap-pipeline <exp> --video <selection>             Run all steps for selected videos
sleap-pipeline <exp> --video <sel> --step N          Run single step
sleap-pipeline <exp> --video <sel> --from-step N     Start from step N
sleap-pipeline <exp> --video <sel> --to-step N       Run through step N
sleap-pipeline <exp> --video <sel> --force           Re-run even if step complete

# Video selection formats
all                    All videos in experiment
vid01                  Single video by ID
vid01,vid02            Explicit list
cond=ctrl              Filter by condition
cond=ctrl,rep=1        Combined filter (AND)

# Experiment management
sleap-pipeline <exp> --list-videos                   Show registered videos + status
sleap-pipeline <exp> --edit-config                   Edit pipeline_config.yaml
sleap-pipeline <exp> --aggregate                     Build cross-video aggregate metrics
sleap-pipeline <exp> --open-notebook <target>        Open notebook (video ID or "experiment")
sleap-pipeline <exp> --figures <selection>           Re-render the figure set (no re-run)
sleap-pipeline <exp> --figures all --gif             ...and the animated occupancy GIF
sleap-pipeline <exp> --canonical-add-zone <name>     Add zone to canonical list
sleap-pipeline <exp> --canonical-add-object <name>   Add object to canonical list
sleap-pipeline <exp> --list-steps                    Show step status
sleap-pipeline <exp> --list-variables                List metric columns for formulas
sleap-pipeline <exp> --audit-report                  Generate pipeline audit report

# Notebook blocks
sleap-pipeline --list-blocks                         Show personal notebook blocks
sleap-pipeline --list-reference                      Show shipped reference scripts
sleap-pipeline --add-block <name>                    Copy reference script → blocks dir
sleap-pipeline --open-blocks-dir                     Open blocks dir in file explorer

# Global utilities
sleap-pipeline --init-config                         Copy default config to current dir
sleap-pipeline --check-deps                          Check dependency status
sleap-pipeline --build-ext                           Build Cython acceleration
sleap-pipeline --serial                              Disable parallel execution
sleap-pipeline --max-parallel N                      Max parallel workers (default: 2)
sleap-pipeline --version                             Show version
```

---

## Correction and tracking quality

DIPLOMAT is the default tracking backend. Set `diplomat.models` to the trained SLEAP-NN model directories. Use `tracking.anchor_node`, `tracking.body_chain` and `tracking.part_distances` to describe the model geometry. Set `diplomat.dipui_dir` to a local fast disk if tracker state is slow to write.

Run Step 6 at a desktop with wxPython to edit the linked identities. The default `tweak` mode preserves the edited identities through Step 7. The optional `interact` mode uses disk-backed tracker state and can rerun tracking around edits. Step 5 writes `data/track_quality.csv`. Step 7 records per-animal provenance in `data/position_source.npy` using 0 for missing, 1 for tracked, 2 for interpolated and 3 for held.

## Optional analyses

```bash
sleap-pipeline EXP --zone-use
sleap-pipeline EXP --coupling all
sleap-pipeline EXP --coupling all --pyspi fast
sleap-pipeline EXP --tune-linking vid01 --trials 50
```

Zone and object summaries are written to `aggregate/zone_use/`. Coupling reports lagged velocity correlation and trail following by animal pair. Treat these as exploratory measures of association. The optional pyspi measures use speed series with missing values filled. Install the `coupling` extra for pyspi and the `tuning` extra for Optuna. Tuning writes a trial table alongside the video outputs and leaves the settings available for manual review.

Recording-specific workflow scripts are kept locally under the ignored workflow_scripts directory.

## Figures

Step 8 writes a fixed set of figures to `<vid_dir>/plots/`, one figure per
question rather than one file per animal per variant. Regenerate them at any
time with `--figures <selection>`; nothing else needs to re-run.

| Figure | Answers |
|--------|---------|
| `tracking_qc.png` | **Read this first.** Detection coverage over time, gap durations, and frame-to-frame displacement outliers that flag identity swaps. Every other number is conditioned on these. |
| `trajectories/spatial_overview.png` | Where each animal went, coloured by session time. |
| `heatmaps/occupancy.png` | Dwell time per arena bin, on a scale shared by all panels. |
| `heatmaps/occupancy_enrichment.png` | Where each animal dwelt *more than chance* — the thigmotaxis / centre-preference result. |
| `velocity/speed_timeseries.png` | When each animal moved: min/max envelope plus rolling median, with immobility and tracking gaps marked. |
| `velocity/speed_distribution.png` | Whether `freeze_vel_thresh` is set correctly — it should land in the trough between the rest and locomotion peaks. |
| `velocity/bout_dynamics.png` | Immobility and locomotion bout-duration survival curves. Bout durations are heavy-tailed, so a mean is not enough. |
| `time_blocks.png` | Distance, immobility and zone time per 5-minute block — the habituation curve. |
| `cumulative/cumulative.png` | Cumulative distance, immobility and zone time; slope is rate, endpoint is the session total. |
| `ethogram/ethogram.png` | Zone occupancy over time plus the totals it sums to. Distinguishes "outside every zone" from "not tracked". |
| `ethogram/zone_transitions.png` | How the animal moved between zones, not just how long it spent in each. |
| `interanimal/social_overview.png` | Pairwise distance, proximity bouts, proximity time, and trail following. |

Colour is assigned by job, not by taste: animal identity uses a
colour-vision-deficiency-safe categorical palette, magnitude uses a
single-hue sequential ramp, and signed quantities use a diverging ramp with a
neutral midpoint. See `src/sleap_pipeline/palette.py`; if you change
`colours.tracks`, re-validate the ordering.

Distances are in pixels unless `metrics.px_per_mm` is set, in which case every
axis switches to mm and mm/s.

---

## Installation

See [INSTALL.md](INSTALL.md) for detailed setup instructions.

---

## Requirements

- **Python** >= 3.11, < 3.14
- **SLEAP** with GPU support (`sleap-nn`, PyTorch + CUDA) — for Step 4 inference
- **FFmpeg** — bundled via `imageio-ffmpeg`, or install system-wide
- **napari + PyQt5** — for interactive steps 1 and 7

All other dependencies (numpy, scipy, pandas, opencv, h5py, shapely, etc.) are installed automatically with the pipeline.

---

## Attribution

The motion detection module (`src/sleap_pipeline/argos/`) is derived from the [Argos project](https://github.com/subhacom/argos) by **Subhasis Ray** (<ray.subhasis@gmail.com>), licensed under **GPL-3.0**. The following functionality was adapted:

- Frame-difference motion detection algorithm (`check_motion`)
- Motion-gated video shortening with chunk splitting and CSV frame-mapping (`motion_capture`)
- Cython-accelerated versions of the above for ~3-5x speedup
- Breakpoint navigation concepts (jump-to-jump, jump-to-gap, jump-to-new-track) from the Argos review tool

All derived code is marked with attribution headers. The GPL-3.0 license text is included at `src/sleap_pipeline/argos/LICENSE`.

`src/diplomat/` is a **vendored copy** of [DIPLOMAT](https://github.com/TravisWheelerLab/DIPLOMAT) by the **Travis Wheeler Lab**, licensed under **BSD-3-Clause** (license text at `src/diplomat/LICENSE`). It is installed as the top-level `diplomat` package and keeps its own `diplomat` command.

It is vendored rather than depended on because the pipeline needs fixes that are not upstream yet: the in-progress native `sleap-nn` frontend on upstream `develop` did not run, and making it work also required repairing several long-standing bugs in DIPLOMAT's shared numpy helpers. Forked from upstream `db7ce36`; local changes are documented in `src/diplomat/VENDORED.md` along with how to replay them onto a newer upstream. If you have `diplomat-track` installed from PyPI, uninstall it — two copies of the `diplomat` package will otherwise compete on `sys.path`.

---

## License

This project is licensed under **GPL-3.0**. The `src/sleap_pipeline/argos/` directory is derived from Argos and licensed under **GPL-3.0**.

## Additional reference analyses

The reference library includes callable activity, rotarod and anxiety summaries.
Use `--list-reference` to find them and `--add-block NAME` to copy a notebook example.

- `circadian_locomotion.compute_circadian` integrates speed into activity bins and counts rest bouts. A fixed-period cosinor estimate requires two full cycles and six observed bins. Time zero defines the phase reference.
- `rotarod.compute_rotarod` flags sustained detection loss for video review and reports rolling position stability. Supply `position_source` when positions have been filled. Verify fall candidates against the recording.
- `anxiety_composite.compute_anxiety_composite` combines standardized OFT and EPM components. Supply reference means and standard deviations from your chosen cohort for cross-session scores. Within-recording normalization requires multiple animals with variable measurements. Undefined components are omitted and the component count is reported.

See [BACKLOG.md](BACKLOG.md) for remaining validation and analysis work.
