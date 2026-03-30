# SLEAP Tracking Pipeline

An end-to-end pipeline for multi-animal pose tracking, behavioural analysis, and interactive correction. Built on top of [SLEAP](https://sleap.ai) for pose estimation and [Argos](https://github.com/subhacom/argos) for motion detection and manual track review.

## What This Pipeline Does

This pipeline takes raw multi-camera or multi-chunk video recordings of animals (e.g. insects in arena experiments) and produces:

- **Merged, cropped, and motion-shortened videos** from raw chunk recordings
- **Multi-animal pose tracking** via SLEAP neural network inference
- **Stitched, continuous identity tracks** across video chunks with gap interpolation
- **Full-length reconstructed tracking** that maps motion-shortened results back to original video time
- **Comprehensive behavioural metrics**: velocity, immobility, zone occupancy, heading, inter-animal distances, interaction bouts, thigmotaxis, trajectory similarity
- **Publication-quality plots**: trajectories, heatmaps, ethograms, velocity profiles, inter-animal distance matrices
- **Labelled videos** with skeleton overlays and colour-coded identity trails
- **Interactive correction tools** (napari) for fixing track swaps, deletions, and gaps
- **Jupyter notebooks** pre-populated with analysis code for custom exploration

## Why This Pipeline Exists

Typical multi-animal tracking experiments generate **8-10 hours of video** split into 1-minute chunks across multiple recording sessions. Processing each chunk independently through SLEAP and then merging results is slow and error-prone: track identities fragment at every chunk boundary, and SLEAP must process millions of frames regardless of whether any animal is moving.

This pipeline inverts the workflow:

1. **Merge first, track later** -- raw chunks are concatenated and cropped into a single video before any tracking begins, eliminating chunk-boundary identity fragmentation at the source.
2. **Motion detection before SLEAP** -- Argos frame-differencing removes static frames (often 60-80% of an hours-long recording), so SLEAP only processes frames where something actually moves. An 8-hour recording might compress to 2 hours of motion frames.
3. **Reconstruct after tracking** -- the removed frames are filled back in by forward-filling (if nothing moved, the tracked positions are unchanged), restoring the full original timeline for analysis.

This approach reduces SLEAP GPU time by 3-5x while producing more consistent tracks with fewer identity swaps.

## Pipeline Steps

| Step | Name | Description |
|------|------|-------------|
| 1 | **ROI Selection** | Interactive napari GUI to define arena zones, objects, and crop region |
| 2 | **Merge + Crop** | FFmpeg concatenation of raw chunks with spatial cropping |
| 3 | **Motion Detection** | Argos capture removes static frames and splits into manageable chunks |
| 4 | **SLEAP Inference** | Neural network pose estimation on each motion-shortened chunk |
| 5 | **SLEAP to Argos** | Convert predictions to Argos CSV format for manual review |
| 6 | **Stitch + Merge** | Hungarian-algorithm identity matching at chunk boundaries + global stitching |
| 7 | **Reconstruct** | Map shortened tracks back to original video timeline via forward-fill |
| 8 | **Metrics** | Compute behavioural metrics and generate all plots |
| 9 | **Visualization** | Interactive napari viewer for track correction (swap, delete, interpolate) |
| 10 | **Labelled Video** | Render skeleton overlay videos with identity-coloured trails |
| 11 | **Notebook** | Generate a Jupyter notebook pre-loaded with all results |

## Quick Start

```bash
# 1. Install (see INSTALL.md for full environment setup)
pip install -e /path/to/sleap-pipeline

# 2. Copy default config to your working directory
sleap-pipeline --init-config

# 3. Edit pipeline_config.yaml -- set your SLEAP model paths:
#    sleap_inference:
#      centroid_model: /path/to/centroid/model
#      instance_model: /path/to/instance/model

# 4. Run the full pipeline
sleap-pipeline /path/to/main_dir video_folder_name

# Or run specific steps
sleap-pipeline /path/to/main_dir video_folder_name --step 1       # ROI selection only
sleap-pipeline /path/to/main_dir video_folder_name --from-step 4  # Start from SLEAP inference
sleap-pipeline /path/to/main_dir video_folder_name --step 8       # Re-run metrics only
```

## Directory Layout

### Input

```
main_dir/
    video_folder/           # e.g. "20251110"
        13/                 # Numbered subdirectories with chunk recordings
            53.mp4
            54.mp4
        14/
            55.mp4
            56.mp4
```

### Output

```
main_dir/
    video_folder_pipeline/
        pipeline_state.json          # Resume/crash-recovery state
        analysis_config.json         # ROI definitions from Step 1
        config/
            pipeline_config_*.yaml   # Archived config snapshot
        videos/
            merged_cropped.mp4       # Step 2 output
            motion_shortened_000.avi # Step 3 output (per-chunk)
            labelled_shortened.mp4   # Step 10 output
        data/
            frame_remap.json                 # Step 3: frame mapping
            stitched_shortened_tracks.h5     # Step 6: shortened tracks
            full_length_tracks.h5            # Step 7: reconstructed tracks
            metrics_perframe.csv             # Step 8: per-frame metrics
            metrics_rolling.csv              # Step 8: rolling window metrics
            metrics_cumulative.csv           # Step 8: cumulative metrics
            session_summary.csv              # Step 8: session-level summary
            interanimal_metrics.csv          # Step 8: pairwise distances
            zone_transitions.csv             # Step 8: zone entry/exit events
        sleap_predictions/
            chunk_000.predictions.slp        # Step 4: raw SLEAP output
        argos_csv/
            chunk_000_tracks.csv             # Step 5: for Argos review
        plots/
            trajectories/                    # Step 8: trajectory plots
            heatmaps/                        # Step 8: dwell-time heatmaps
            ethogram/                        # Step 8: binary ethograms
            velocity/                        # Step 8: velocity profiles
            interanimal/                     # Step 8: distance matrices
        logs/
            pipeline.log                     # Global log
            step02_ffmpeg.log                # Per-step logs
            chunk_000_sleap.log
        analysis_video_folder.ipynb          # Step 11: Jupyter notebook
```

## CLI Reference

```
sleap-pipeline <main_dir> <video_folder> [OPTIONS]

Positional arguments:
  main_dir              Parent directory containing video folders
  video_folder          Video folder name within main_dir

Options:
  --step N              Run only step N (1-11)
  --from-step N         Start from step N (default: 1)
  --to-step N           Run through step N (default: 11)
  --force               Re-run steps even if already complete
  --config PATH         Path to config file
  --init-config         Copy default config to current directory and exit
  --list-steps          Show pipeline status and exit
  --validate            Check prerequisites without running
  --version             Show version and exit
```

You can also run via:

```bash
python -m sleap_pipeline <main_dir> <video_folder> [OPTIONS]
```

## Configuration

The pipeline is controlled by `pipeline_config.yaml`. Run `sleap-pipeline --init-config` to get a commented default copy. Key sections:

- **`tracking`** -- number of animals, skeleton node names, fallback FPS
- **`sleap_inference`** -- SLEAP model paths, batch size, GPU device, tracking parameters
- **`motion_detection`** -- Argos motion threshold, kernel size, chunk size
- **`metrics`** -- accustomisation period, velocity thresholds, zone interaction parameters
- **`stitching`** -- fragment linking gap tolerance, distance thresholds, heading weight
- **`labelled_video`** -- trail length, node radius, alpha, codec
- **`plot_style`** -- DPI, figure size, fonts, colour maps
- **`colours`** -- hex colour palettes for tracks, zones, and objects

A timestamped copy of the active config is automatically saved into each session's `config/` folder for reproducibility.

## Resume and Crash Recovery

The pipeline tracks step completion in `pipeline_state.json`:

- **Completed steps are skipped** on re-run (use `--force` to override)
- **Crashed steps** (left in "running" state) are automatically detected and marked as "failed" on next launch
- **Failed steps** show the error message; fix the issue and re-run
- **`--list-steps`** shows the current status of all steps

This means you can safely `Ctrl+C` at any point and resume later -- the pipeline picks up where it left off.

## Requirements

- Python >= 3.11, < 3.14
- SLEAP with GPU support (sleap-nn, PyTorch + CUDA)
- Argos (optional, for motion detection in Step 3)
- FFmpeg (bundled via imageio-ffmpeg, or system install)
- napari + PyQt5 (for interactive steps 1 and 9)

See [INSTALL.md](INSTALL.md) for detailed environment setup instructions.

See [PIPELINE_GUIDE.md](PIPELINE_GUIDE.md) for a detailed scientific and implementation explanation of every pipeline step.

## License

MIT
