# Pipeline Guide: Detailed Step-by-Step Explanation

This document explains every pipeline step in depth: what it does, why it does it that way, the algorithms involved, the sub-steps within each step, and the scientific reasoning behind each design decision.

---

## Architectural Overview

### The Core Problem

Multi-animal behavioural experiments typically produce hours of continuous video, often recorded as 1-minute chunks by acquisition hardware (e.g. Basler cameras, microManager). A typical dataset looks like:

- 8-10 hours of recording at 30 fps = **864,000-1,080,000 frames**
- Split into ~500-600 one-minute chunks across numbered subdirectories
- 3-8 animals per arena, each with a 3-node skeleton (head, thorax, abdomen)

The naive approach -- run SLEAP on every chunk independently, then merge -- suffers from two fundamental problems:

1. **Identity fragmentation**: SLEAP assigns arbitrary track IDs within each chunk. Animal "0" in chunk 53 has no relation to animal "0" in chunk 54. Every chunk boundary is a potential identity swap.

2. **Wasted computation**: In many behavioural paradigms (e.g. novel object recognition, open field tests), animals spend significant time stationary. Running neural network inference on frames where nothing moves is pure waste.

### The Pipeline's Solution

This pipeline inverts the traditional workflow:

```
Traditional:  chunk -> SLEAP -> merge -> stitch -> analyse
This pipeline: merge -> crop -> motion-filter -> SLEAP -> stitch -> reconstruct -> analyse
```

By merging before tracking, we eliminate chunk-boundary identity breaks at the source. By filtering out static frames before SLEAP, we reduce GPU time by 60-80%. By reconstructing the full timeline after tracking, we preserve the original temporal structure for analysis.

---

## Step 1: ROI Selection

**Module**: `steps/step01_roi_selection.py`

### Purpose

Before any automated processing begins, the user defines three types of spatial regions on a reference video frame:

1. **Zones** (polygons) -- regions of interest for occupancy analysis (e.g. "centre zone", "periphery", "near object", "far wall")
2. **Objects** (ellipses) -- physical objects in the arena (e.g. novel objects, food sources, shelter)
3. **Crop region** (rectangle) -- the area to keep in all subsequent processing

### Sub-steps

1. **Read the first frame** of the first video chunk using OpenCV. Extract the video FPS from metadata (fall back to 30.0 if unavailable or invalid).

2. **Launch napari** with the frame as a background image and three empty shapes layers:
   - "Zones" layer (blue, polygon mode)
   - "Objects" layer (red, ellipse mode)
   - "Crop Region" layer (green, rectangle mode)

3. **User interaction**: The user draws shapes on the appropriate layers. For zones and objects, they are prompted to name each shape after closing napari (via terminal input).

4. **Extract crop region**: The crop rectangle's four corners are converted to `(x0, y0, x1, y1)` bounding box coordinates, clamped to image dimensions.

5. **Save** all data to `analysis_config.json`:
   ```json
   {
     "fps": 30.0,
     "zones": [{"name": "centre", "coordinates": [[r,c], ...]}],
     "objects": [{"name": "novel_object", "coordinates": [[r,c], ...]}],
     "crop_region": {"x0": 100, "y0": 50, "x1": 1820, "y1": 1030},
     "image_width": 1920,
     "image_height": 1080
   }
   ```

### Why Napari?

Napari is a Python-native multi-dimensional image viewer with built-in shapes editing. It provides a familiar, interactive drawing interface without requiring a separate application. Its shapes layers natively support polygons, rectangles, and ellipses with sub-pixel precision.

### Why a Crop Region?

Arena experiments often have substantial dead space around the arena (camera mounting hardware, arena walls, labels). Cropping before downstream processing:
- Reduces video file size (less data for FFmpeg to process)
- Reduces SLEAP inference area (fewer false positives from background)
- Removes irrelevant pixels from heatmaps and trajectory plots

### Coordinate Convention

Napari uses **(row, column)** ordering internally, which corresponds to **(y, x)** in image coordinates. The crop region conversion extracts min/max of rows and columns separately, then maps to the `(x0, y0, x1, y1)` convention used by FFmpeg's `crop` filter and OpenCV array slicing.

---

## Step 2: Merge + Crop

**Module**: `steps/step02_merge_crop.py`

### Purpose

Concatenate all raw video chunks into a single continuous video and apply the crop region from Step 1 in a single FFmpeg pass.

### Sub-steps

1. **Discover video chunks**: Scan the video folder for numbered subdirectories (e.g. `13/`, `14/`), collect all `.mp4` files within each, sort naturally (so "2" comes before "10"). This handles the typical acquisition layout where chunks are numbered sequentially across subdirectories.

2. **Write FFmpeg concat list**: Create a text file listing all video paths in order:
   ```
   file '/path/to/13/53.mp4'
   file '/path/to/13/54.mp4'
   file '/path/to/14/55.mp4'
   ```

3. **Execute FFmpeg** in a single command:
   ```
   ffmpeg -f concat -safe 0 -i concat_list.txt
          -vf "crop=W:H:X:Y"
          -c:v libx264 -crf 18 -preset fast
          -an -y merged_cropped.mp4
   ```

   Key flags:
   - `-f concat`: concatenation demuxer (handles heterogeneous codecs)
   - `-vf "crop=W:H:X:Y"`: spatial crop to the ROI region
   - `-c:v libx264 -crf 18`: H.264 encoding at high quality (CRF 18 is visually lossless)
   - `-an`: strip audio (not needed for tracking, saves space)

4. **Validate**: Compare the output frame count against the sum of input frame counts. Accept if the ratio is >= 90% (small discrepancies are normal due to codec differences and rounding).

### Why a Single FFmpeg Pass?

Merging and cropping in one pass avoids writing an intermediate full-resolution merged video to disk. For an 8-hour recording at 1080p, this saves ~50-100 GB of temporary disk space and halves the I/O time.

### Why Libx264 Instead of Stream Copy?

Stream copy (`-c:v copy`) is faster but fails when:
- Input chunks have different codecs, frame rates, or pixel formats
- A spatial crop filter is applied (filters require decode + re-encode)

Since we always crop, we always re-encode. CRF 18 with H.264 provides a good quality-size tradeoff.

### Resume Logic

If `merged_cropped.mp4` already exists and is larger than `min_size_bytes` (default 1 MB), the step is skipped entirely.

---

## Step 3: Motion Detection

**Module**: `steps/step03_motion_detect.py`
**Core class**: `frame_remap.py` (FrameRemap)

### Purpose

Use frame-differencing motion detection to identify which frames contain animal movement, discard static frames, and produce a shortened video containing only motion frames. This is the key efficiency gain of the pipeline.

### Sub-steps

1. **Call argos capture** as a subprocess:
   ```
   python -m argos.capture
       -i merged_cropped.mp4
       -o motion_shortened.avi
       --motion_based
       --roi 0
       --max_frames 50000
       --kernel_width 21
       --threshold 10
       --min_area 100
       --interactive 0
   ```

2. **Argos internally performs**:
   - **Frame differencing**: For each pair of consecutive frames, compute the absolute pixel-wise difference
   - **Gaussian blur**: Smooth the difference image with a kernel of size `kernel_width` to suppress noise
   - **Thresholding**: Binarise pixels above `threshold` intensity
   - **Morphological operations**: Clean up the binary mask (erosion + dilation)
   - **Contour detection**: Find connected components in the binary mask
   - **Area filtering**: Keep only contours with area >= `min_area` pixels
   - **Motion decision**: If any contour survives filtering, the frame contains motion and is kept; otherwise, it is discarded
   - **Chunking**: When `max_frames` frames have been written to the current output file, start a new chunk file

3. **Argos produces** for each chunk:
   - A video file: `motion_shortened_000.avi`, `motion_shortened_001.avi`, ...
   - A CSV file: `motion_shortened_000.avi.csv`, etc.

   Each CSV has columns `inframe, outframe, timestamp`:
   - `inframe`: the frame index in the **original** (merged_cropped) video
   - `outframe`: the frame index in the **shortened** chunk video
   - `timestamp`: the time in the original video

4. **Build FrameRemap**: Parse all CSV files to construct a bidirectional mapping:
   - Forward: `(chunk_id, chunk_frame) -> original_frame`
   - Reverse: `original_frame -> (chunk_id, chunk_frame)`
   - Flat: `flat_shortened_index -> original_frame`

   Save as `data/frame_remap.json` for use in Step 7.

### Why 50,000 Frames Per Chunk?

SLEAP loads entire videos into memory for inference. At 1920x1080 RGB, a single frame is ~6 MB uncompressed. 50,000 frames would require ~300 GB uncompressed -- but SLEAP streams frames from disk via OpenCV, so the actual memory footprint is bounded by `batch_size` frames. The 50k limit is primarily to keep `.slp` output files manageable (sleap-io performance degrades with very large label sets) and to provide natural resume points if SLEAP crashes.

### Why Frame Differencing (Not Optical Flow)?

Frame differencing is simple, fast (no GPU needed), and has zero false negatives for our use case. If any animal moves even slightly, the pixel difference will exceed the threshold. Optical flow would be more accurate for estimating *how much* movement occurred, but we only need a binary decision (any motion or no motion), making frame differencing the better choice.

### Parameters and Their Effects

| Parameter | Effect of increasing | Effect of decreasing |
|-----------|---------------------|---------------------|
| `kernel_width` | More smoothing, fewer noise-triggered "motion" frames | Less smoothing, more sensitive to noise |
| `threshold` | Fewer frames kept (only large movements) | More frames kept (subtle movements detected) |
| `min_area` | Only large animals trigger motion | Small movements detected (but more false positives) |

For insect experiments (small animals, low contrast), start with low threshold (10) and min_area (100). For rodent experiments (large animals, high contrast), you can use higher values.

### Fallback Mode

If Argos is not installed, the pipeline creates an **identity remap** -- every frame maps to itself, no frames are removed. SLEAP processes the entire merged video. This is slower but functionally correct.

---

## Step 4: SLEAP Inference

**Module**: `steps/step04_sleap_inference.py`

### Purpose

Run SLEAP's neural network pose estimation on each motion-shortened video chunk, producing `.predictions.slp` files with per-frame, per-animal keypoint coordinates and track assignments.

### Sub-steps

1. **Validate model paths**: Check that centroid and instance model directories exist on disk.

2. **For each chunk video**, build the `sleap track` CLI command with all configured parameters:

   ```
   sleap track
       -i motion_shortened_000.avi
       -m /path/to/centroid_model
       -m /path/to/instance_model
       --ensure_grayscale
       --batch_size 4
       --device cuda:0
       --peak_threshold 0.35
       -n 8
       -t --use_flow
       --candidates_method fixed_window
       --tracking_window_size 20
       --track_matching_method hungarian
       --features centroids
       --scoring_method euclidean_dist
       --scoring_reduction mean
       --of_window_size 13 --of_max_levels 3 --of_img_scale 0.75
       --min_new_track_points 1 --min_match_points 1 --min_instance_peaks 1
       --filter_overlapping --filter_overlapping_method iou
       --filter_overlapping_threshold 0.75
       --filter_min_mean_node_score 0.1
       --filter_min_instance_score 0.1
       -o chunk_000.predictions.slp
   ```

3. **Execute sequentially** (one chunk at a time to avoid GPU memory contention).

4. **Resume logic**: If the output `.slp` file already exists and is non-empty, skip that chunk.

### SLEAP's Two-Stage Architecture

SLEAP uses a **top-down** approach with two neural networks:

1. **Centroid model**: Scans the entire frame and predicts the location of each animal's centre point. This is fast because it produces a single heatmap, but it doesn't know the pose.

2. **Instance model**: For each detected centroid, crops a local region and predicts all keypoint positions (head, thorax, abdomen, etc.). This is more expensive but only runs on the cropped regions.

The `-m` flag is specified twice -- once for each model.

### Tracking Parameters Explained

**Candidate method: `fixed_window`**

After pose estimation, SLEAP must link detections across frames into continuous tracks (identities). The `fixed_window` method looks at all instances from the last N frames and matches them to current detections. This is simpler and more robust than `local_queues` (which maintains per-track history but has known crash bugs with dormant tracks).

**Matching method: `hungarian`**

The Hungarian algorithm (Kuhn-Munkres) finds the globally optimal assignment between past tracks and current detections by minimising total cost. This is critical when animals are close together -- a greedy matcher could assign the wrong identity to one animal, cascading errors to all others. The trade-off is that Hungarian matching crashes if the cost matrix is infeasible (e.g. zero valid instances in a frame).

**Features: `centroids`**

For small skeletons (3 nodes), using the centroid (geometric centre) as the matching feature is more robust than using individual keypoints. With only 3 nodes, a single mislocalised keypoint can dominate the distance metric; the centroid averages out this noise.

**Scoring: `euclidean_dist` with `mean` reduction**

Euclidean distance in pixel space is the natural metric for spatial matching. The `mean` reduction averages distances across all candidates in the tracking window, providing a stable estimate. Do NOT use `robust_quantile` with Euclidean distance -- it's designed for normalised scores (0-1) and produces unreliable results with unbounded pixel distances.

**Optical flow (`--use_flow`)**

Optical flow estimates pixel-level motion between consecutive frames. SLEAP uses this to *predict* where each track should appear in the next frame, then adjusts the matching candidates accordingly. This bridges short detection gaps (e.g. when an animal is briefly missed by the pose model) by shifting the last known position in the direction of pixel motion. Parameters:
- `of_window_size=13`: local patch size for flow estimation (should be smaller than animal body)
- `of_max_levels=3`: image pyramid levels (higher = captures larger motions)
- `of_img_scale=0.75`: downscale factor for efficiency

**Quality gates**

The `min_*_points` and `filter_*` parameters control the trade-off between false positives (ghost detections) and false negatives (missed real animals):
- Setting these too high causes real animals to be filtered out, creating track breaks
- Setting these too low allows background noise to spawn ghost tracks
- The configured values (threshold 0.1, min 1 point) are deliberately permissive -- it's better to have extra detections that get filtered in stitching than to lose real animals

---

## Step 5: SLEAP to Argos CSV

**Module**: `steps/step05_sleap_to_argos.py`

### Purpose

Convert SLEAP prediction files into Argos-compatible CSV format so the user can load them into the Argos review tool for manual track correction. This step bridges the SLEAP and Argos ecosystems.

### Sub-steps

1. **Load each `.slp` file** using `sleap_io.load_slp()`.

2. **Find the thorax node index** in the skeleton by name (falls back to index 1 if "thorax" not found).

3. **Extract thorax coordinates**: For each frame and each detected instance, read the thorax (x, y) coordinates. Store as a `(n_frames, n_individuals, 2)` array with NaN for missing detections.

4. **Convert to Argos CSV format**: Argos expects bounding boxes, not keypoints. We create a synthetic bounding box centred on the thorax:
   ```
   frame, trackid, x, y, w, h
   ```
   Where `x, y` is the top-left corner (thorax position minus half the box size), and `w, h` are fixed at 20 pixels.

5. **Maintain global frame counter**: Frame indices are cumulative across chunks so that the CSV represents the full shortened video timeline.

### Why Only the Thorax?

Argos tracks objects as bounding boxes with a single centroid. It doesn't understand multi-node skeletons. The thorax is the most stable keypoint for insects (less head bobbing than the head node, less occlusion than the abdomen). By providing thorax-centred bounding boxes, Argos can display and correct the tracks in its review GUI, even though the underlying data has richer pose information.

### Box Size of 20 Pixels

The 20-pixel box is arbitrary but chosen to be:
- Large enough to be visible in the Argos review tool
- Small enough to not overlap between nearby animals
- Irrelevant to the actual tracking (Argos uses centroid, not box edges)

---

## Step 6: Stitch + Merge

**Module**: `steps/step06_stitch_merge.py`
**Core classes**: `stitcher.py` (ChunkMerger, GlobalStitcher)

### Purpose

Merge the per-chunk SLEAP predictions into a single continuous track array with consistent animal identities across all chunks. This involves three phases: chunk merging with ID harmonisation, global fragment stitching, and gap interpolation.

### Phase 1: Chunk Merging (ChunkMerger)

**Problem**: Each chunk's `.slp` file assigns track IDs independently. Animal "0" in chunk 0 might be animal "3" in chunk 1.

**Solution**: At each chunk boundary, use the **Hungarian algorithm** to match track IDs based on spatial proximity.

#### Sub-steps

1. **Load all chunks** into numpy arrays using `load_slp_to_array()`. Each array has shape `(frames, tracks, nodes, 2)`. Align node names to a canonical set (handles cases where different chunks have different skeleton definitions).

2. **Pad track dimension** to `max_real_animals` (e.g. 6) so all chunks have the same shape.

3. **For each consecutive pair of chunks**:
   a. Compute the **median position** of each track over the last 10 frames of the previous chunk and the first 10 frames of the current chunk. Using a window (not a single frame) makes the matching robust to momentary detection failures.

   b. Extract **thorax positions** for all tracks in both windows.

   c. Build a **cost matrix** where `cost[i, j]` = Euclidean distance between track `i` in the previous chunk and track `j` in the current chunk. Only consider tracks that have at least one valid detection in the window.

   d. Solve the **linear assignment problem** (Hungarian algorithm) to find the minimum-cost one-to-one matching.

   e. **Reject matches** where the distance exceeds `max_link_dist` (default 80 px). These are likely different animals that happened to be assigned similar spatial positions.

   f. **Reorder** the current chunk's tracks to match the previous chunk's ID assignment. Unmatched tracks are assigned to free slots.

4. **Concatenate** all reordered chunks along the frame axis.

### Phase 2: Global Fragment Stitching (GlobalStitcher)

**Problem**: Even after chunk merging, the track array may have fragmented identities -- an animal that was lost for several frames gets assigned a new track ID when it reappears, creating two fragments that should be one continuous track.

**Solution**: Treat each continuous segment of valid detections as a "fragment" and find the globally optimal assignment of fragments to animal identities using a min-cost bipartite matching.

#### Sub-steps

1. **Extract fragments**: For each track slot, find all contiguous runs of valid (non-NaN) detections. Record:
   - Start and end frame
   - Start and end position (median over a 5-frame window)
   - Start and end heading direction (head-to-thorax vector, averaged)
   - Total number of valid frames

2. **Check if stitching is needed**: If no pairs of fragments have a gap <= `max_stitch_gap`, and the number of tracks is already <= `max_real_animals`, skip stitching.

3. **Build an augmented cost matrix** of size `2N x 2N` (where N = number of fragments):
   ```
   [ Link costs    | Death costs  ]
   [ Birth costs   | Transpose    ]
   ```

   - **Link cost** `C[i,j]`: Cost of assigning fragment `j` as the continuation of fragment `i`. Computed as:
     ```
     cost = spatial_distance + heading_weight * heading_penalty
     ```
     Where:
     - `spatial_distance` = Euclidean distance between `i`'s end position and `j`'s start position
     - `heading_penalty` = `(1 - dot(heading_i, heading_j)) / 2`, ranging from 0 (same direction) to 1 (opposite direction)
     - Set to infinity if: gap > `max_stitch_gap`, distance > `stitch_dist_thresh`, fragments overlap temporally, or positions contain NaN

   - **Death/Birth costs**: Diagonal matrix with value `no_link_cost` (penalty for leaving a fragment unlinked). This prevents the algorithm from forcing bad matches.

4. **Solve** the augmented assignment problem with the Hungarian algorithm. Matches where the cost exceeds `LARGE/2` (the infinity placeholder) are rejected.

5. **Follow chains**: Starting from fragments that are never targets of a link (roots), follow the link chain to build merged tracks. Copy data from each fragment into the merged track at the appropriate frame positions.

6. **Select top K**: Sort merged tracks by total frame count (descending), keep the top `max_real_animals` tracks. This naturally drops ghost tracks (which tend to be short) and keeps the real animals.

### Phase 3: Gap Interpolation

**Problem**: After stitching, tracks may have short interior NaN gaps (e.g. 5-10 frames where the animal was briefly missed).

**Solution**: Linear interpolation for gaps up to `max_interp_frames` (default 25 frames).

#### Sub-steps

1. For each track, node, and coordinate dimension independently:
2. Find all NaN segments
3. For segments with length <= `max_interp_frames` that are **interior** (not at the start or end of the track):
4. Fit a linear interpolant between the last valid point before the gap and the first valid point after
5. Fill the gap with interpolated values

**Why linear?** Cubic or spline interpolation would be smoother but can overshoot, producing positions outside the arena. For short gaps (< 1 second at 30 fps), linear interpolation is indistinguishable from true motion in most behavioural analyses.

**Why only interior gaps?** Leading and trailing NaN regions indicate that the animal was not detected at the start or end of the recording. Interpolating these would fabricate data with no basis.

### Output

The stitched array is saved as `stitched_shortened_tracks.h5` with shape `(n_shortened_frames, max_real_animals, n_nodes, 2)`.

---

## Step 7: Reconstruct Full-Length Tracking

**Module**: `steps/step07_reconstruct.py`
**Core class**: `frame_remap.py` (FrameRemap)

### Purpose

Map the motion-shortened tracking data back to the original video timeline. Frames that were removed by motion detection (because nothing moved) are filled with the last known position -- since no motion was detected, the animals' positions haven't changed.

### Sub-steps

1. **Allocate** a full-length array of shape `(total_original_frames, n_tracks, n_nodes, 2)`, initialised to NaN. For a 10-hour recording at 30 fps, this is ~1,080,000 frames. Memory: ~1M frames x 6 tracks x 3 nodes x 2 coords x 8 bytes = **~288 MB** (manageable).

2. **Place shortened data**: Using the FrameRemap, copy each shortened frame's data to the correct position in the full-length array:
   ```python
   for i, orig_idx in enumerate(kept_frames):
       full_tracks[orig_idx] = shortened_tracks[i]
   ```

3. **Forward-fill**: Scan through the full-length array. For any frame that is entirely NaN (was removed by motion detection), copy the previous frame's data:
   ```python
   for f in range(1, total_frames):
       if all_nan(full_tracks[f]):
           full_tracks[f] = full_tracks[f - 1]
   ```

### Why Forward-Fill (Not Interpolation)?

Forward-fill is the semantically correct operation for motion-removed frames. The motion detector determined that *nothing moved* in these frames. Therefore, the tracked positions should be identical to the last frame where motion was detected. Interpolation would imply a gradual position change, which contradicts the motion detector's evidence.

### Edge Cases

- **First frames are NaN**: If motion detection removes the very first frames (before any animal moves), those frames remain NaN. This is correct -- we have no position information.
- **Identity remap**: If Step 3 was skipped (Argos not installed), the FrameRemap is an identity mapping and Step 7 simply passes the shortened tracks through unchanged.

### Output

Saved as `full_length_tracks.h5` with the complete original timeline.

---

## Step 8: Metrics Calculation

**Module**: `steps/step08_metrics.py`
**Core class**: `metrics.py` (MetricsCalculator), `plots.py` (PlotGenerator)

### Purpose

Compute a comprehensive set of behavioural metrics from the full-length reconstructed tracks and generate publication-quality plots.

### Accustomisation Period

Many behavioural paradigms include an initial period where the animal acclimates to the arena. This period is excluded from all metric calculations (but retained in the raw HDF5 data). Configurable via `metrics.accustomisation_sec` (default: 1800 seconds = 30 minutes).

### Metric Categories

#### 1. Per-Frame Metrics (`_perframe`)

Computed for every frame and every track:

- **Velocity** (`vel_trackN`): Euclidean distance between consecutive thorax positions, in px/frame. Converted to px/s by multiplying by FPS.

- **Immobility** (`immobile_trackN`): Boolean flag -- True if velocity < `freeze_vel_thresh` (default 10 px/s). This identifies frames where the animal is essentially stationary (freezing behaviour, resting, etc.).

- **Heading angle** (`heading_trackN`): Angle in degrees of the head-to-thorax vector, measured counter-clockwise from the positive x-axis. Only computed when head and thorax are separated by at least `heading_dist_thresh` pixels (to avoid noisy angles when the animal is still).

- **Zone occupancy** (`zone_<name>_trackN`): Boolean flag per zone per track -- True if the thorax position falls inside the zone polygon. Uses Shapely's `prepared` geometry for fast point-in-polygon queries (O(1) per query after preparation, vs O(n) for naive polygon containment).

- **Zone boundary** (`boundary_<name>_trackN`): Boolean flag -- True if the thorax is within the annular boundary region (the zone polygon minus an inner buffer of `zone_boundary_width_px`). This captures thigmotaxis -- the tendency to stay near walls.

- **Object interaction** (`interact_<name>_trackN`): Boolean flag -- True if:
  - The thorax is *inside* the object polygon (regardless of heading), OR
  - The thorax is within `interaction_vicinity_px` of the object boundary AND the animal is facing the object (heading vector points within `orientation_angle/2` degrees of the animal-to-object direction)

  This two-criteria approach captures both direct contact and approach behaviour.

- **Time columns**: `frame`, `time_sec`, `time_min` for temporal reference.

#### 2. Inter-Animal Metrics (`_interanimal`)

Computed for every pair of tracks at every frame:

- **Pairwise distance** (`dist_T0_T1`): Euclidean distance between thorax positions of tracks 0 and 1. NaN if either track is missing.

- **Proximity flag** (`proximity_T0_T1`): Boolean -- True if pairwise distance < `interaction_vicinity_px`. This identifies frames where two animals are close enough to potentially interact.

#### 3. Rolling Window Metrics (`_rolling`)

Aggregated over a sliding window of `bin_size_min` minutes:

- **Mean velocity** per track
- **Immobility fraction** per track (fraction of frames where the animal was immobile)
- **Zone occupancy fraction** per track per zone
- **Mean pairwise distance** per pair

These metrics smooth out frame-to-frame noise and reveal temporal trends (e.g. decreasing activity over time, habituation effects).

#### 4. Cumulative Metrics (`_cumulative`)

Running totals from the start of the recording:

- **Cumulative distance** per track (total path length in pixels)
- **Cumulative immobility time** per track (in seconds)
- **Cumulative zone occupancy** per track per zone (fraction of elapsed time)

#### 5. Session Summary (`_summary`)

Single-row-per-track summary statistics:

- Total distance travelled (px)
- Mean velocity (px/s)
- Immobility fraction, bout count, mean bout duration, max bout duration
- Per-zone: total time (seconds), occupancy fraction
- Per-object: total interaction time, interaction bout count
- Starting zone (which zone the animal was in at the end of the accustomisation period)

#### 6. Zone Transitions (`_zone_transitions`)

Records each event where an animal enters or exits a zone:

- Frame, time, track ID, zone name, direction (enter/exit)

### Bout Analysis

A "bout" is a continuous period where a binary condition is True (e.g. consecutive immobile frames). The `bout_stats()` function computes:
- **Count**: Number of bouts
- **Mean duration**: Average bout length in frames
- **Max duration**: Longest bout in frames

This is used for immobility bouts, interaction bouts, and zone occupancy bouts.

### Trajectory Similarity

For each pair of tracks, two similarity measures are computed:

1. **Discrete Frechet distance**: A global measure of how similar two trajectories are in shape, invariant to speed. The Frechet distance is the minimum "leash length" needed for two agents walking along their respective paths to stay connected. Computed on downsampled (every Nth frame) trajectories for efficiency. Lower = more similar.

2. **Sliding window trail overlap**: Within a rolling window, compute what fraction of one track's positions fall within `trail_spatial_kernel_px` pixels of the other track's positions. This captures *local* co-occurrence -- two animals in the same region at the same time -- and is more behaviourally meaningful than the global Frechet distance.

### Plot Generation (PlotGenerator)

All plots are generated using matplotlib with consistent styling from `plot_style` config. Plot types:

| Plot | Description |
|------|-------------|
| **Trajectory** | Per-track and all-tracks spatial trajectory on arena background |
| **Gradient trajectory** | Trajectory coloured by time (viridis colormap) showing temporal progression |
| **Overlay trajectory** | Trajectory overlaid on the arena reference frame |
| **Gradient overlay** | Time-gradient trajectory on arena background |
| **Heatmap** | 2D histogram of thorax positions (dwell-time heatmap) |
| **Temporal scatter** | All positions as scatter points, coloured by time |
| **Ethogram** | Binary strip plot showing immobility, zone occupancy, and interactions over time |
| **Velocity profiles** | Velocity time series and distribution per track |
| **Proximity raster** | Binary raster showing when each pair is within proximity threshold |
| **Distance heatmap** | Per-pair distance over time as a coloured heatmap |
| **Group distances** | Mean inter-animal distance over time |
| **Trail similarity** | Pairwise trajectory similarity matrix |

### Output

- 6 CSV files in `data/`
- All plots in `plots/` subdirectories
- Optional animated heatmap GIF

---

## Step 9: Interactive Visualization

**Module**: `steps/step09_visualization.py`

### Purpose

Provide an interactive napari-based viewer for reviewing and correcting track assignments. Operates on the **shortened** video data (not full-length) to keep memory manageable.

### Features

1. **Video layer**: The motion-shortened video is loaded lazily using dask arrays. Only frames in the current viewport are decoded from disk, enabling scrubbing through 50,000+ frame videos without loading them into RAM.

2. **Points layers**: One layer per track, colour-coded by identity. Each keypoint from each track is displayed as a point at `(frame, y, x)` coordinates so that napari's time slider scrubs through frames naturally.

3. **Correction widgets** (via magicgui dock widgets):
   - **Swap Tracks**: Select two track IDs and a frame range. All data for track A and track B within that range are exchanged. This fixes the most common tracking error -- identity swaps where two animals' labels get exchanged.
   - **Delete Track Range**: Select a track and frame range. All data in that range is set to NaN. This removes ghost tracks or spurious detections.

4. **Backup**: Before saving corrections, the original `stitched_shortened_tracks.h5` is copied to `stitched_shortened_tracks_backup.h5`.

### Why Shortened Video (Not Full-Length)?

The shortened video contains only frames with motion, which are the only frames where tracking errors can occur. Reviewing 100,000 motion frames is feasible; reviewing 1,000,000 total frames (including hours of static video) is not. Corrections made to the shortened tracks propagate automatically through Step 7 reconstruction.

---

## Step 10: Labelled Video Generation

**Module**: `steps/step10_labelled_video.py`
**Core class**: `video_renderer.py` (LabelledVideoRenderer)

### Purpose

Render the tracked skeleton overlays onto the video for visual verification and presentation.

### Rendering Approach

1. **FFmpeg pipe**: Frames are written to FFmpeg's stdin as raw BGR24 bytes. FFmpeg encodes them to H.264 on the fly. This avoids OpenCV's `mp4v` codec issues (which produce oversized files and have compatibility problems).

2. **Single overlay buffer**: Instead of blending a separate overlay for each trail segment (which would require multiple alpha-blending operations per frame), all skeleton edges, keypoint dots, and trail lines are drawn onto a single overlay image, then blended once onto the video frame. This is O(1) blending operations per frame regardless of trail length or track count.

3. **Fading trails**: The most recent `trail_length_frames` thorax positions are drawn as polylines with linearly decreasing brightness (from `trail_alpha_max` to `trail_alpha_min`). The trail is divided into 8 segments with different brightness levels, approximating a smooth fade without requiring per-point alpha blending.

4. **H.264 output**: `libx264` with CRF 18 and `yuv420p` pixel format for maximum compatibility. Dimensions are rounded to even numbers (H.264 requirement).

### Two Output Modes

- **Shortened labelled video** (always generated): Overlays on the motion-shortened video using shortened tracks. Fast to generate; useful for reviewing tracking quality.
- **Full-length labelled video** (optional, gated by `pipeline.generate_full_length_video`): Overlays on the original merged video using reconstructed tracks. Very slow for long recordings (hours of rendering) but produces the complete video for presentations.

---

## Step 11: Jupyter Notebook Generation

**Module**: `steps/step11_notebook.py`

### Purpose

Generate a pre-populated Jupyter notebook that loads all pipeline outputs and provides template analysis cells, so the user can immediately start exploring their data interactively.

### Generated Sections

1. **Imports and data loading**: Loads the HDF5 tracks, all CSV metrics files, and prints shapes/metadata.

2. **Trajectory visualization**: Plots all trajectories overlaid and a track-presence-over-time chart.

3. **Velocity distributions**: Histogram of velocities per track.

4. **Zone occupancy**: Bar chart of mean occupancy fractions per zone.

5. **Inter-animal distances**: Time series of pairwise distances.

6. **Session summary**: Displays the summary DataFrame.

7. **Custom exploration**: Empty cells for user analysis.

### Why Programmatic Generation (Not a Template)?

A static template notebook wouldn't know the correct file paths, number of tracks, zone names, or output directory. By generating the notebook programmatically with `nbformat`, all paths and parameters are hard-coded to the specific session, so every cell runs without modification.

---

## Pipeline Orchestrator (CLI)

**Module**: `cli.py`

### State Machine

Each step transitions through states: `pending -> running -> complete | failed | skipped`.

- **`pending`**: Not yet attempted
- **`running`**: Currently executing (if the process crashes, this state is detected on next launch and automatically moved to `failed`)
- **`complete`**: Successfully finished; will be skipped on re-run unless `--force` is used
- **`failed`**: Encountered an error; error message is stored
- **`skipped`**: Deliberately skipped (e.g. motion detection without Argos)

### Crash Recovery

When the pipeline starts, it checks for any steps left in `running` state. These indicate a crash or forced termination. They are automatically marked as `failed` with the message "Interrupted (crash or forced exit)". The user can then re-run from that step.

### Context Passing

Steps communicate through a `_PipelineContext` object that holds shared state (tracks, node names, video paths, config, etc.). Each step populates the fields it produces and reads the fields it needs. If a step is run in isolation (e.g. `--step 8`), the context lazily loads required data from disk (HDF5 files, frame remap JSON, etc.).

### Prerequisite Validation

Before running a step, the orchestrator checks that all previous steps are complete or skipped. Missing prerequisites are reported with specific step names, so the user knows exactly what to run first.

---

## Data Formats

### HDF5 Track Files

Both `stitched_shortened_tracks.h5` and `full_length_tracks.h5` contain:

| Dataset/Attribute | Type | Description |
|------------------|------|-------------|
| `tracks` | float64 array `(F, T, N, 2)` | Keypoint coordinates (x, y) in pixels |
| `node_names` | string array | Skeleton node names |
| `fps` | float | Video frame rate |
| `vid_id` | string | Session identifier |
| `n_tracks` | int | Number of track slots |
| `n_frames` | int | Number of frames |
| `n_nodes` | int | Number of skeleton nodes |
| `crop_x0/y0/x1/y1` | int | Crop region bounds |
| `no_crop` | bool | Whether cropping is disabled |
| `frame_map/*` | arrays | Per-frame source video mapping (if applicable) |

Coordinates are always in **original image pixels** (before any display-time cropping). This ensures that HDF5 files are self-contained and can be analysed without the crop parameters.

### Frame Remap JSON

```json
{
  "total_original_frames": 1080000,
  "is_identity": false,
  "chunk_csv_paths": ["motion_shortened_000.avi.csv", ...],
  "chunk_offsets": [0, 50000, 100000],
  "chunk_lengths": [50000, 50000, 23456],
  "flat_short_to_orig": [0, 1, 5, 6, 7, 12, ...]
}
```

The `flat_short_to_orig` array is the core mapping: element `i` gives the original frame index that shortened frame `i` corresponds to. This is sufficient to reconstruct the full timeline.
