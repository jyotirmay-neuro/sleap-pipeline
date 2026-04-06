# Installation Guide

This guide walks through setting up a complete environment for the SLEAP Tracking Pipeline. The instructions are written for Windows but apply to Linux/macOS with minor path adjustments.

The pipeline installs into **a single conda environment**. There is no need to create separate environments for different tools — all dependencies are compatible.

---

## Prerequisites

Before you begin, ensure you have:

1. **A CUDA-capable NVIDIA GPU** (required for SLEAP inference at reasonable speed)
2. **NVIDIA drivers** installed and up to date
3. **Conda** (Miniconda or Anaconda) — https://docs.conda.io/en/latest/miniconda.html
4. **Git** — https://git-scm.com/downloads

Verify your GPU is detected:

```bash
nvidia-smi
```

You should see your GPU listed with its driver version and CUDA version. Note the CUDA version — you will need it in Step 2.

---

## Step 1: Create a Conda Environment

```bash
conda create -n sleap-pipeline python=3.11 -y
conda activate sleap-pipeline
```

> **Why Python 3.11?** SLEAP's neural network backend (`sleap-nn`) requires Python >= 3.11. The pipeline also targets 3.11–3.13.

---

## Step 2: Install PyTorch with CUDA

Install PyTorch with GPU support **before** any other packages. This ensures the correct CUDA toolkit is bundled.

```bash
# For CUDA 12.8 (most current systems as of 2025)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

If your system has a different CUDA version, find the right command at https://pytorch.org/get-started/locally/

**Verify** GPU is available:

```bash
python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}, GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"None\"}')"
```

You should see `CUDA: True` and your GPU name.

---

## Step 3: Install SLEAP

SLEAP provides multi-animal pose estimation for Step 4 (neural network inference).

```bash
pip install "sleap[nn]"
```

This installs the `sleap track` CLI command and the `sleap-nn` inference backend.

**Verify:**

```bash
sleap --version
python -c "import sleap_io; print(f'sleap-io: {sleap_io.__version__}')"
```

### SLEAP model paths

You will need the paths to trained centroid and instance models. These are directories produced by SLEAP training, typically:

```
centroid_model/
    training_config.json
    best_model.h5
instance_model/
    training_config.json
    best_model.h5
```

Set these in `pipeline_config.yaml` after installation (Step 6). If you need to train models, use the SLEAP GUI (`sleap-label`) — see the [SLEAP documentation](https://docs.sleap.ai).

---

## Step 4: Install the SLEAP Tracking Pipeline

```bash
# Clone the repository
git clone https://github.com/jyotirmay-neuro/sleap-pipeline.git
cd sleap-pipeline

# Install in editable (development) mode
pip install -e .
```

This installs the `sleap-pipeline` command and all pipeline dependencies:
numpy, scipy, pandas, scikit-learn, opencv-contrib-python-headless, sleap-io, h5py, shapely, napari, magicgui, matplotlib, PyQt5, pytesseract, pyyaml, tqdm, nbformat, dask.

> **Note on motion detection:** The pipeline includes its own motion detection module (derived from [Argos](https://github.com/subhacom/argos)). No separate Argos installation is needed.

### Install Tesseract OCR Engine

Step 2 (Merge + Validate + Crop) uses Tesseract OCR to read embedded timestamps from video frames for integrity validation. The Python wrapper (`pytesseract`) is installed automatically above, but the **Tesseract engine itself** must be installed separately via conda:

```bash
conda install tesseract -c conda-forge -y
```

> **If you skip this:** The pipeline will still work — it gracefully skips timestamp validation and logs a warning. You can always install Tesseract later and re-run Step 2.

**Verify:**

```bash
sleap-pipeline --version
sleap-pipeline --help
```

---

## Step 5: Install Tesseract OCR Engine

Step 2 reads timestamps embedded in video frames to validate video integrity. This requires the Tesseract OCR engine:

```bash
conda install tesseract -c conda-forge -y
```

**Verify:**

```bash
python -c "import pytesseract; print(f'Tesseract: {pytesseract.get_tesseract_version()}')"
```

> **If you skip this:** The pipeline still works — timestamp validation is gracefully skipped with a warning. You can install Tesseract later and re-run Step 2 with `--force`.

---

## Step 6: (Optional) Build Cython Acceleration

The motion detection step can use a Cython-compiled extension for **~3–5× faster processing**. This requires a C compiler and Cython.

Run the interactive build helper:

```bash
sleap-pipeline --build-ext
```

This will:
1. Check whether Cython and a C compiler are available
2. If either is missing, tell you exactly what to install and ask whether to continue without it
3. If both are present, compile the extension in-place
4. Fall back gracefully to pure-Python if the build fails — with your confirmation

**What you need for the build (Windows):**

```bash
# Install Cython
pip install cython

# Install Visual Studio Build Tools (C compiler for Windows)
# Download from: https://visualstudio.microsoft.com/visual-cpp-build-tools/
# During install, select "Desktop development with C++"
```

**What you need for the build (Linux/macOS):**

```bash
pip install cython
# Linux:
sudo apt install gcc  # or equivalent for your distro
# macOS:
xcode-select --install
```

After installing prerequisites, run:

```bash
sleap-pipeline --build-ext
```

> **If you skip this step:** The pipeline works identically with pure-Python motion detection, just slower on long recordings. You can always run `--build-ext` later.

---

## Step 7: Verify the Complete Environment

Use the built-in dependency checker:

```bash
sleap-pipeline --check-deps
```

Expected output:

```
sleap-pipeline v0.0.1 -- Dependency Status

Core packages:
  [OK] numpy: 2.1.0
  [OK] scipy: 1.13.0
  [OK] pandas: 2.2.0
  [OK] opencv: 4.9.0
  [OK] h5py: 3.10.0
  [OK] shapely: 2.0.4
  [OK] matplotlib: 3.8.0

SLEAP:
  [OK] sleap-io: 0.6.5
  [OK] sleap track CLI: available

Motion detection:
  [OK] Cython-accelerated motion detection: available
  (or)
  [--] Cython acceleration: not built (using pure Python)
       Build with: sleap-pipeline --build-ext

Timestamp OCR:
  [OK] pytesseract: 0.3.x
  [OK] Tesseract-OCR engine: 5.x.x

GUI:
  [OK] napari: 0.5.x
  [OK] magicgui: 0.8.x
  [OK] PyQt5: 5.15.x

External tools:
  [OK] FFmpeg: ffmpeg version 6.1 ...
```

If any `[!!]` entries appear, see [Troubleshooting](#troubleshooting) below.

### Verify FFmpeg

FFmpeg is used for video merging and labelled video rendering. It is bundled via `imageio-ffmpeg`:

```bash
python -c "import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())"
```

If this fails, install FFmpeg via conda:

```bash
conda install ffmpeg -c conda-forge -y
```

---

## Step 8: Initial Configuration

Copy the default config to your working directory:

```bash
cd /path/to/your/experiment
sleap-pipeline --init-config
```

This creates `pipeline_config.yaml`. **You must edit it** to set at minimum:

```yaml
sleap_inference:
  centroid_model: "C:/path/to/your/centroid/model"
  instance_model: "C:/path/to/your/instance/model"

tracking:
  max_real_animals: 2    # Number of animals in your experiment
```

All other parameters have sensible defaults. See the comments in `pipeline_config.yaml` for explanations of every option.

---

## Complete Install Summary

For a fresh install from scratch:

```bash
# 1. Create environment
conda create -n sleap-pipeline python=3.11 -y
conda activate sleap-pipeline

# 2. GPU stack
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

# 3. SLEAP (for Step 4 inference)
pip install "sleap[nn]"

# 4. This pipeline (installs all remaining deps automatically)
git clone https://github.com/jyotirmay-neuro/sleap-pipeline.git
cd sleap-pipeline
pip install -e .

# 5. Tesseract OCR engine (for timestamp validation in Step 2)
conda install tesseract -c conda-forge -y

# 6. Optional: Cython acceleration for faster motion detection
pip install cython       # also need a C compiler — see Step 6 above
sleap-pipeline --build-ext

# 7. Verify
sleap-pipeline --check-deps

# 8. Configure
sleap-pipeline --init-config
# edit pipeline_config.yaml
```

---

## Updating

To update the pipeline:

```bash
cd /path/to/sleap-pipeline
git pull
pip install -e .
# Rebuild Cython extension if updated
sleap-pipeline --build-ext
```

To update SLEAP:

```bash
pip install --upgrade "sleap[nn]"
```

---

## Troubleshooting

### `sleap track` not found

```bash
pip install "sleap[nn]"
```

Then verify: `sleap --version`

### `ModuleNotFoundError: No module named 'napari'` or `'magicgui'`

```bash
pip install napari magicgui
```

### `ModuleNotFoundError: No module named 'PyQt5'`

```bash
pip install PyQt5
```

If `PyQt6` or `PySide6` are also installed, they can cause Qt conflicts. Remove them:

```bash
pip uninstall PyQt6 PyQt6-Qt6 PyQt6-sip PySide6 -y
```

### `ImportError: cannot import name 'xxx' from 'cv2'`

Ensure only the headless contrib variant is installed:

```bash
pip uninstall opencv-python opencv-python-headless opencv-contrib-python -y
pip install opencv-contrib-python-headless
```

### `RuntimeError: CUDA out of memory`

Reduce `batch_size` in `pipeline_config.yaml`:

```yaml
sleap_inference:
  batch_size: 2    # Reduce from default of 4
```

### `FileNotFoundError: ffmpeg not found`

```bash
conda install ffmpeg -c conda-forge -y
```

### Timestamp validation skipped / `TesseractNotFoundError`

The Tesseract OCR engine is not installed. Install via conda:

```bash
conda install tesseract -c conda-forge -y
```

Then re-run Step 2: `sleap-pipeline <main_dir> <video_folder> --step 2 --force`

### Motion detection is slow (no Cython)

Run the build helper and follow its prompts:

```bash
sleap-pipeline --build-ext
```

If it reports missing prerequisites, install them and run again.

### Cython build fails on Windows

Ensure Visual Studio Build Tools are installed with the **"Desktop development with C++"** workload:
https://visualstudio.microsoft.com/visual-cpp-build-tools/

Then reopen your terminal (so compiler is on PATH) and run:

```bash
sleap-pipeline --build-ext
```

---

## Uninstalling

```bash
pip uninstall sleap-tracking-pipeline
conda deactivate
conda remove -n sleap-pipeline --all
```
