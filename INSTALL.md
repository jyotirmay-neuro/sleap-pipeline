# Installation Guide

This guide walks through setting up a complete environment for the SLEAP Tracking Pipeline, including SLEAP (with GPU support), Argos, and this package. The instructions are written for Windows but apply to Linux/macOS with minor path adjustments.

---

## Prerequisites

Before you begin, ensure you have:

1. **A CUDA-capable NVIDIA GPU** (required for SLEAP inference at reasonable speed)
2. **NVIDIA drivers** installed and up to date (check with `nvidia-smi`)
3. **Conda** (Miniconda or Anaconda) -- download from https://docs.conda.io/en/latest/miniconda.html
4. **Git** -- download from https://git-scm.com/downloads

Verify your GPU is detected:

```bash
nvidia-smi
```

You should see your GPU listed with its driver version and CUDA version. If not, install or update your NVIDIA drivers first.

---

## Step 1: Create a Conda Environment

We use conda to manage Python and resolve the CUDA/PyTorch dependencies cleanly.

```bash
conda create -n sleap-pipeline python=3.12 -y
conda activate sleap-pipeline
```

**Why Python 3.12?** SLEAP and sleap-nn require Python >= 3.11. Python 3.12 is stable and well-supported. Python 3.13 works but some dependencies may lag behind.

---

## Step 2: Install PyTorch with CUDA

Install PyTorch with GPU support first, before any other packages. This ensures the correct CUDA toolkit is bundled.

```bash
# For CUDA 12.8 (check your nvidia-smi output for CUDA version)
conda install pytorch torchvision pytorch-cuda=12.8 -c pytorch -c nvidia -y
```

If your system has an older CUDA version:

```bash
# For CUDA 12.4
conda install pytorch torchvision pytorch-cuda=12.4 -c pytorch -c nvidia -y

# For CUDA 11.8
conda install pytorch torchvision pytorch-cuda=11.8 -c pytorch -c nvidia -y
```

**Verify** GPU is available to PyTorch:

```bash
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}'); print(f'GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"None\"}')"
```

You should see `CUDA available: True` and your GPU name.

---

## Step 3: Install SLEAP

SLEAP provides multi-animal pose estimation. We need both `sleap` (the CLI tool for `sleap track`) and `sleap-io` (the Python library for reading/writing `.slp` files).

```bash
# Install the full SLEAP package with neural network backend
pip install "sleap[nn]"
```

This installs:
- `sleap` -- the CLI tool (`sleap track`, `sleap label`, etc.)
- `sleap-io` -- Python API for `.slp` file I/O
- `sleap-nn` -- neural network inference backend (uses PyTorch)

**Verify** SLEAP is installed:

```bash
sleap --version
python -c "import sleap_io; print(f'sleap-io version: {sleap_io.__version__}')"
```

### If you already have trained SLEAP models

You need the paths to your trained centroid and instance models. These are directories produced by SLEAP training, typically containing:

```
centroid_model/
    training_config.json
    best_model.h5  (or model weights)
    ...
instance_model/
    training_config.json
    best_model.h5
    ...
```

You'll set these paths in `pipeline_config.yaml` later.

### If you need to train models

Use the SLEAP GUI application to label frames and train models:

```bash
sleap-label
```

See the [SLEAP documentation](https://sleap.ai/develop/tutorials/tutorial.html) for training tutorials.

---

## Step 4: Install Argos (Optional but Recommended)

Argos provides the motion detection step (Step 3) that dramatically reduces SLEAP processing time. It also provides a review tool for manual track correction.

```bash
# Option A: Install from a local clone (recommended for development)
git clone https://github.com/subhacom/argos.git /path/to/argos
pip install -e /path/to/argos

# Option B: Install from PyPI (if available)
pip install argos-tracker
```

**Verify** Argos is installed:

```bash
python -c "import argos; print('Argos installed OK')"
python -m argos.capture --help
```

> **Note:** If Argos is not installed, the pipeline will skip Step 3 (motion detection) and pass the full merged video directly to SLEAP. This works but is significantly slower for long recordings.

---

## Step 5: Install the SLEAP Tracking Pipeline

```bash
# Clone the repository
git clone https://github.com/your-org/sleap-pipeline.git /path/to/sleap-pipeline

# Install in editable (development) mode
cd /path/to/sleap-pipeline
pip install -e .
```

This installs the `sleap-pipeline` command and all remaining Python dependencies (numpy, scipy, pandas, opencv, napari, matplotlib, h5py, etc.).

**Verify** the pipeline is installed:

```bash
sleap-pipeline --version
sleap-pipeline --help
```

---

## Step 6: Verify the Complete Environment

Run this comprehensive check:

```bash
python -c "
import sys
print(f'Python: {sys.version}')

import torch
print(f'PyTorch: {torch.__version__}, CUDA: {torch.cuda.is_available()}')

import sleap_io
print(f'sleap-io: {sleap_io.__version__}')

import cv2
print(f'OpenCV: {cv2.__version__}')

import napari
print(f'napari: {napari.__version__}')

import numpy, scipy, pandas, h5py, matplotlib, shapely
print(f'numpy: {numpy.__version__}')
print(f'scipy: {scipy.__version__}')
print(f'pandas: {pandas.__version__}')
print(f'h5py: {h5py.__version__}')
print(f'matplotlib: {matplotlib.__version__}')
print(f'shapely: {shapely.__version__}')

try:
    import argos
    print(f'Argos: installed')
except ImportError:
    print(f'Argos: NOT installed (Step 3 will use passthrough mode)')

import sleap_pipeline
print(f'sleap-pipeline: {sleap_pipeline.__version__}')

print()
print('All checks passed.')
"
```

### Verify Qt5 (not Qt6)

This is important -- Argos requires PyQt5, and mixing Qt5 and Qt6 causes crashes:

```bash
pip list | grep -i qt
```

You should see **PyQt5** in the list. If you see **PyQt6** or **PySide6**, remove them:

```bash
pip uninstall PyQt6 PyQt6-Qt6 PyQt6-sip PySide6 -y
```

### Verify FFmpeg

FFmpeg is used for video merging and labelled video rendering. It's bundled via `imageio-ffmpeg`:

```bash
python -c "import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())"
```

If this fails, install FFmpeg system-wide and ensure it's on your PATH:

```bash
# Windows (via conda)
conda install ffmpeg -c conda-forge -y

# Or download from https://ffmpeg.org/download.html
```

---

## Step 7: Initial Configuration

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
  max_real_animals: 6    # Number of animals in your experiment
```

Other parameters have sensible defaults but may need tuning for your specific experiment. See `pipeline_config.yaml` comments for explanations.

---

## Dependency Conflict Resolution

This pipeline must coexist with both SLEAP and Argos, which have overlapping but sometimes conflicting dependencies. Here's how conflicts are resolved:

| Dependency | SLEAP needs | Argos needs | Resolution |
|-----------|------------|------------|------------|
| **Qt** | QtPy (works with Qt5 or Qt6) | PyQt5 specifically | Pin PyQt5. Remove any Qt6 packages. |
| **OpenCV** | opencv-python | opencv-contrib-python | Use opencv-contrib-python (superset of opencv-python). |
| **PyTorch** | Via sleap-nn (torchvision >= 0.20) | Not required | Install via conda before pip packages. |
| **h5py** | >= 3.8.0 | Not required | Standard pip install. |
| **Python** | >= 3.11 (sleap-nn) | >= 3.8 | Use Python 3.12. |

### If you encounter import errors

**`ModuleNotFoundError: No module named 'PyQt5'`:**

```bash
pip install PyQt5
```

**`ImportError: cannot import name 'xxx' from 'cv2'`:**

```bash
pip uninstall opencv-python opencv-python-headless -y
pip install opencv-contrib-python
```

**`RuntimeError: CUDA out of memory`:**

Reduce `batch_size` in `pipeline_config.yaml`:

```yaml
sleap_inference:
  batch_size: 2    # Reduce from 4
```

**`FileNotFoundError: ffmpeg not found`:**

```bash
conda install ffmpeg -c conda-forge -y
# Or: pip install imageio-ffmpeg
```

---

## Recommended Install Order (Summary)

For a completely clean install from scratch:

```bash
# 1. Create environment
conda create -n sleap-pipeline python=3.12 -y
conda activate sleap-pipeline

# 2. GPU stack first
conda install pytorch torchvision pytorch-cuda=12.8 -c pytorch -c nvidia -y

# 3. SLEAP
pip install "sleap[nn]"

# 4. Argos (optional)
pip install -e /path/to/argos

# 5. This pipeline (installs remaining deps)
pip install -e /path/to/sleap-pipeline

# 6. Remove any Qt6 that leaked in
pip uninstall PyQt6 PyQt6-Qt6 PyQt6-sip PySide6 -y 2>/dev/null

# 7. Verify
sleap-pipeline --version
python -c "import torch; print(torch.cuda.is_available())"
```

---

## Updating

To update the pipeline to a newer version:

```bash
cd /path/to/sleap-pipeline
git pull
pip install -e .
```

To update SLEAP:

```bash
pip install --upgrade "sleap[nn]"
```

---

## Uninstalling

```bash
pip uninstall sleap-tracking-pipeline
conda deactivate
conda remove -n sleap-pipeline --all
```
