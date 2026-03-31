"""Argos-derived motion detection module.

This module contains motion detection and video shortening functionality
adapted from the Argos project (https://github.com/subhacom/argos).

Original author: Subhasis Ray <ray.subhasis@gmail.com>
Original license: GPL-3.0 (see LICENSE file in this directory)

The motion detection algorithm works by:
  1. Converting each frame to grayscale and applying Gaussian blur
  2. Computing the absolute difference between consecutive blurred frames
  3. Thresholding the difference image to produce a binary mask
  4. Finding contours in the mask and checking if any exceed a minimum area
  5. Writing only "motion" frames to the output video(s)

This produces a shortened video containing only frames where significant
motion occurred, along with a CSV mapping each output frame back to its
original frame index.

Adapted for sleap-pipeline by Jyotirmay Neuro (2026).
"""

__argos_version__ = "0.2.1"
__argos_source__ = "https://github.com/subhacom/argos"
__argos_author__ = "Subhasis Ray <ray.subhasis@gmail.com>"
__argos_license__ = "GPL-3.0"

# Check for Cython-accelerated motion detection
_HAS_CYTHON = False
try:
    from sleap_pipeline.argos._motion_detect_cy import (  # noqa: F401
        check_motion_rgb as _cy_check_motion_rgb,
        check_motion_gray as _cy_check_motion_gray,
    )
    _HAS_CYTHON = True
except ImportError:
    pass
