# This module is derived from Argos (https://github.com/subhacom/argos)
# Original file: argos/caputil.py
# Original author: Subhasis Ray <ray.subhasis@gmail.com>
# License: GPL-3.0 (see LICENSE file in this directory)
# Adapted for sleap-pipeline by Jyotirmay Neuro (2026)

"""Video utility functions for motion detection.

Provides helpers for querying video properties (fps, resolution) and
OpenCV version detection. Derived from ``argos.caputil``.
"""

import sys

import cv2
from sleap_pipeline.utils import probe_fps as _probe_fps

CV2_MAJOR, CV2_MINOR, _ = cv2.__version__.split(".")
CV2_MAJOR = int(CV2_MAJOR)
CV2_MINOR = int(CV2_MINOR)


def get_video_fps(fname: str):
    """Retrieve the frame rate, width, and height of a video file.

    Parameters
    ----------
    fname : str
        Path to the video file.

    Returns
    -------
    fps : float
        Frame rate (frames per second).
    width : int
        Frame width in pixels.
    height : int
        Frame height in pixels.
    """
    cap = cv2.VideoCapture(fname)
    if not cap.isOpened():
        raise IOError(f"Could not open video file: {fname}")
    fps = _probe_fps(fname)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return fps, width, height


def get_video_frame_count(fname: str) -> int:
    """Return the total number of frames in a video file.

    Parameters
    ----------
    fname : str
        Path to the video file.

    Returns
    -------
    int
        Number of frames (0 on failure).
    """
    cap = cv2.VideoCapture(fname)
    if not cap.isOpened():
        return 0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return max(n, 0)


def find_contours(thresh_img):
    """OpenCV version-safe contour finding.

    Parameters
    ----------
    thresh_img : ndarray
        Binary (thresholded) image.

    Returns
    -------
    contours : list
        List of contour arrays.
    """
    contour_info = cv2.findContours(
        thresh_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if CV2_MAJOR == 3:
        _, contours, _ = contour_info
    else:
        contours, _ = contour_info
    return contours
