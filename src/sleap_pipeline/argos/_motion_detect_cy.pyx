# This module is derived from Argos (https://github.com/subhacom/argos)
# Original file: argos/ccapture.pyx
# Original author: Subhasis Ray <ray.subhasis@gmail.com>
# License: GPL-3.0 (see LICENSE file in this directory)
# Adapted for sleap-pipeline by Jyotirmay Neuro (2026)

"""Cython-accelerated motion detection functions.

Provides typed-memoryview versions of ``check_motion_rgb`` and
``check_motion_gray`` for ~3-5x speedup over the pure-Python
equivalents in ``motion_detect.py``.

Build with::

    pip install sleap-tracking-pipeline[fast]

or manually::

    cython src/sleap_pipeline/argos/_motion_detect_cy.pyx
    # then compile the generated .c file
"""

cimport cython
import numpy as np
cimport numpy as cnp
import cv2

from sleap_pipeline.argos.video_utils import find_contours


@cython.boundscheck(False)
@cython.wraparound(False)
cpdef bint check_motion_gray(cnp.ndarray[unsigned char, ndim=2] gray_cur,
                             cnp.ndarray[unsigned char, ndim=2] blurred_prev,
                             cnp.ndarray[unsigned char, ndim=2] blurred_cur,
                             int threshold,
                             int min_area,
                             int kernel_width=21):
    """Detect motion from a grayscale frame (Cython-accelerated).

    Parameters
    ----------
    gray_cur : ndarray, shape (H, W), dtype uint8
        Current grayscale frame.
    blurred_prev : ndarray, shape (H, W), dtype uint8
        Blurred version of the last saved frame (modified in-place).
    blurred_cur : ndarray, shape (H, W), dtype uint8
        Working buffer for current blur (modified in-place).
    threshold : int
        Pixel difference threshold.
    min_area : int
        Minimum contour area to count as motion.
    kernel_width : int
        Gaussian kernel width (must be odd).

    Returns
    -------
    bool
        True if motion detected.
    """
    blurred_cur[:, :] = cv2.GaussianBlur(
        gray_cur, (kernel_width, kernel_width), 0)

    cdef cnp.ndarray[unsigned char, ndim=2] frame_delta = cv2.absdiff(
        blurred_cur, blurred_prev)

    _, thresh_img = cv2.threshold(
        frame_delta, threshold, 255, cv2.THRESH_BINARY)
    thresh_img = cv2.dilate(thresh_img, None, iterations=2)

    contours = find_contours(thresh_img)
    moving_contours = [c for c in contours if cv2.contourArea(c) > min_area]

    if len(moving_contours) > 0:
        blurred_prev[:, :] = blurred_cur
    return len(moving_contours) > 0


@cython.boundscheck(False)
@cython.wraparound(False)
cpdef bint check_motion_rgb(cnp.ndarray[unsigned char, ndim=3] current,
                            cnp.ndarray[unsigned char, ndim=2] blurred_prev,
                            cnp.ndarray[unsigned char, ndim=2] blurred_cur,
                            int threshold,
                            int min_area,
                            int kernel_width=21):
    """Detect motion from a BGR frame (Cython-accelerated).

    Converts to grayscale internally, then delegates to
    ``check_motion_gray``.

    Parameters
    ----------
    current : ndarray, shape (H, W, 3), dtype uint8
        Current BGR video frame.
    blurred_prev : ndarray, shape (H, W), dtype uint8
        Blurred version of the last saved frame (modified in-place).
    blurred_cur : ndarray, shape (H, W), dtype uint8
        Working buffer for current blur (modified in-place).
    threshold : int
        Pixel difference threshold.
    min_area : int
        Minimum contour area to count as motion.
    kernel_width : int
        Gaussian kernel width (must be odd).

    Returns
    -------
    bool
        True if motion detected.
    """
    cdef cnp.ndarray[unsigned char, ndim=2] gray_cur = cv2.cvtColor(
        current, cv2.COLOR_BGR2GRAY)
    return check_motion_gray(
        gray_cur, blurred_prev, blurred_cur,
        threshold, min_area, kernel_width)
