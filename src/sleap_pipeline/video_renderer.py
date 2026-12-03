"""Labelled video renderer: skeleton overlays with fading trails."""

import logging
import subprocess
import traceback
from collections import deque
from pathlib import Path
from typing import List

import cv2
import numpy as np

from sleap_pipeline.coord_transform import CoordTransform
from sleap_pipeline.utils import FFMPEG_EXE, probe_fps


class LabelledVideoRenderer:
    """Render skeleton overlays with fading trails onto video frames.

    Uses FFmpeg pipe for clean H.264 output (avoids OpenCV's mp4v muxer issues).
    Single-overlay-buffer approach: all trail segments drawn onto one overlay,
    then blended once per frame regardless of trail length or track count.
    """

    def __init__(self, merged_video, output_path, tracks, node_names,
                 pipeline_cfg, transform: CoordTransform, fps) -> None:
        self.video_path = merged_video
        self.out_path = output_path
        self.tracks = tracks
        self.node_names = node_names
        self.transform = transform
        self.fps = fps
        lc = pipeline_cfg.get("labelled_video", {})
        tc = pipeline_cfg.get("colours", {}).get("tracks", [])
        self.track_cols = tc
        self.trail_len = int(lc.get("trail_length_frames", 60))
        self.node_r = int(lc.get("node_radius_px", 3))
        self.edge_w = int(lc.get("edge_width_px", 1))
        self.node_alpha = int(lc.get("node_alpha", 180))
        self.trail_amax = int(lc.get("trail_alpha_max", 200))
        self.trail_amin = int(lc.get("trail_alpha_min", 10))
        self.codec = lc.get("output_codec", "mp4v")
        self.arena_crop = bool(lc.get("arena_crop", True))
        from sleap_pipeline.body import resolve_anchor
        self._ti = resolve_anchor(node_names, pipeline_cfg)

    def _bgr(self, t):
        if self.track_cols:
            h = self.track_cols[t % len(self.track_cols)].lstrip("#")
            r, g, b = int(h[:2], 16), int(h[2:4], 16), int(h[4:], 16)
            return b, g, r
        return [(230, 25, 75), (60, 180, 75), (67, 99, 216),
                (245, 130, 49), (145, 30, 180)][t % 5]

    def render(self) -> None:
        cap = cv2.VideoCapture(str(self.video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {self.video_path}")

        orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        src_fps = probe_fps(self.video_path, fallback=self.fps)
        n_src = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if self.arena_crop and not self.transform.no_crop:
            cx0, cy0 = self.transform.crop_x0, self.transform.crop_y0
            cx1, cy1 = self.transform.crop_x1, self.transform.crop_y1
            out_w, out_h = cx1 - cx0, cy1 - cy0
        else:
            cx0, cy0, out_w, out_h = 0, 0, orig_w, orig_h

        # H.264 requires even dimensions
        out_w = out_w if out_w % 2 == 0 else out_w - 1
        out_h = out_h if out_h % 2 == 0 else out_h - 1

        ffmpeg_cmd = [
            FFMPEG_EXE, "-y",
            "-f", "rawvideo", "-vcodec", "rawvideo",
            "-s", f"{out_w}x{out_h}",
            "-pix_fmt", "bgr24", "-r", str(src_fps),
            "-i", "pipe:0",
            "-c:v", "libx264", "-preset", "fast", "-crf", "18",
            "-pix_fmt", "yuv420p", "-an",
            "-loglevel", "warning",
            str(self.out_path),
        ]

        try:
            ffmpeg_proc = subprocess.Popen(
                ffmpeg_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        except Exception as exc:
            cap.release()
            raise RuntimeError(
                f"Could not start FFmpeg for labelled video: {exc}")

        n_tracks = self.tracks.shape[1]
        n_track_frames = self.tracks.shape[0]
        trail_deques = [deque(maxlen=self.trail_len) for _ in range(n_tracks)]
        track_bgr = [self._bgr(t) for t in range(n_tracks)]
        overlay = np.zeros((orig_h, orig_w, 3), dtype=np.uint8)

        f = 0
        log_interval = max(1, min(500, n_src // 20))
        logging.info(
            f"Rendering labelled video: {n_src} frames -> {self.out_path.name}")

        try:
            while True:
                ret, frame = cap.read()
                if not ret or f >= n_track_frames:
                    break

                overlay[:] = 0

                for t in range(n_tracks):
                    col_bgr = track_bgr[t]
                    th_pos = self.tracks[f, t, self._ti]

                    if not np.isnan(th_pos).any():
                        trail_deques[t].append(
                            (int(np.clip(th_pos[0], 0, orig_w - 1)),
                             int(np.clip(th_pos[1], 0, orig_h - 1))))

                    trail = list(trail_deques[t])
                    n_seg = len(trail)

                    if n_seg >= 2:
                        n_steps = min(8, n_seg - 1)
                        step_size = max(1, (n_seg - 1) // n_steps)
                        for step in range(n_steps):
                            seg_start = step * step_size
                            seg_end = min(seg_start + step_size + 1, n_seg)
                            if seg_end <= seg_start + 1:
                                continue
                            pts = np.array(
                                trail[seg_start:seg_end], dtype=np.int32
                            ).reshape(-1, 1, 2)
                            alpha_frac = ((seg_start + seg_end) / 2
                                          / max(n_seg - 1, 1))
                            brightness = int(
                                self.trail_amin
                                + alpha_frac * (self.trail_amax
                                                - self.trail_amin))
                            scaled_col = tuple(
                                int(c * brightness / 255)
                                for c in col_bgr)
                            cv2.polylines(overlay, [pts], False, scaled_col,
                                          thickness=2, lineType=cv2.LINE_AA)

                    # Skeleton edges
                    fd = self.tracks[f, t]
                    for ni in range(fd.shape[0] - 1):
                        p1, p2 = fd[ni], fd[ni + 1]
                        if not (np.isnan(p1).any() or np.isnan(p2).any()):
                            cv2.line(
                                overlay,
                                (int(np.clip(p1[0], 0, orig_w - 1)),
                                 int(np.clip(p1[1], 0, orig_h - 1))),
                                (int(np.clip(p2[0], 0, orig_w - 1)),
                                 int(np.clip(p2[1], 0, orig_h - 1))),
                                col_bgr, self.edge_w, cv2.LINE_AA)

                    # Keypoint dots
                    for ni in range(fd.shape[0]):
                        pos = fd[ni]
                        if not np.isnan(pos).any():
                            cv2.circle(
                                overlay,
                                (int(np.clip(pos[0], 0, orig_w - 1)),
                                 int(np.clip(pos[1], 0, orig_h - 1))),
                                self.node_r, col_bgr, -1, cv2.LINE_AA)

                alpha_overlay = self.node_alpha / 255.0
                cv2.addWeighted(overlay, alpha_overlay, frame, 1.0, 0, frame)
                out_frame = frame[cy0:cy0 + out_h, cx0:cx0 + out_w]

                try:
                    ffmpeg_proc.stdin.write(out_frame.tobytes())
                except BrokenPipeError:
                    logging.error(
                        "FFmpeg pipe broke -- labelled video may be incomplete.")
                    break

                f += 1
                if f % log_interval == 0:
                    logging.info(f"  Labelled video: {f}/{n_src} frames")

        except Exception as exc:
            logging.error(
                f"Labelled video render error at frame {f}: {exc}")
            logging.error(traceback.format_exc())
        finally:
            cap.release()
            try:
                ffmpeg_proc.stdin.close()
                ffmpeg_proc.wait(timeout=60)
            except Exception:
                ffmpeg_proc.kill()

        if self.out_path.exists() and self.out_path.stat().st_size > 10_000:
            logging.info(
                f"Labelled video saved -> {self.out_path.name} "
                f"({self.out_path.stat().st_size // 1_000_000} MB, {f} frames)")
        else:
            logging.warning(
                f"Labelled video output is missing or very small: "
                f"{self.out_path}")
