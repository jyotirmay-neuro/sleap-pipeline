"""Inline config editor for the pipeline TUI.

Provides a sidebar widget that displays all config sections/values,
command parsing for ``section.key: value`` assignment, type coercion,
validation, and per-parameter help.
"""

import json
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

from sleap_pipeline.config import DEFAULTS, _cfg_get
from sleap_pipeline.config_validator import (
    STEP_CONFIG_SECTIONS,
    STEP_VALIDATIONS,
)

# ── Step-usage lookup (section -> list of step numbers) ──────────────────

_STEP_USAGE: Dict[str, List[int]] = {}
for _sn, _secs in STEP_CONFIG_SECTIONS.items():
    for _sec in _secs:
        _STEP_USAGE.setdefault(_sec, []).append(_sn)


# ── Parameter metadata ──────────────────────────────────────────────────
#
# Keys are "section.subkey".  ``type`` is used for coercion; ``range``
# for the help display.  Missing entries fall back to type inference.

CONFIG_METADATA: Dict[str, dict] = {
    # -- tracking --
    "tracking.max_real_animals": {
        "description": "Number of animals to keep after stitching",
        "type": "int", "range": ">0",
    },
    "tracking.node_head": {
        "description": "Skeleton node name for the head anchor",
        "type": "str", "range": None,
    },
    "tracking.node_thorax": {
        "description": "Skeleton node name for the body-position anchor",
        "type": "str", "range": None,
    },
    "tracking.fps_fallback": {
        "description": "FPS fallback when not readable from the video",
        "type": "float", "range": ">0",
    },
    # -- pipeline --
    "pipeline.max_cpu_workers": {
        "description": "Max CPU workers (null = auto: cpu_count // 2)",
        "type": "int", "range": ">0 or null",
    },
    "pipeline.generate_full_length_video": {
        "description": "Generate full-length labelled video (slow)",
        "type": "bool", "range": None,
    },
    # -- output --
    "output.video_extensions": {
        "description": "Accepted video file extensions for input",
        "type": "list", "range": None,
    },
    # -- arena --
    "arena.no_crop": {
        "description": "Skip arena cropping entirely",
        "type": "bool", "range": None,
    },
    "arena.padding_px": {
        "description": "Padding around arena ROI in pixels",
        "type": "int", "range": ">=0",
    },
    "arena.reference_frame_index": {
        "description": "Frame index used as reference for ROI selection",
        "type": "int", "range": ">=0",
    },
    # -- video_merge --
    "video_merge.keep_audio": {
        "description": "Keep audio tracks in merged video",
        "type": "bool", "range": None,
    },
    "video_merge.min_size_bytes": {
        "description": "Minimum file size (bytes) to include a video chunk",
        "type": "int", "range": ">0",
    },
    # -- crop_merge --
    "crop_merge.strip_audio": {
        "description": "Strip audio from the cropped output",
        "type": "bool", "range": None,
    },
    "crop_merge.output_codec": {
        "description": "FFmpeg video codec for cropped output",
        "type": "str", "range": None,
    },
    "crop_merge.output_crf": {
        "description": "Compression quality (0-51, lower = better quality)",
        "type": "int", "range": "0-51",
    },
    # -- timestamp_validation --
    "timestamp_validation.enabled": {
        "description": "Enable Tesseract OCR timestamp validation",
        "type": "bool", "range": None,
    },
    "timestamp_validation.roi_width_px": {
        "description": "Width of bottom-right OCR crop region (px)",
        "type": "int", "range": ">0",
    },
    "timestamp_validation.roi_height_px": {
        "description": "Height of bottom-right OCR crop region (px)",
        "type": "int", "range": ">0",
    },
    "timestamp_validation.max_drift_sec": {
        "description": "Max acceptable drift between timestamps and frame count",
        "type": "float", "range": ">0",
    },
    # -- motion_detection --
    "motion_detection.kernel_width": {
        "description": "Gaussian blur kernel size (must be odd)",
        "type": "int", "range": "odd >0",
    },
    "motion_detection.threshold": {
        "description": "Frame-difference pixel threshold for motion",
        "type": "int", "range": ">0",
    },
    "motion_detection.min_area": {
        "description": "Minimum contour area (px^2) to count as motion",
        "type": "int", "range": ">0",
    },
    "motion_detection.max_frames_per_chunk": {
        "description": "Max frames per output chunk before splitting",
        "type": "int", "range": ">0",
    },
    "motion_detection.output_format": {
        "description": "FourCC codec for motion-shortened output",
        "type": "str", "range": None,
    },
    # -- sleap_inference --
    "sleap_inference.centroid_model": {
        "description": "Path to trained centroid model folder (REQUIRED)",
        "type": "path", "range": "existing path",
    },
    "sleap_inference.instance_model": {
        "description": "Path to trained instance model folder (REQUIRED)",
        "type": "path", "range": "existing path",
    },
    "sleap_inference.batch_size": {
        "description": "Batch size for SLEAP inference",
        "type": "int", "range": ">0",
    },
    "sleap_inference.device": {
        "description": "Compute device (cuda:0, cpu, etc.)",
        "type": "str", "range": None,
    },
    "sleap_inference.peak_threshold": {
        "description": "Detection confidence threshold",
        "type": "float", "range": "0-1",
    },
    "sleap_inference.max_instances": {
        "description": "Maximum animals detected per frame",
        "type": "int", "range": ">0",
    },
    "sleap_inference.ensure_grayscale": {
        "description": "Convert frames to grayscale before inference",
        "type": "bool", "range": None,
    },
    "sleap_inference.tracking_window_size": {
        "description": "Tracking search window size (frames)",
        "type": "int", "range": ">0",
    },
    "sleap_inference.min_instance_peaks": {
        "description": "Min detected peaks to form a valid instance",
        "type": "int", "range": ">0",
    },
    "sleap_inference.use_flow": {
        "description": "Use optical flow for tracking",
        "type": "bool", "range": None,
    },
    "sleap_inference.candidates_method": {
        "description": "Candidate generation method",
        "type": "str", "range": None,
    },
    "sleap_inference.track_matching_method": {
        "description": "Track association method",
        "type": "str", "range": None,
    },
    "sleap_inference.features": {
        "description": "Feature type for tracking",
        "type": "str", "range": None,
    },
    "sleap_inference.scoring_method": {
        "description": "Distance metric for scoring",
        "type": "str", "range": None,
    },
    "sleap_inference.scoring_reduction": {
        "description": "Score aggregation method",
        "type": "str", "range": None,
    },
    "sleap_inference.of_window_size": {
        "description": "Optical flow window size",
        "type": "int", "range": ">0",
    },
    "sleap_inference.of_max_levels": {
        "description": "Optical flow pyramid levels",
        "type": "int", "range": ">0",
    },
    "sleap_inference.of_img_scale": {
        "description": "Optical flow image scale factor",
        "type": "float", "range": "0-1",
    },
    "sleap_inference.min_new_track_points": {
        "description": "Min points to start a new track",
        "type": "int", "range": ">0",
    },
    "sleap_inference.min_match_points": {
        "description": "Min points for track matching",
        "type": "int", "range": ">0",
    },
    "sleap_inference.filter_overlapping": {
        "description": "Filter overlapping instances",
        "type": "bool", "range": None,
    },
    "sleap_inference.filter_overlapping_method": {
        "description": "Overlap filtering method",
        "type": "str", "range": None,
    },
    "sleap_inference.filter_overlapping_threshold": {
        "description": "Overlap threshold for filtering",
        "type": "float", "range": "0-1",
    },
    "sleap_inference.filter_min_mean_node_score": {
        "description": "Min mean node confidence score",
        "type": "float", "range": "0-1",
    },
    "sleap_inference.filter_min_instance_score": {
        "description": "Min instance confidence score",
        "type": "float", "range": "0-1",
    },
    # -- chunk_matching --
    "chunk_matching.max_link_dist": {
        "description": "Max px distance to match animals across chunks",
        "type": "float", "range": ">0",
    },
    # -- stitching --
    "stitching.max_stitch_gap": {
        "description": "Max frame gap between fragments to attempt linking",
        "type": "int", "range": ">0",
    },
    "stitching.stitch_dist_thresh": {
        "description": "Max px distance between fragment endpoints",
        "type": "float", "range": ">0",
    },
    "stitching.heading_weight": {
        "description": "Weight of heading consistency vs spatial distance",
        "type": "float", "range": ">=0",
    },
    "stitching.no_link_cost": {
        "description": "Penalty cost for leaving a fragment unlinked",
        "type": "float", "range": ">0",
    },
    # -- interpolation --
    "interpolation.max_interp_frames": {
        "description": "Max interior NaN gap length to linearly interpolate",
        "type": "int", "range": ">0",
    },
    # -- metrics --
    "metrics.freeze_vel_thresh": {
        "description": "px/s below which the animal is considered frozen",
        "type": "float", "range": ">=0",
    },
    "metrics.heading_dist_thresh": {
        "description": "px distance below which orientation calc is skipped",
        "type": "float", "range": ">0",
    },
    "metrics.orientation_angle": {
        "description": "Full cone angle (degrees) for facing-object test",
        "type": "float", "range": "0-360",
    },
    "metrics.bin_size_min": {
        "description": "Rolling window width in minutes",
        "type": "int", "range": ">0",
    },
    "metrics.interaction_vicinity_px": {
        "description": "px from object boundary for interaction detection",
        "type": "float", "range": ">0",
    },
    "metrics.zone_boundary_width_px": {
        "description": "Annulus width inside each zone boundary (px)",
        "type": "float", "range": ">0",
    },
    "metrics.accustomisation_sec": {
        "description": "Seconds to skip from the beginning of recording",
        "type": "float", "range": ">=0",
    },
    # -- trajectory_similarity --
    "trajectory_similarity.downsample": {
        "description": "Downsample factor for trajectory comparison",
        "type": "int", "range": ">0",
    },
    "trajectory_similarity.sliding_window_min": {
        "description": "Sliding window width in minutes",
        "type": "int", "range": ">0",
    },
    "trajectory_similarity.trail_spatial_kernel_px": {
        "description": "Spatial kernel for trail similarity (px)",
        "type": "float", "range": ">0",
    },
    "trajectory_similarity.trail_min_overlap_frac": {
        "description": "Min overlap fraction for trail comparison",
        "type": "float", "range": "0-1",
    },
    # -- plot_style --
    "plot_style.dpi": {
        "description": "Plot resolution (dots per inch)",
        "type": "int", "range": ">0",
    },
    "plot_style.fig_width": {
        "description": "Figure width in inches",
        "type": "float", "range": ">0",
    },
    "plot_style.fig_height": {
        "description": "Figure height in inches",
        "type": "float", "range": ">0",
    },
    "plot_style.font_family": {
        "description": "Matplotlib font family",
        "type": "str", "range": None,
    },
    "plot_style.font_size_axis_label": {
        "description": "Font size for axis labels",
        "type": "int", "range": ">0",
    },
    "plot_style.font_size_tick": {
        "description": "Font size for tick labels",
        "type": "int", "range": ">0",
    },
    "plot_style.font_size_legend": {
        "description": "Font size for legend text",
        "type": "int", "range": ">0",
    },
    "plot_style.line_width_track": {
        "description": "Line width for track trajectories",
        "type": "float", "range": ">0",
    },
    "plot_style.line_width_zone": {
        "description": "Line width for zone boundaries",
        "type": "float", "range": ">0",
    },
    "plot_style.line_width_object": {
        "description": "Line width for object outlines",
        "type": "float", "range": ">0",
    },
    "plot_style.track_alpha": {
        "description": "Opacity for track lines",
        "type": "float", "range": "0-1",
    },
    "plot_style.zone_line_alpha": {
        "description": "Opacity for zone boundary lines",
        "type": "float", "range": "0-1",
    },
    "plot_style.object_line_alpha": {
        "description": "Opacity for object outline lines",
        "type": "float", "range": "0-1",
    },
    "plot_style.trajectory_cmap": {
        "description": "Matplotlib colormap for trajectories",
        "type": "str", "range": None,
    },
    "plot_style.heatmap_cmap": {
        "description": "Matplotlib colormap for heatmaps",
        "type": "str", "range": None,
    },
    "plot_style.scatter_point_size": {
        "description": "Point size for scatter plots",
        "type": "float", "range": ">0",
    },
    "plot_style.scatter_alpha": {
        "description": "Opacity for scatter points",
        "type": "float", "range": "0-1",
    },
    "plot_style.background_frame_alpha": {
        "description": "Opacity for background video frame in plots",
        "type": "float", "range": "0-1",
    },
    "plot_style.gif_fps": {
        "description": "FPS for animated GIF output",
        "type": "int", "range": ">0",
    },
    "plot_style.gif_window_min": {
        "description": "Window duration (minutes) for GIF animation",
        "type": "int", "range": ">0",
    },
    # -- colours --
    "colours.tracks": {
        "description": "Hex colour list for animal tracks",
        "type": "list", "range": None,
    },
    "colours.zones": {
        "description": "Hex colour list for zone overlays",
        "type": "list", "range": None,
    },
    "colours.objects": {
        "description": "Hex colour list for object overlays",
        "type": "list", "range": None,
    },
    # -- custom_metrics --
    "custom_metrics.perframe": {
        "description": "User-defined per-frame metric formulas",
        "type": "list", "range": None,
    },
    "custom_metrics.summary": {
        "description": "User-defined summary metric formulas",
        "type": "list", "range": None,
    },
    "custom_metrics.interanimal": {
        "description": "User-defined inter-animal metric formulas",
        "type": "list", "range": None,
    },
    "custom_metrics.plots": {
        "description": "User-defined custom plot definitions",
        "type": "list", "range": None,
    },
    # -- visualization --
    "visualization.backend": {
        "description": "Visualization backend for track review",
        "type": "str", "range": None,
    },
    "visualization.outlier_jump_threshold_px": {
        "description": "px displacement to flag as a track jump",
        "type": "float", "range": ">0",
    },
    "visualization.jump_max_frame_gap": {
        "description": "Max frame gap when checking for jumps",
        "type": "int", "range": ">0",
    },
    "visualization.trail_length": {
        "description": "Trail length for visualization (frames)",
        "type": "int", "range": ">0",
    },
    # -- labelled_video --
    "labelled_video.trail_length_frames": {
        "description": "Trail length in frames for labelled video",
        "type": "int", "range": ">0",
    },
    "labelled_video.node_radius_px": {
        "description": "Radius of skeleton nodes (px)",
        "type": "int", "range": ">0",
    },
    "labelled_video.edge_width_px": {
        "description": "Width of skeleton edges (px)",
        "type": "int", "range": ">0",
    },
    "labelled_video.node_alpha": {
        "description": "Node opacity (0-255)",
        "type": "int", "range": "0-255",
    },
    "labelled_video.trail_alpha_max": {
        "description": "Trail maximum opacity (0-255)",
        "type": "int", "range": "0-255",
    },
    "labelled_video.trail_alpha_min": {
        "description": "Trail minimum opacity (0-255)",
        "type": "int", "range": "0-255",
    },
    "labelled_video.output_codec": {
        "description": "FourCC video codec for labelled output",
        "type": "str", "range": None,
    },
    "labelled_video.arena_crop": {
        "description": "Crop labelled video to arena region",
        "type": "bool", "range": None,
    },
}


# ── Config command parsing ───────────────────────────────────────────────


@dataclass
class ConfigCommand:
    """Parsed config-mode command."""
    action: str        # "set", "reset", "help", "exit"
    key: str = ""      # "section.key" dotpath
    value: str = ""    # raw string value (for "set")


def parse_config_command(text: str) -> Optional[ConfigCommand]:
    """Parse a config-mode input line.

    Returns *None* if the input cannot be parsed.
    """
    text = text.strip()
    if not text:
        return None

    if text.lower() in ("done", "exit", "back", "quit", "q"):
        return ConfigCommand(action="exit")

    # section.key: value   or   section.key: default
    m = re.match(r"^([\w]+\.[\w]+)\s*:\s*(.+)$", text)
    if m:
        key, val = m.group(1), m.group(2).strip()
        if val.lower() == "default":
            return ConfigCommand(action="reset", key=key)
        return ConfigCommand(action="set", key=key, value=val)

    # section.key  (no colon → help)
    m = re.match(r"^([\w]+\.[\w]+)\s*$", text)
    if m:
        return ConfigCommand(action="help", key=m.group(1))

    # Bare section name → also help (list keys in section)
    m = re.match(r"^([\w]+)\s*$", text)
    if m and m.group(1) in DEFAULTS:
        return ConfigCommand(action="help_section", key=m.group(1))

    return None


# ── Type coercion ────────────────────────────────────────────────────────


def coerce_value(
    raw: str, current_value, type_hint: str,
) -> Tuple[object, Optional[str]]:
    """Convert a raw string to the appropriate Python type.

    Returns ``(value, error_string)``.  *error_string* is ``None``
    on success.
    """
    low = raw.lower()

    # Null
    if low in ("null", "none", "~"):
        return None, None

    # Bool (before int, since bool is a subclass of int)
    if type_hint == "bool":
        if low in ("true", "yes", "1", "on"):
            return True, None
        if low in ("false", "no", "0", "off"):
            return False, None
        return None, f"Expected bool (true/false), got: {raw}"

    # Int
    if type_hint == "int":
        try:
            return int(raw), None
        except ValueError:
            return None, f"Expected integer, got: {raw}"

    # Float
    if type_hint == "float":
        try:
            return float(raw), None
        except ValueError:
            return None, f"Expected number, got: {raw}"

    # List (JSON array or comma-separated)
    if type_hint == "list":
        if raw.startswith("["):
            try:
                return json.loads(raw), None
            except json.JSONDecodeError as exc:
                return None, f"Invalid JSON list: {exc}"
        # Comma-separated fallback
        items = [s.strip().strip("\"'") for s in raw.split(",")]
        return items, None

    # Path / str — keep as string
    return raw, None


# ── Validation ───────────────────────────────────────────────────────────


def validate_value(key: str, value) -> Optional[str]:
    """Validate a single value against known ``ConfigRule`` entries.

    Returns an error string, or ``None`` if valid (or no rule exists).
    """
    for _step_num, rules in STEP_VALIDATIONS.items():
        for rule in rules:
            if rule.key == key:
                if value is None:
                    if rule.required:
                        return f"{key} is required and cannot be null"
                    return None
                try:
                    if not rule.check(value):
                        return rule.message
                except Exception as exc:
                    return f"Validation error: {exc}"
    return None


# ── Help formatter ───────────────────────────────────────────────────────


def format_help(key: str, cfg: dict) -> str:
    """Return Rich-formatted help text for a config key."""
    meta = CONFIG_METADATA.get(key)
    if meta is None:
        return f"[red]Unknown config key: {key}[/red]"

    section, subkey = key.split(".", 1)
    default = DEFAULTS.get(section, {}).get(subkey, "N/A")
    current = _cfg_get(cfg, key)
    steps = _STEP_USAGE.get(section, [])

    lines = [
        f"[bold cyan]{key}[/bold cyan]",
        f"  {meta['description']}",
        "",
        f"  Type:    {meta['type']}",
    ]
    if meta.get("range"):
        lines.append(f"  Range:   {meta['range']}")
    lines.append(f"  Default: {default!r}")
    lines.append(f"  Current: {current!r}")
    if steps:
        lines.append(
            f"  Steps:   {', '.join(str(s) for s in sorted(steps))}")
    return "\n".join(lines)


def format_section_help(section: str) -> str:
    """Return Rich-formatted listing of all keys in a config section."""
    sub = DEFAULTS.get(section)
    if sub is None or not isinstance(sub, dict):
        return f"[red]Unknown section: {section}[/red]"

    lines = [f"[bold cyan][{section}][/bold cyan]"]
    for key in sub:
        dotkey = f"{section}.{key}"
        meta = CONFIG_METADATA.get(dotkey)
        desc = meta["description"] if meta else ""
        lines.append(f"  [bold]{dotkey}[/bold]")
        if desc:
            lines.append(f"    {desc}")
    return "\n".join(lines)


# ── Sidebar widget ───────────────────────────────────────────────────────

# Width budget: sidebar is 64 chars, minus 2 padding = 62 usable.
_WIDTH = 58  # key + dots + value area

# Section-level descriptions for the sidebar header
_SECTION_DESC: Dict[str, str] = {
    "tracking": "Animal count, skeleton nodes, FPS",
    "pipeline": "CPU workers, full-length video toggle",
    "output": "Accepted video file extensions",
    "arena": "Crop region, padding, reference frame",
    "video_merge": "Chunk merging: audio, min file size",
    "crop_merge": "Cropped output: codec, quality, audio",
    "timestamp_validation": "OCR timestamp extraction & drift check",
    "motion_detection": "Frame-diff motion gating & chunking",
    "sleap_inference": "SLEAP model paths, device, tracking",
    "chunk_matching": "Cross-chunk animal ID harmonization",
    "stitching": "Fragment linking: gap, distance, heading",
    "interpolation": "NaN gap linear interpolation limit",
    "metrics": "Velocity, zones, immobility, accustomisation",
    "trajectory_similarity": "Trajectory comparison & trail overlap",
    "plot_style": "Plot DPI, fonts, colours, line widths",
    "colours": "Hex colour palettes for tracks/zones/objects",
    "custom_metrics": "User-defined formulas & custom plots",
    "visualization": "Track review: jump detection, trails",
    "labelled_video": "Overlay video: trails, nodes, codec",
}


def _fmt_value(val) -> str:
    """Format a config value for sidebar display, truncated."""
    if val is None:
        return "null"
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, list):
        if len(val) == 0:
            return "[]"
        preview = str(val)
        if len(preview) > 22:
            return f"[{len(val)} items]"
        return preview
    return str(val)


def render_config_markup(
    cfg: dict, changed_keys: Set[str] | None = None,
) -> str:
    """Return Rich markup string showing all config sections and values."""
    changed_keys = changed_keys or set()
    lines: List[str] = [
        "[bold cyan]CONFIG EDITOR[/bold cyan]",
        "[dim]sect.key: val | sect.key | done[/dim]",
        "",
    ]

    for section, sub_defaults in DEFAULTS.items():
        if not isinstance(sub_defaults, dict):
            continue

        # ── Section header: name + description + steps ──
        steps = _STEP_USAGE.get(section, [])
        step_tag = (
            f"step {','.join(str(s) for s in steps)}"
            if steps else ""
        )
        desc = _SECTION_DESC.get(section, "")

        # Bold section name on its own line
        lines.append(f"[bold reverse cyan] {section} [/bold reverse cyan]")
        # Description + steps on next line
        if desc and step_tag:
            lines.append(f"  [italic]{desc}[/italic]  [dim]({step_tag})[/dim]")
        elif desc:
            lines.append(f"  [italic]{desc}[/italic]")
        elif step_tag:
            lines.append(f"  [dim]({step_tag})[/dim]")

        sub_cfg = cfg.get(section, {})
        if not isinstance(sub_cfg, dict):
            lines.append("")
            continue

        for key, default_val in sub_defaults.items():
            dotkey = f"{section}.{key}"
            val = sub_cfg.get(key, default_val)
            val_str = _fmt_value(val)
            meta = CONFIG_METADATA.get(dotkey)

            # Determine markers
            is_changed = dotkey in changed_keys
            is_required_unset = (
                val is None
                and dotkey in (
                    "sleap_inference.centroid_model",
                    "sleap_inference.instance_model",
                )
            )

            # Truncate key and value to fit
            max_val = 20
            if len(val_str) > max_val:
                val_str = val_str[:max_val - 1] + "\u2026"
            key_display = key
            if len(key_display) > 30:
                key_display = key_display[:29] + "\u2026"

            # Build the dots
            dots_len = _WIDTH - len(key_display) - len(val_str) - 4
            dots = "\u00b7" * max(dots_len, 1)

            # Apply colour
            if is_changed:
                val_markup = f"[yellow]{val_str}[/yellow]"
            elif is_required_unset:
                val_markup = f"[red]{val_str} ![/red]"
            else:
                val_markup = val_str

            # Key-value line
            lines.append(
                f"  [bold]{key_display}[/bold] [dim]{dots}[/dim] {val_markup}")

            # Short inline description below the key
            if meta and meta.get("description"):
                short_desc = meta["description"]
                if len(short_desc) > 54:
                    short_desc = short_desc[:53] + "\u2026"
                lines.append(f"    [dim italic]{short_desc}[/dim italic]")

        lines.append("")  # blank between sections

    return "\n".join(lines)
