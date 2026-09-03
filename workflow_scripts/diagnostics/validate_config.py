#!/usr/bin/env python3
"""Validate workflow_config.yaml against DIPLOMAT's own setting specs.

Catches unknown keys, wrong types and out-of-range values before a long
tracking run does.

    python validate_config.py [workflow_config.yaml]
"""
import sys
from pathlib import Path

import torchvision  # noqa: F401  (import-order guard)
import yaml

from diplomat.processing import Config, get_predictor

cfg_path = Path(sys.argv[1] if len(sys.argv) > 1 else "workflow_config.yaml")
cfg = yaml.safe_load(cfg_path.read_text())
dip = cfg.get("diplomat", {}) or {}
settings = dip.get("predictor_settings") or {}

pred_name = dip.get("predictor", "SegmentedFramePassEngine")
cls = get_predictor(pred_name)
spec = cls.get_settings()
print(f"predictor: {pred_name}")

known = set(spec)
unknown = [k for k in settings if k not in known]
missing = [k for k in known if k not in settings]
print(f"\nsettings in config : {len(settings)}")
print(f"settings available : {len(known)}")
if unknown:
    print(f"  !! UNKNOWN (DIPLOMAT will reject or ignore): {unknown}")
else:
    print("  all config keys are recognised")
if missing:
    print(f"  note: left to DIPLOMAT defaults: {missing}")

print("\nresolving through DIPLOMAT's Config (type + range check)...")
try:
    resolved = Config(dict(settings), spec)
    print("  OK — every value accepted")
except Exception as e:
    print(f"  FAILED: {type(e).__name__}: {e}")
    raise SystemExit(1)

# Frame passes: check each named pass exists and its sub-settings are valid.
from diplomat.predictors.fpe import frame_passes
from diplomat.predictors.fpe.frame_pass import FramePass
from diplomat.utils.pluginloader import load_plugin_classes

available = {p.get_name(): p for p in load_plugin_classes(frame_passes, FramePass)}
print(f"\nframe passes available: {sorted(available)}")

ok = True
for group in ("full_passes", "segmented_passes"):
    for entry in settings.get(group, []) or []:
        if isinstance(entry, str):
            name, sub = entry, {}
        else:
            name = entry[0]
            sub = entry[1] if len(entry) > 1 and entry[1] else {}
        if name not in available:
            print(f"  !! {group}: unknown pass {name!r}")
            ok = False
            continue
        pspec = available[name].get_config_options() or {}
        bad = [k for k in sub if k not in pspec]
        if bad:
            print(f"  !! {group}/{name}: unknown settings {bad}")
            ok = False
            continue
        try:
            Config(dict(sub), pspec)
            print(f"  OK {group}/{name}: {len(sub)}/{len(pspec)} settings set")
        except Exception as e:
            print(f"  !! {group}/{name}: {type(e).__name__}: {e}")
            ok = False

print("\nfrontend settings:")
for key in ("device", "peak_threshold", "refinement_kernel_size",
            "num_outputs", "predictor"):
    print(f"  {key:<24} {dip.get(key)!r}")

print("\nVALID" if ok else "\nPROBLEMS FOUND")
raise SystemExit(0 if ok else 1)
