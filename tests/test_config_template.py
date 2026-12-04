"""The shipped template and built-in defaults define the same starting config."""
from pathlib import Path
import yaml
from sleap_pipeline.config import DEFAULTS


def test_template_matches_defaults():
    root = Path(__file__).resolve().parents[1]
    template = yaml.safe_load((root / "configs/pipeline_config.yaml").read_text(encoding="utf-8"))
    assert template == DEFAULTS
