"""Tests for utils: natural_sort_key, node_idx, make_output_dirs."""
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

# cv2 is a top-level import in utils.py but not needed by the functions under
# test.  Inject a stub so the tests run without a full OpenCV install.
if "cv2" not in sys.modules:
    sys.modules["cv2"] = MagicMock()

from sleap_pipeline.utils import natural_sort_key, node_idx, make_output_dirs


# ── natural_sort_key ──────────────────────────────────────────────────────────

def test_natural_sort_key_numeric_ordering():
    names = ["chunk_10.csv", "chunk_2.csv", "chunk_1.csv"]
    sorted_names = sorted(names, key=natural_sort_key)
    assert sorted_names == ["chunk_1.csv", "chunk_2.csv", "chunk_10.csv"]


def test_natural_sort_key_alpha_ordering():
    names = ["b.csv", "a.csv", "c.csv"]
    assert sorted(names, key=natural_sort_key) == ["a.csv", "b.csv", "c.csv"]


def test_natural_sort_key_mixed():
    names = ["step10_out", "step2_out", "step1_out"]
    result = sorted(names, key=natural_sort_key)
    assert result[0] == "step1_out"
    assert result[1] == "step2_out"
    assert result[2] == "step10_out"


def test_natural_sort_key_leading_zeros():
    names = ["run_003", "run_001", "run_010", "run_002"]
    result = sorted(names, key=natural_sort_key)
    assert result == ["run_001", "run_002", "run_003", "run_010"]


def test_natural_sort_key_equal_strings():
    assert natural_sort_key("abc") == natural_sort_key("abc")


# ── node_idx ──────────────────────────────────────────────────────────────────

def test_node_idx_found():
    nodes = ["nose", "head", "thorax", "abdomen"]
    assert node_idx(nodes, "head") == 1
    assert node_idx(nodes, "thorax") == 2


def test_node_idx_not_found_returns_fallback():
    nodes = ["nose", "head"]
    assert node_idx(nodes, "tail", fallback=0) == 0
    assert node_idx(nodes, "tail", fallback=1) == 1


def test_node_idx_first_element():
    nodes = ["nose", "head"]
    assert node_idx(nodes, "nose") == 0


def test_node_idx_last_element():
    nodes = ["a", "b", "c"]
    assert node_idx(nodes, "c") == 2


def test_node_idx_empty_list_returns_fallback():
    assert node_idx([], "head", fallback=0) == 0


# ── make_output_dirs ──────────────────────────────────────────────────────────

def test_make_output_dirs_creates_dirs(tmp_path):
    base = tmp_path / "output"
    dirs = make_output_dirs(base)
    assert isinstance(dirs, dict)
    assert len(dirs) > 0


def test_make_output_dirs_all_exist(tmp_path):
    base = tmp_path / "output"
    dirs = make_output_dirs(base)
    for name, path in dirs.items():
        assert path.exists(), f"Expected dir '{name}' at {path} to exist"


def test_make_output_dirs_has_expected_keys(tmp_path):
    base = tmp_path / "output"
    dirs = make_output_dirs(base)
    for key in ("data", "logs", "videos"):
        assert key in dirs, f"Missing expected dir key: {key}"


def test_make_output_dirs_idempotent(tmp_path):
    base = tmp_path / "output"
    dirs1 = make_output_dirs(base)
    dirs2 = make_output_dirs(base)
    assert set(dirs1.keys()) == set(dirs2.keys())
    for k in dirs1:
        assert dirs1[k] == dirs2[k]
