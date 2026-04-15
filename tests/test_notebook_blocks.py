"""Tests for notebook_blocks: reference listing, add_block, user blocks."""
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from sleap_pipeline.notebook_blocks import (
    list_reference_scripts,
    add_block_from_reference,
    list_blocks,
    load_blocks_for_notebook,
    _parse_header,
    blocks_dir,
)


# ── Reference scripts ─────────────────────────────────────────────────────────

def test_list_reference_scripts_returns_items():
    refs = list_reference_scripts()
    assert isinstance(refs, list)
    assert len(refs) > 0


def test_list_reference_scripts_each_has_name_and_meta():
    for name, meta in list_reference_scripts():
        assert isinstance(name, str)
        assert len(name) > 0
        assert isinstance(meta, dict)


def test_list_reference_scripts_names_are_stems():
    """Names should be file stems (no .py suffix)."""
    for name, _ in list_reference_scripts():
        assert not name.endswith(".py"), f"Expected stem, got: {name}"


# ── add_block_from_reference ──────────────────────────────────────────────────

def test_add_block_copies_to_blocks_dir(tmp_path):
    refs = list_reference_scripts()
    if not refs:
        pytest.skip("No reference scripts found")
    name, _ = refs[0]

    with patch("sleap_pipeline.notebook_blocks.blocks_dir", return_value=tmp_path):
        dst = add_block_from_reference(name)

    assert dst.exists()
    assert dst.suffix == ".py"


def test_add_block_unknown_name_raises(tmp_path):
    with patch("sleap_pipeline.notebook_blocks.blocks_dir", return_value=tmp_path):
        with pytest.raises(FileNotFoundError):
            add_block_from_reference("definitely_does_not_exist_xyz")


def test_add_block_no_overwrite_raises_if_exists(tmp_path):
    refs = list_reference_scripts()
    if not refs:
        pytest.skip("No reference scripts found")
    name, _ = refs[0]
    # Pre-create the file
    (tmp_path / f"{name}.py").write_text("# existing")

    with patch("sleap_pipeline.notebook_blocks.blocks_dir", return_value=tmp_path):
        with pytest.raises(FileExistsError):
            add_block_from_reference(name, overwrite=False)


def test_add_block_overwrite_replaces_file(tmp_path):
    refs = list_reference_scripts()
    if not refs:
        pytest.skip("No reference scripts found")
    name, _ = refs[0]
    (tmp_path / f"{name}.py").write_text("# old sentinel content")

    with patch("sleap_pipeline.notebook_blocks.blocks_dir", return_value=tmp_path):
        dst = add_block_from_reference(name, overwrite=True)

    assert "# old sentinel content" not in dst.read_text()


# ── list_blocks ───────────────────────────────────────────────────────────────

def test_list_blocks_empty_dir(tmp_path):
    with patch("sleap_pipeline.notebook_blocks.blocks_dir", return_value=tmp_path):
        result = list_blocks()
    assert result == []


def test_list_blocks_finds_py_files(tmp_path):
    (tmp_path / "my_analysis.py").write_text("# TITLE: My Block\nx = 1")
    with patch("sleap_pipeline.notebook_blocks.blocks_dir", return_value=tmp_path):
        result = list_blocks()
    assert len(result) == 1
    path, meta = result[0]
    assert path.name == "my_analysis.py"


def test_list_blocks_scope_filter(tmp_path):
    (tmp_path / "per_vid.py").write_text("# SCOPE: per_video\nx = 1")
    (tmp_path / "exp_block.py").write_text("# SCOPE: experiment\nx = 2")
    with patch("sleap_pipeline.notebook_blocks.blocks_dir", return_value=tmp_path):
        per = list_blocks(scope="per_video")
        exp = list_blocks(scope="experiment")
    assert len(per) == 1
    assert per[0][0].name == "per_vid.py"
    assert exp[0][0].name == "exp_block.py"


# ── _parse_header ─────────────────────────────────────────────────────────────

def test_parse_header_title():
    src = "# TITLE: My Analysis\n# SCOPE: per_video\nx = 1"
    meta = _parse_header(src)
    assert meta.get("TITLE") == "My Analysis"


def test_parse_header_scope():
    src = "# SCOPE: experiment\nx = 1"
    meta = _parse_header(src)
    assert meta.get("SCOPE") == "experiment"


def test_parse_header_order():
    src = "# ORDER: 5\nx = 1"
    meta = _parse_header(src)
    assert meta.get("ORDER") == "5"


def test_parse_header_missing_returns_empty():
    src = "x = 1\ny = 2"
    meta = _parse_header(src)
    assert meta == {}


# ── load_blocks_for_notebook ──────────────────────────────────────────────────

def test_load_blocks_returns_list(tmp_path):
    (tmp_path / "block.py").write_text("# SCOPE: per_video\nresult = 42")
    with patch("sleap_pipeline.notebook_blocks.blocks_dir", return_value=tmp_path):
        blocks = load_blocks_for_notebook("per_video")
    assert isinstance(blocks, list)
    assert any("result = 42" in src for _, src in blocks)


def test_load_blocks_wrong_scope_excluded(tmp_path):
    (tmp_path / "block.py").write_text("# SCOPE: experiment\nresult = 42")
    with patch("sleap_pipeline.notebook_blocks.blocks_dir", return_value=tmp_path):
        blocks = load_blocks_for_notebook("per_video")
    assert not any("result = 42" in src for _, src in blocks)
