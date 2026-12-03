"""User notebook block library + shipped reference scripts.

**User blocks** — ``~/.sleap_pipeline/blocks/``
    Personal reusable notebook cells. Injected automatically into every
    generated notebook whose SCOPE matches.

    File header comments (all optional)::

        # TITLE: My analysis block
        # SCOPE: per_video       # per_video | experiment | both (default: both)
        # ORDER: 10              # integer sort key (default: 100)
        # DESCRIPTION: One-line description

**Reference scripts** — shipped with the package (``sleap_pipeline/reference/``)
    Curated, citable analysis methods covering locomotion, spatial, social,
    and assay-specific metrics. Browse and copy to your blocks dir::

        sleap-pipeline --list-reference
        sleap-pipeline --add-block locomotion_advanced

**Block management CLI**::

    sleap-pipeline --list-blocks        # show personal blocks
    sleap-pipeline --list-reference     # show shipped reference scripts
    sleap-pipeline --add-block NAME     # copy reference → blocks dir
    sleap-pipeline --open-blocks-dir    # open blocks dir in file explorer
"""

from __future__ import annotations

import logging
import re
import shutil
from pathlib import Path
from typing import List, Optional, Tuple

logger = logging.getLogger(__name__)

# ── Paths ─────────────────────────────────────────────────────────────────────

BLOCKS_DIR: Path = Path.home() / ".sleap_pipeline" / "blocks"
REFERENCE_DIR: Path = Path(__file__).parent / "reference"

# ── Header parsing ────────────────────────────────────────────────────────────

_META_RE = re.compile(
    r"^#\s*(?P<key>TITLE|SCOPE|ORDER|DESCRIPTION)\s*:\s*(?P<val>.+)$",
    re.IGNORECASE,
)


def _parse_header(source: str) -> dict:
    meta: dict = {}
    for line in source.splitlines():
        line = line.strip()
        if not line.startswith("#"):
            break
        m = _META_RE.match(line)
        if m:
            meta[m.group("key").upper()] = m.group("val").strip()
    return meta


def _block_order(meta: dict) -> int:
    try:
        return int(meta.get("ORDER", 100))
    except (ValueError, TypeError):
        return 100


# ── Public API ─────────────────────────────────────────────────────────────────


def blocks_dir() -> Path:
    """Return (and create) the user blocks directory."""
    BLOCKS_DIR.mkdir(parents=True, exist_ok=True)
    return BLOCKS_DIR


def list_blocks(scope: Optional[str] = None) -> List[Tuple[Path, dict]]:
    """Return list of (path, meta) for blocks matching *scope*.

    Parameters
    ----------
    scope : str, optional
        ``"per_video"``, ``"experiment"``, or ``None`` (all).
    """
    d = blocks_dir()
    results = []
    for path in sorted(d.glob("*.py")):
        try:
            source = path.read_text(encoding="utf-8")
        except OSError:
            continue
        meta = _parse_header(source)
        block_scope = meta.get("SCOPE", "both").lower()
        if scope is None:
            results.append((path, meta))
        elif block_scope in ("both", scope):
            results.append((path, meta))
    results.sort(key=lambda t: (_block_order(t[1]), t[0].name))
    return results


def load_blocks_for_notebook(scope: str) -> List[Tuple[str, str]]:
    """Return list of (title, source_code) for blocks matching *scope*.

    Parameters
    ----------
    scope : ``"per_video"`` or ``"experiment"``
    """
    out: List[Tuple[str, str]] = []
    for path, meta in list_blocks(scope=scope):
        try:
            source = path.read_text(encoding="utf-8")
        except OSError as exc:
            logger.warning(f"Cannot read block {path.name}: {exc}")
            continue
        title = meta.get("TITLE", path.stem)
        out.append((title, source))
    return out


# ── CLI helpers ────────────────────────────────────────────────────────────────


def print_blocks_listing() -> None:
    """Print a human-readable listing of all user blocks."""
    from rich.console import Console
    from rich.table import Table

    console = Console()
    d = blocks_dir()
    blocks = list_blocks()

    if not blocks:
        console.print(
            f"[dim]No blocks found in {d}\n"
            f"Create a .py file there to add a reusable notebook cell.[/dim]"
        )
        return

    table = Table(title=f"Notebook blocks — {d}", show_lines=True)
    table.add_column("File", style="cyan")
    table.add_column("Title")
    table.add_column("Scope")
    table.add_column("Order", justify="right")
    table.add_column("Description")

    for path, meta in blocks:
        table.add_row(
            path.name,
            meta.get("TITLE", "—"),
            meta.get("SCOPE", "both"),
            str(_block_order(meta)),
            meta.get("DESCRIPTION", ""),
        )
    console.print(table)


def open_blocks_dir() -> None:
    """Open the blocks directory in the OS file explorer."""
    import subprocess
    import sys

    d = blocks_dir()
    try:
        if sys.platform == "win32":
            subprocess.Popen(["explorer", str(d)])
        elif sys.platform == "darwin":
            subprocess.Popen(["open", str(d)])
        else:
            subprocess.Popen(["xdg-open", str(d)])
        print(f"Opened: {d}")
    except FileNotFoundError:
        print(f"Blocks directory: {d}")
        print("(Could not open file explorer — open the path above manually.)")


# ── Reference script API ───────────────────────────────────────────────────────


def list_reference_scripts() -> List[Tuple[str, dict]]:
    """Return list of (stem_name, meta) for all shipped reference scripts."""
    results = []
    for path in sorted(REFERENCE_DIR.glob("*.py")):
        if path.name == "__init__.py":
            continue
        try:
            source = path.read_text(encoding="utf-8")
        except OSError:
            continue
        meta = _parse_header(source)
        # Discover the public callable without importing optional dependencies.
        import ast
        tree = ast.parse(source)
        functions = [node.name for node in tree.body
                     if isinstance(node, ast.FunctionDef)]
        compute = next((name for name in functions if name.startswith("compute_")), None)
        if compute:
            meta["callable_import"] = f"from sleap_pipeline.reference.{path.stem} import {compute}"
            meta["callable_example"] = f"{compute}(perframe_df=perframe, fps=FPS)"
        # Also pick up CITATIONS lines (multi-line)
        citations = []
        for line in source.splitlines():
            line = line.strip()
            if not line.startswith("#"):
                break
            if re.match(r"^#\s*CITATION", line, re.IGNORECASE):
                citations.append(line.lstrip("#").strip().lstrip("CITATIONS:").strip())
        if citations:
            meta["CITATIONS"] = citations
        results.append((path.stem, meta))
    results.sort(key=lambda t: (_block_order(t[1]), t[0]))
    return results


def add_block_from_reference(name: str, overwrite: bool = False) -> Path:
    """Copy a shipped reference script to the user blocks directory.

    Parameters
    ----------
    name : str
        Script stem name (without .py), as shown by ``--list-reference``.
    overwrite : bool
        If True, overwrite existing block with the same name.

    Returns
    -------
    Path
        Destination path in the user blocks dir.
    """
    src = REFERENCE_DIR / f"{name}.py"
    if not src.exists():
        available = [p.stem for p in REFERENCE_DIR.glob("*.py") if p.stem != "__init__"]
        raise FileNotFoundError(
            f"Reference script '{name}' not found.\n"
            f"Available: {', '.join(available)}")
    dst = blocks_dir() / f"{name}.py"
    if dst.exists() and not overwrite:
        raise FileExistsError(
            f"Block '{name}.py' already exists in {blocks_dir()}.\n"
            f"Use --overwrite-block to replace it.")
    shutil.copy2(src, dst)
    logger.info(f"Block added: {dst}")
    return dst


def print_reference_listing() -> None:
    """Print a human-readable table of all shipped reference scripts."""
    from rich.console import Console
    from rich.table import Table

    console = Console()
    scripts = list_reference_scripts()

    if not scripts:
        console.print(f"[dim]No reference scripts found in {REFERENCE_DIR}[/dim]")
        return

    table = Table(
        title=f"Reference analysis scripts  (use --add-block NAME to copy to your library)",
        show_lines=True,
    )
    table.add_column("Name", style="cyan")
    table.add_column("Title")
    table.add_column("Scope")
    table.add_column("Description")
    table.add_column("Citations", style="dim")

    for stem, meta in scripts:
        cites = meta.get("CITATIONS", [])
        if isinstance(cites, list):
            cite_str = "; ".join(c for c in cites if c) if cites else "—"
        else:
            cite_str = str(cites)
        table.add_row(
            stem,
            meta.get("TITLE", "—"),
            meta.get("SCOPE", "—"),
            meta.get("DESCRIPTION", "—"),
            cite_str[:120] + "…" if len(cite_str) > 120 else cite_str,
        )
    console.print(table)
    console.print(
        f"\n[bold]Usage:[/bold] [cyan]sleap-pipeline --add-block NAME[/cyan]  "
        f"→ copies script to [yellow]{BLOCKS_DIR}[/yellow]"
    )
