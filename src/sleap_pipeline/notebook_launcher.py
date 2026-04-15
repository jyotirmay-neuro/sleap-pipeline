"""Cross-platform Jupyter notebook launcher.

Usage::

    from sleap_pipeline.notebook_launcher import launch_notebook
    launch_notebook(Path("/exp/aggregate/experiment_notebook.ipynb"))
"""

import logging
import subprocess
import sys
from pathlib import Path

logger = logging.getLogger(__name__)


def launch_notebook(path: Path) -> None:
    """Open *path* in Jupyter Notebook in a new browser tab.

    Tries ``jupyter notebook`` first, then ``python -m jupyter notebook``.
    Raises :class:`RuntimeError` with install hint if neither works.

    The call is non-blocking — the notebook server runs in the background.
    """
    path = path.resolve()
    if not path.exists():
        raise FileNotFoundError(f"Notebook not found: {path}")

    path_str = str(path)

    # Try #1: jupyter executable on PATH
    if _try_launch(["jupyter", "notebook", path_str]):
        logger.info(f"Opened notebook (jupyter): {path.name}")
        return

    # Try #2: python -m jupyter
    if _try_launch([sys.executable, "-m", "jupyter", "notebook", path_str]):
        logger.info(f"Opened notebook (python -m jupyter): {path.name}")
        return

    raise RuntimeError(
        "Cannot find Jupyter. Install with:\n"
        "  pip install notebook\n"
        "Then retry."
    )


def _try_launch(cmd: list) -> bool:
    """Attempt to spawn the command. Returns True on success, False if not found."""
    try:
        subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            shell=False,
        )
        return True
    except FileNotFoundError:
        return False
    except Exception as exc:
        logger.debug(f"Notebook launch attempt failed ({cmd[0]}): {exc}")
        return False
