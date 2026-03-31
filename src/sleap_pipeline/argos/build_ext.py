"""Build script for optional Cython extensions.

Run directly to compile the Cython motion detection module::

    python -m sleap_pipeline.argos.build_ext

Or install the package with the ``[fast]`` extra::

    pip install sleap-tracking-pipeline[fast]

If Cython or a C compiler is not available, the pipeline falls back to
the pure-Python implementation automatically.
"""

import logging
import subprocess
import sys
from pathlib import Path

logger = logging.getLogger(__name__)

_THIS_DIR = Path(__file__).resolve().parent
_PYX_FILE = _THIS_DIR / "_motion_detect_cy.pyx"


def check_cython_available() -> bool:
    """Return True if Cython is importable."""
    try:
        import Cython  # noqa: F401
        return True
    except ImportError:
        return False


def check_compiler_available() -> bool:
    """Return True if a C compiler appears to be available."""
    import sysconfig
    cc = sysconfig.get_config_var("CC") or ""
    if cc:
        return True
    # On Windows, check for MSVC
    if sys.platform == "win32":
        try:
            result = subprocess.run(
                ["cl"], capture_output=True, timeout=5)
            return True
        except (FileNotFoundError, subprocess.TimeoutExpired):
            pass
        # Check for Visual Studio Build Tools via vswhere
        try:
            result = subprocess.run(
                ["where", "cl.exe"], capture_output=True, timeout=5)
            return result.returncode == 0
        except (FileNotFoundError, subprocess.TimeoutExpired):
            pass
    else:
        # Unix: check for gcc/cc
        for compiler in ("gcc", "cc", "clang"):
            try:
                result = subprocess.run(
                    [compiler, "--version"], capture_output=True, timeout=5)
                if result.returncode == 0:
                    return True
            except (FileNotFoundError, subprocess.TimeoutExpired):
                continue
    return False


def build_extension() -> bool:
    """Attempt to build the Cython extension in-place.

    Returns
    -------
    bool
        True if the build succeeded.
    """
    if not _PYX_FILE.exists():
        logger.error(f"Cython source not found: {_PYX_FILE}")
        return False

    try:
        import numpy
        from Cython.Build import cythonize
        from setuptools import Extension
        from setuptools.command.build_ext import build_ext

        ext = Extension(
            "sleap_pipeline.argos._motion_detect_cy",
            sources=[str(_PYX_FILE)],
            include_dirs=[numpy.get_include()],
        )

        # Use cythonize to convert .pyx -> .c and compile
        extensions = cythonize([ext], language_level="3")

        # Build in-place
        from distutils.core import Distribution
        dist = Distribution({"ext_modules": extensions})
        cmd = build_ext(dist)
        cmd.inplace = True
        cmd.ensure_finalized()
        cmd.run()

        logger.info("Cython extension built successfully")
        return True

    except Exception as exc:
        logger.warning(f"Cython build failed: {exc}")
        return False


def prompt_and_build() -> bool:
    """Check prerequisites, inform the user, and attempt to build.

    Returns
    -------
    bool
        True if the extension was built successfully, False if the
        user chose to continue without it or if the build failed.
    """
    # Already built?
    try:
        from sleap_pipeline.argos._motion_detect_cy import (  # noqa: F401
            check_motion_rgb,
        )
        print("[OK] Cython motion detection extension already available.")
        return True
    except ImportError:
        pass

    has_cython = check_cython_available()
    has_compiler = check_compiler_available()

    if not has_cython or not has_compiler:
        missing = []
        if not has_cython:
            missing.append("Cython (install with: pip install cython)")
        if not has_compiler:
            if sys.platform == "win32":
                missing.append(
                    "C compiler (install Visual Studio Build Tools: "
                    "https://visualstudio.microsoft.com/visual-cpp-build-tools/)")
            else:
                missing.append(
                    "C compiler (install with: sudo apt install gcc "
                    "or equivalent)")

        print("\n" + "=" * 65)
        print("OPTIONAL: Cython acceleration for motion detection")
        print("=" * 65)
        print(
            "\nThe pipeline can use a Cython-compiled motion detection\n"
            "module for ~3-5x faster video processing. To enable this,\n"
            "the following are needed but not currently available:\n")
        for m in missing:
            print(f"  - {m}")
        print(
            "\nWithout Cython, the pipeline uses an identical pure-Python\n"
            "implementation that produces the same results, just slower.\n")

        try:
            answer = input(
                "Continue without Cython acceleration? [Y/n]: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            answer = "y"

        if answer in ("n", "no"):
            print(
                "\nPlease install the missing prerequisites and try again.\n"
                "After installing, run:\n"
                "  python -m sleap_pipeline.argos.build_ext\n")
            sys.exit(1)
        else:
            print("Continuing with pure-Python motion detection.\n")
            return False

    # Both available — attempt to build
    print("\n" + "=" * 65)
    print("Building Cython motion detection extension...")
    print("=" * 65 + "\n")

    success = build_extension()

    if success:
        print("\n[OK] Cython extension built successfully.")
        print("     Motion detection will use accelerated C code.\n")
    else:
        print("\n[WARNING] Cython build failed.")
        print("          The pipeline will use pure-Python motion detection.")
        print("          This produces identical results, just slower.\n")

        try:
            answer = input("Continue anyway? [Y/n]: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            answer = "y"

        if answer in ("n", "no"):
            print("\nBuild failed. Please check the error above and try again.")
            sys.exit(1)

    return success


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    success = prompt_and_build()
    sys.exit(0 if success else 1)
