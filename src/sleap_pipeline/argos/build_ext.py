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


def _extension_present() -> bool:
    """Return True if the compiled Cython extension file exists next to this module."""
    import glob
    # .so on Linux/macOS, .pyd on Windows — both may carry a platform tag
    patterns = [
        str(_THIS_DIR / "_motion_detect_cy*.so"),
        str(_THIS_DIR / "_motion_detect_cy*.pyd"),
    ]
    for pat in patterns:
        matches = glob.glob(pat)
        if matches:
            logger.info(f"Cython extension found: {matches[0]}")
            return True
    return False


def _is_importable() -> bool:
    """Return True if the Cython extension can be imported right now."""
    try:
        from sleap_pipeline.argos._motion_detect_cy import (  # noqa: F401
            check_motion_rgb,
        )
        return True
    except ImportError:
        return False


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

    The extension is compiled in a subprocess whose CWD is the ``src/``
    directory (parent of the ``sleap_pipeline`` package). This ensures
    that ``inplace=True`` resolves the output path correctly regardless
    of where the user invoked ``sleap-pipeline --build-ext`` from.

    Returns
    -------
    bool
        True if the build succeeded and the compiled file is present.
    """
    if not _PYX_FILE.exists():
        logger.error(f"Cython source not found: {_PYX_FILE}")
        return False

    # _THIS_DIR  = .../src/sleap_pipeline/argos/
    # _SRC_DIR   = .../src/            ← CWD for the build subprocess
    # inplace=True then writes to src/sleap_pipeline/argos/ which exists.
    _src_dir = _THIS_DIR.parent.parent

    # Small build script executed in the subprocess.
    # sys.argv[1] carries the absolute path to the .pyx file so we
    # do not need to embed it as a string literal in the script.
    _build_code = """\
import sys
import numpy
from Cython.Build import cythonize
from setuptools import Extension, Distribution
from setuptools.command.build_ext import build_ext

pyx_path = sys.argv[1]
ext = Extension(
    "sleap_pipeline.argos._motion_detect_cy",
    sources=[pyx_path],
    include_dirs=[numpy.get_include()],
)
exts = cythonize([ext], language_level="3", quiet=False)
dist = Distribution({"ext_modules": exts})
cmd = build_ext(dist)
cmd.inplace = True
cmd.ensure_finalized()
cmd.run()
"""

    print(f"  Build directory : {_src_dir}")
    print(f"  Source file     : {_PYX_FILE.name}")
    print()

    result = subprocess.run(
        [sys.executable, "-c", _build_code, str(_PYX_FILE)],
        cwd=str(_src_dir),
    )

    if result.returncode != 0:
        logger.warning(
            f"Cython build subprocess exited with code {result.returncode}")
        return False

    # Confirm the compiled file actually landed next to the .pyx
    return _extension_present()


def prompt_and_build() -> bool:
    """Check prerequisites, inform the user, and attempt to build.

    Returns
    -------
    bool
        True if the extension was built successfully, False if the
        user chose to continue without it or if the build failed.
    """
    # Already built? Check file existence first (avoids stale import cache)
    if _extension_present():
        try:
            from sleap_pipeline.argos._motion_detect_cy import (  # noqa: F401
                check_motion_rgb,
            )
            print("[OK] Cython motion detection extension already built and importable.")
            return True
        except ImportError:
            # File exists but can't be imported (wrong Python version, ABI mismatch)
            print("[!!] A compiled extension was found but could not be imported.")
            print("     It may have been built with a different Python version.")
            print("     Rebuilding...\n")
    elif _is_importable():
        print("[OK] Cython motion detection extension already available.")
        return True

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
        import glob
        built_files = (
            glob.glob(str(_THIS_DIR / "_motion_detect_cy*.so")) +
            glob.glob(str(_THIS_DIR / "_motion_detect_cy*.pyd"))
        )
        built = built_files[0] if built_files else "unknown path"
        print(f"\n[OK] Cython extension built successfully.")
        print(f"     File: {built}")
        print(f"     Motion detection will use accelerated C code.\n")
    else:
        print("\n[WARNING] Cython build failed.")
        print("          The pipeline will use pure-Python motion detection.")
        print("          This produces identical results, just slower.\n")
        print("  Common causes and fixes:")
        if sys.platform == "win32":
            print("  - Missing C compiler: install Visual Studio Build Tools")
            print("    https://visualstudio.microsoft.com/visual-cpp-build-tools/")
            print("    (select 'Desktop development with C++')")
        else:
            print("  - Missing C compiler: run  sudo apt install gcc  (or equivalent)")
        print("  - Outdated Cython: run  pip install --upgrade cython")
        print("  - Check the error output above for the specific cause.\n")

        try:
            answer = input("Continue with pure-Python fallback? [Y/n]: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            answer = "y"

        if answer in ("n", "no"):
            print("\nExiting. Fix the error above, then run:  sleap-pipeline --build-ext")
            sys.exit(1)

    return success


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    success = prompt_and_build()
    sys.exit(0 if success else 1)
