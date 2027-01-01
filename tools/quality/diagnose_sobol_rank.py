"""Report the exact installed numerical environment and verify the public API."""

import argparse
import importlib.metadata
import importlib.util
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import traceback


def command(args):
    print(f"Running: {args}", flush=True)
    return subprocess.run(args, check=False).returncode


def linked_libraries(paths):
    """Report linkage using the available native inspection tool."""
    if sys.platform.startswith("linux") and shutil.which("ldd"):
        for path in paths:
            command(["ldd", path])
    elif sys.platform == "darwin" and shutil.which("otool"):
        for path in paths:
            command(["otool", "-L", path])
    elif sys.platform == "win32":
        # dumpbin is not present on all Windows runner images.
        if shutil.which("dumpbin"):
            for path in paths:
                command(["dumpbin", "/DEPENDENTS", path])
        else:
            for package in ("numpy", "scipy"):
                spec = importlib.util.find_spec(package)
                if spec is not None and spec.origin is not None:
                    root = Path(spec.origin).parent.parent / f"{package}.libs"
                    print(f"{root}: {[p.name for p in root.glob('*.dll')]}")


def inspect_environment():
    print(f"Python: {sys.version}\nExecutable: {sys.executable}")
    print(f"Platform: {platform.platform()} ({platform.machine()})")
    print(f"Working directory: {Path.cwd()}")
    for path in sys.path:
        print(f"sys.path: {path}")
    for name in ("numpy", "scipy", "pytest", "pytest-cov", "threadpoolctl"):
        try:
            dist = importlib.metadata.distribution(name)
            print(f"{name}: {dist.version} ({dist.locate_file('')})")
        except importlib.metadata.PackageNotFoundError:
            print(f"{name}: not installed")
    for package in ("numpy", "scipy"):
        spec = importlib.util.find_spec(package)
        print(f"{package} import origin: {getattr(spec, 'origin', None)}")
    sys.stdout.flush()
    errors = []
    if command([sys.executable, "-m", "pip", "check"]):
        errors.append("pip check failed")
    try:
        import numpy as np
        import scipy
        from numpy._core import _multiarray_umath
        from scipy import stats
        from scipy.linalg import _fblas

        print(f"NumPy: {np.__version__}, {np.__file__}")
        print(f"SciPy: {scipy.__version__}, {scipy.__file__}")
        revision = scipy.version.git_revision
        print(f"SciPy Git revision: {revision}")
        expected_revision = os.environ.get("GITHUB_SHA")
        if expected_revision and revision != expected_revision:
            errors.append(
                f"Expected SciPy revision {expected_revision}, got {revision}"
            )
        print(f"NumPy binary extension: {_multiarray_umath.__file__}")
        print(f"SciPy BLAS extension: {_fblas.__file__}")
        np.show_config()
        scipy.show_config()
        np.show_runtime()
        linked_libraries([_multiarray_umath.__file__, _fblas.__file__])
        # n=2 cyclic ordering produces exactly -1 in this example.
        np.testing.assert_allclose(stats.sobol_rank([0., 1.], [3., 5.]), [-1.])
        print("Public sobol_rank import and numerical smoke test passed")
    except Exception as exc:
        traceback.print_exc()
        errors.append(f"Import, linkage, or API check failed: {exc}")
    for error in errors:
        print(f"ENVIRONMENT CHECK: {error}", file=sys.stderr, flush=True)
    return not errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--diagnose-only", action="store_true",
        help="report failures without replacing an earlier job error",
    )
    args = parser.parse_args()
    passed = inspect_environment()
    if not passed and not args.diagnose_only:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
