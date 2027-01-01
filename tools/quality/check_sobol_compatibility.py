"""Test a prebuilt SciPy wheel in a fresh virtual environment."""

import argparse
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import venv


def run(args, cwd, env=None):
    print(f"Running: {args}", flush=True)
    subprocess.run(args, cwd=cwd, env=env, check=True)


def test_wheel(wheel_dir, numpy_requirement):
    wheels = sorted(wheel_dir.glob("scipy-*.whl"))
    if len(wheels) != 1:
        raise RuntimeError(f"Expected one SciPy wheel, found {wheels}")
    diagnostic = Path(__file__).with_name("diagnose_sobol_rank.py").resolve()
    with TemporaryDirectory(prefix="sobol-compat-") as directory:
        root = Path(directory)
        venv.EnvBuilder(with_pip=True).create(root / "venv")
        python = root / "venv" / (
            "Scripts/python.exe" if os.name == "nt" else "bin/python"
        )
        python = str(python)
        try:
            run([python, "-m", "pip", "install", "--upgrade", "pip"], root)
            # Install only binary distributions; a missing compatible NumPy
            # wheel is a failure, not an accidental extra source compilation.
            run([python, "-m", "pip", "install", "--only-binary=:all:",
                 numpy_requirement, "pytest", "pytest-timeout", "threadpoolctl",
                 "matplotlib"], root)
            run([python, "-m", "pip", "install", "--no-deps", str(wheels[0])], root)
            run([python, str(diagnostic)], root)
            # Use only the installed test files, not the unbuilt checkout.
            run([python, "-c", (
                "from pathlib import Path; import shutil, scipy; "
                "p = Path(scipy.__file__).parent / 'stats' / 'tests'; "
                "shutil.copy2(p / 'test_sobol_rank.py', Path.cwd()); "
                "shutil.copy2(p / 'test_sensitivity_analysis.py', Path.cwd())"
            )], root)
            env = dict(os.environ, PYTEST_DISABLE_PLUGIN_AUTOLOAD="1")
            run([python, "-m", "pytest", "-ra", "--import-mode=importlib",
                 "-p", "scipy.conftest", "-p", "pytest_timeout",
                 "--timeout=120", "test_sobol_rank.py",
                 "test_sensitivity_analysis.py"], root, env)
        except subprocess.CalledProcessError:
            # Fresh process, so even a failed import/re-import is diagnosed
            # without changing the original test exit code.
            subprocess.run([python, str(diagnostic), "--diagnose-only"],
                           cwd=root, check=False)
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel-dir", type=Path, required=True)
    parser.add_argument("--numpy", dest="numpy_requirement", required=True)
    args = parser.parse_args()
    test_wheel(args.wheel_dir.resolve(), args.numpy_requirement)


if __name__ == "__main__":
    main()
