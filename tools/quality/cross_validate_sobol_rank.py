"""Cross-check the installed SciPy estimator using independent public APIs."""

import argparse
import importlib.metadata
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from scipy import stats
import scipy


RTOL = 2e-10
ATOL = 2e-12


def cases():
    """Deterministic paired samples with distinct inputs and nonconstant outputs."""
    yield "two_points", np.array([[0, 1], [1, 0]], dtype=float), np.array([3., 5.])
    yield (
        "cyclic_small",
        np.array([[3, 1], [0, 2], [2, 0], [1, 3]], dtype=float),
        np.array([3., 2., 4., 1.]),
    )

    rng = np.random.default_rng(20261231)
    x = rng.random((64, 4))
    y = x[:, 0] + 2*x[:, 1]
    yield "additive", x, y
    order = rng.permutation(len(x))
    yield "additive_permuted", x[order], y[order]

    x = rng.random((53, 5))
    y = np.column_stack((x[:, 0], x[:, 1]*x[:, 2], x[:, 3] - x[:, 4]))
    yield "multioutput", x, y

    x = rng.uniform(-np.pi, np.pi, (1024, 3))
    y = np.sin(x[:, 0]) + 7*np.sin(x[:, 1])**2 + 0.1*x[:, 2]**4*np.sin(x[:, 0])
    yield "ishigami", x, y

    x = rng.random((512, 10))
    a = np.arange(10)
    y = np.prod((np.abs(4*x-2) + a) / (1 + a), axis=1)
    yield "sobol_g", x, y


def openturns_indices(x, y):
    import openturns as ot

    input_sample = ot.Sample(x.tolist())
    output_sample = ot.Sample(y.tolist())
    algo = ot.RankSobolSensitivityAlgorithm(input_sample, output_sample)
    # Verify the variance convention used by the pinned version.
    np.testing.assert_allclose(
        np.asarray(output_sample.computeVariance()), np.var(y, axis=0, ddof=1),
        rtol=RTOL, atol=ATOL,
    )
    indices = np.array([list(algo.getFirstOrderIndices(j))
                        for j in range(y.shape[1])])
    aggregated = np.array(list(algo.getAggregatedFirstOrderIndices()))
    return indices, aggregated


def r_indices(x, y, directory):
    input_path = directory / "paired_sample.csv"
    output_path = directory / "r_indices.csv"
    np.savetxt(input_path, np.column_stack((x, y)), delimiter=",", fmt="%.17g")
    output_path.unlink(missing_ok=True)
    subprocess.run(
        [
            "Rscript", "--vanilla",
            str(Path(__file__).with_name("sobol_rank_reference.R")),
            str(input_path), str(x.shape[1]), str(output_path),
        ],
        check=True,
    )
    return np.loadtxt(output_path, delimiter=",", ndmin=2)


def reference_indices(backend, x, y, directory):
    if backend == "openturns":
        return openturns_indices(x, y)
    raw = r_indices(x, y, directory)
    # R has scalar-output estimates; reconstruct the aggregate independently
    # using the variance weights of the same sample.
    return raw, np.average(raw, axis=0, weights=np.var(y, axis=0, ddof=1))


def compare(expected, raw, n, label):
    """Compare after converting the external sample-variance convention."""
    expected = np.asarray(expected)
    raw = np.asarray(raw)
    if expected.shape != raw.shape:
        raise AssertionError(f"{label}: shapes {expected.shape} and {raw.shape}")
    if not np.all(np.isfinite(expected)) or not np.all(np.isfinite(raw)):
        raise AssertionError(f"{label}: nonfinite first-order index")
    corrected = raw * (n / (n - 1))
    np.testing.assert_allclose(
        corrected, expected, rtol=RTOL, atol=ATOL, err_msg=label,
    )
    return {
        "raw": raw.tolist(),
        "corrected": corrected.tolist(),
        "max_abs_error": float(np.max(np.abs(expected - corrected))),
    }


def reference_versions(backend):
    """Query only the reference implementation selected for this run."""
    if backend == "openturns":
        return {"openturns_version": importlib.metadata.version("openturns")}
    r_version = subprocess.check_output(
        [
            "Rscript", "--vanilla", "-e",
            'cat(R.version.string, "\\n", '
            'as.character(utils::packageVersion("sensitivity")), sep="")',
        ],
        text=True,
    ).splitlines()
    return {
        "r_version": r_version[0],
        "r_sensitivity_version": r_version[1],
    }


def compare_subsamples(backend, x, y, directory):
    """Use matched draws, not each library's different default CI procedure."""
    b, repetitions, seed = 17, 7, 741
    result = stats.sobol_rank(x, y, return_result=True)
    diagnostics = result.subsample(
        subsample_size=b, n_resamples=repetitions, rng=seed, aggregate=True,
    )
    componentwise = result.subsample(
        subsample_size=b, n_resamples=repetitions, rng=seed,
    )
    rng = np.random.default_rng(seed)
    point, aggregate = [], []
    for _ in range(repetitions):
        idx = rng.choice(len(x), size=b, replace=False)
        raw, raw_aggregate = reference_indices(backend, x[idx], y[idx], directory)
        point.append(raw)
        aggregate.append(raw_aggregate)
    raw_point = np.stack(point, axis=-1)
    raw_aggregate = np.stack(aggregate, axis=-1)
    checks = {
        "componentwise": compare(componentwise.subsampling_distribution,
                                 raw_point, b, f"{backend} subdraws"),
        "aggregated": compare(diagnostics.subsampling_distribution,
                              raw_aggregate, b, f"{backend} aggregated subdraws"),
    }
    # The raw external estimates have different denominators. Correct each
    # replicate at its own sample size before calculating the diagnostics.
    corrected = raw_aggregate * b/(b-1)
    _, raw_aggregate_full = reference_indices(backend, x, y, directory)
    full = raw_aggregate_full * len(x)/(len(x)-1)
    raw_std = np.std(corrected, axis=-1, ddof=1)
    diagnostics_ref = {
        "subsampling_standard_error": raw_std,
        "standard_error": np.sqrt(b/len(x))*raw_std,
        "bias": np.mean(corrected, axis=-1)-full,
    }
    for key, expected in diagnostics_ref.items():
        np.testing.assert_allclose(getattr(diagnostics, key), expected,
                                   rtol=RTOL, atol=ATOL, err_msg=key)
    # Compare reused intervals with quantiles calculated directly from
    # the normalized external draws, without calling the candidate estimator.
    errors = np.sqrt(b/len(x))*(corrected - full[:, None])
    interval_errors = {}
    for level in (0.90, 0.95, 0.99):
        for method in ("symmetric", "equal_tailed"):
            if method == "symmetric":
                radius = np.quantile(np.abs(errors), level, axis=-1)
                low, high = full-radius, full+radius
            else:
                alpha = 1-level
                q_low, q_high = np.quantile(errors, [alpha/2, 1-alpha/2], axis=-1)
                low, high = full-q_high, full-q_low
            ci = diagnostics.interval(level, method=method)
            np.testing.assert_allclose(ci.low, low, rtol=RTOL, atol=ATOL)
            np.testing.assert_allclose(ci.high, high, rtol=RTOL, atol=ATOL)
            interval_errors[f"{level}:{method}"] = float(max(
                np.max(np.abs(ci.low-low)), np.max(np.abs(ci.high-high)),
            ))
    return {
        "subsample_size": b,
        "n_resamples": repetitions,
        "checks": checks,
        "reused_interval_errors": interval_errors,
        "max_diagnostic_errors": {
            name: float(np.max(np.abs(getattr(diagnostics, name)-value)))
            for name, value in diagnostics_ref.items()
        },
    }


def run_validation(backend):
    report = {
        "backend": backend,
        "scipy_version": scipy.__version__,
        "scipy_git_revision": scipy.version.git_revision,
        "numpy_version": np.__version__,
        **reference_versions(backend),
        "rtol": RTOL,
        "atol": ATOL,
        "cases": [],
    }
    with TemporaryDirectory() as temp:
        for name, x, y in cases():
            n, d = x.shape
            y2 = y[:, None] if y.ndim == 1 else y
            result = stats.sobol_rank(x, y, return_result=True)
            expected = np.atleast_2d(result.first_order)
            raw, aggregate = reference_indices(backend, x, y2, Path(temp))
            row = {
                "case": name,
                "n": n,
                "d": d,
                "outputs": y2.shape[1],
                "normalization_factor": n / (n - 1),
                "scipy": expected.tolist(),
                "reference": compare(expected, raw, n, f"{name}: {backend}"),
                "aggregated": compare(result.aggregated_first_order, aggregate,
                                      n, f"{name}: aggregated {backend}"),
            }
            if name == "multioutput":
                row["matched_subsampling"] = compare_subsamples(
                    backend, x, y2, Path(temp),
                )
            report["cases"].append(row)
            error = row["reference"]["max_abs_error"]
            aggregate_error = row["aggregated"]["max_abs_error"]
            print(f"{name}: {backend} max error={error:.3g}, "
                  f"aggregated max error={aggregate_error:.3g}", flush=True)

    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("openturns", "r"), required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    report = run_validation(args.backend)
    args.report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"All {len(report['cases'])} {args.backend} cross-validation cases passed.")


if __name__ == "__main__":
    main()
