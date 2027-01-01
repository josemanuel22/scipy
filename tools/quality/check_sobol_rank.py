"""Quality gates for the fork's installed rank-based Sobol implementation."""

import doctest
import inspect
from pathlib import Path

from coverage import Coverage
from scipy import stats
from scipy.stats import _sensitivity_analysis


MIN_LINE_COVERAGE = 0.90


def check_function_coverage(cov, function):
    """Require coverage of the specific new function, not the whole module."""
    function = inspect.unwrap(function)
    filename = inspect.getsourcefile(function)
    lines, first = inspect.getsourcelines(function)
    _, statements, _, missing, _ = cov.analysis2(filename)
    relevant = set(statements) & set(range(first, first + len(lines)))
    if not relevant:
        raise RuntimeError(f"No executable lines found for {function.__qualname__}")
    missing = sorted(relevant & set(missing))
    ratio = (len(relevant) - len(missing)) / len(relevant)
    print(f"{function.__qualname__}: {ratio:.1%} line coverage")
    if ratio < MIN_LINE_COVERAGE:
        raise RuntimeError(f"Below {MIN_LINE_COVERAGE:.0%}: missing lines {missing}")


def main():
    if not Path(".coverage").is_file():
        raise RuntimeError("Run pytest with --cov before the quality gate.")
    cov = Coverage(data_file=".coverage")
    cov.load()
    for function in (stats.sobol_rank,
                     stats.sobol_knn,
                     _sensitivity_analysis._sobol_sample_data,
                     _sensitivity_analysis._sobol_centered_outputs,
                     _sensitivity_analysis._sobol_aggregate,
                     _sensitivity_analysis._sobol_knn_groups,
                     _sensitivity_analysis._sobol_knn_closed,
                     _sensitivity_analysis._sobol_rank_estimate,
                     _sensitivity_analysis.SobolRankResult.confidence_interval,
                     _sensitivity_analysis.SobolRankResult.subsample,
                     _sensitivity_analysis.SobolRankSubsampleResult.interval,
                     _sensitivity_analysis._sobol_rank_interval_from_samples):
        check_function_coverage(cov, function)

    # Run the actual public API examples from the installed build.
    finder = doctest.DocTestFinder()
    runner = doctest.DocTestRunner(optionflags=doctest.ELLIPSIS)
    for function in (stats.sobol_rank, stats.sobol_knn):
        for test in finder.find(function):
            runner.run(test)
    result = runner.summarize(verbose=True)
    if result.attempted == 0 or result.failed:
        raise RuntimeError("Sobol API doctest check failed")


if __name__ == "__main__":
    main()
