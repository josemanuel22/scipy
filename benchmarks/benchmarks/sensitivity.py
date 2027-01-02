"""Rank versus pick-freeze first-order Sobol' index benchmarks.

The base sample size n is a power of two for the Saltelli estimator.
"same_n" uses n rank observations versus n*(d+2) pick-freeze model
evaluations. "same_evaluations" gives both estimators n*(d+2) model
evaluations. In both cases the rank estimator uses IID uniform inputs
and the existing SciPy estimator uses scrambled quasi-Monte Carlo
inputs. The latter also computes total-order indices.

Timing the estimators on precomputed outputs excludes model evaluations
and sample generation; end-to-end timings include both. The accuracy
benchmark measures first-order RMSE over independent repetitions with
the same evaluation budget, not the same base sample size.

The target-cost benchmark estimates the smallest tested budget giving
an empirical RMSE at or below 0.01, 0.005 or 0.001. The grid consists of
power-of-two Saltelli base sizes from 64 to 16384, with the corresponding
matched evaluation budgets for the rank estimator. No interpolation
or extrapolation is used. A target that is not reached is recorded as
NaN for its cost, with a separate indicator and the maximum tested
budget. The estimates are based on 16 independent repetitions per
budget; they are not guarantees of the population RMSE.
"""

import numpy as np

from .common import Benchmark, safe_import

with safe_import():
    from scipy import stats


def _check_method(method):
    name = "sobol_rank" if method == "rank" else "sobol_indices"
    if not hasattr(stats, name):
        raise NotImplementedError(f"{name} is unavailable")


def _additive(x):
    weights = np.arange(1, x.shape[0] + 1)[:, None] / x.shape[0]
    return np.sum(weights * x, axis=0)


def _trigonometric(x):
    # A more costly, vectorized model (no artificial sleeps).
    weights = np.arange(1, x.shape[0] + 1)[:, None] / x.shape[0]
    y = np.zeros(x.shape[1])
    for k in range(1, 9):
        y += np.sum(weights * np.sin(k * np.pi * x), axis=0) / k
    return y


def _rank_size(d, n, budget):
    return n if budget == "same_n" else n * (d + 2)


def _estimate(method, dists, n, rank_n, model, rng):
    if method == "rank":
        x = rng.random((rank_n, len(dists)))
        return stats.sobol_rank(x, model(x.T))
    return stats.sobol_indices(func=model, n=n, dists=dists,
                               rng=rng).first_order


def _pick_freeze_data(d, n, model, rng):
    # Recreate a valid Saltelli design for unit-uniform inputs, so
    # timing with precomputed evaluations uses the public dict API.
    A, B = stats.qmc.Sobol(2*d, rng=rng).random(n).T.reshape(2, d, n)
    f_A = model(A)[None, :]
    f_B = model(B)[None, :]
    f_AB = np.empty((d, 1, n))
    for i in range(d):
        AB = A.copy()
        AB[i] = B[i]
        f_AB[i, 0] = model(AB)
    return dict(f_A=f_A, f_B=f_B, f_AB=f_AB)


class SobolIndexCost(Benchmark):
    param_names = ["method", "d", "n", "budget"]
    params = [
        ["rank", "pick_freeze"],
        [3, 10, 30],
        [256, 1024],
        ["same_n", "same_evaluations"],
    ]

    def setup(self, method, d, n, budget):
        _check_method(method)
        self.dists = [stats.uniform()] * d
        self.rank_n = _rank_size(d, n, budget)
        rng = np.random.default_rng(92148)
        # Exclude one-time loading of direction numbers from the timing.
        if method == "pick_freeze":
            stats.qmc.Sobol(1, rng=np.random.default_rng(0))
            self.data = _pick_freeze_data(d, n, _additive, rng)
        else:
            self.x = rng.random((self.rank_n, d))
            self.y = _additive(self.x.T)

    def time_end_to_end(self, method, d, n, budget):
        _estimate(method, self.dists, n, self.rank_n, _additive,
                  np.random.default_rng(1724))

    def time_end_to_end_trigonometric(self, method, d, n, budget):
        _estimate(method, self.dists, n, self.rank_n, _trigonometric,
                  np.random.default_rng(1724))

    def time_precomputed(self, method, d, n, budget):
        if method == "rank":
            stats.sobol_rank(self.x, self.y)
        else:
            stats.sobol_indices(func=self.data, n=n)

    def track_model_evaluations(self, method, d, n, budget):
        evaluations = 0

        def counted_model(x):
            nonlocal evaluations
            evaluations += x.shape[1]
            return _additive(x)

        _estimate(method, self.dists, n, self.rank_n, counted_model,
                  np.random.default_rng(1724))
        return evaluations

    track_model_evaluations.unit = "evaluations"


def _accuracy_problem(problem):
    if problem == "additive":
        d = 10
        weights = np.arange(1, d + 1)
        return d, _additive, weights**2 / np.sum(weights**2)

    if problem == "ishigami":
        a, b = 7, 0.1

        def model(x):
            x = 2*np.pi*x - np.pi
            return np.sin(x[0]) + a*np.sin(x[1])**2 + b*x[2]**4*np.sin(x[0])

        var = 0.5 + a*a/8 + b*np.pi**4/5 + b*b*np.pi**8/18
        first = np.array([0.5 + b*np.pi**4/5 + b*b*np.pi**8/50,
                          a*a/8, 0.0]) / var
        return 3, model, first

    # Sobol' g-function: a multiplicative model with interactions.
    d = 20
    a = np.arange(d)[:, None] / 2

    def model(x):
        return np.prod((np.abs(4*x - 2) + a) / (1 + a), axis=0)

    v = 1 / (3*(1 + a[:, 0])**2)
    return d, model, v / (np.prod(1 + v) - 1)


class SobolIndexAccuracy(Benchmark):
    param_names = ["method", "problem", "n"]
    params = [
        ["rank", "pick_freeze"],
        ["additive", "ishigami", "g_function"],
        [256, 1024, 4096],
    ]

    def setup(self, method, problem, n):
        _check_method(method)
        d, self.model, self.truth = _accuracy_problem(problem)
        self.dists = [stats.uniform()] * d

    def track_rmse(self, method, problem, n):
        return _first_order_rmse(method, self.dists, n, self.model, self.truth)


def _first_order_rmse(method, dists, n, model, truth):
    rank_n = n * (len(dists) + 2)
    squared_errors = []
    for seed in range(16):
        rng = np.random.default_rng(220726 + seed)
        indices = _estimate(method, dists, n, rank_n, model, rng)
        squared_errors.append((indices - truth)**2)
    return np.sqrt(np.mean(squared_errors))


def _evaluations_for_target(budgets, errors, target):
    # The empirical RMSE can be nonmonotone, so use the first tested
    # budget satisfying the threshold rather than interpolating a curve.
    hits = np.flatnonzero(errors <= target)
    return int(budgets[hits[0]]) if hits.size else np.nan


class SobolIndexTargetCost(Benchmark):
    param_names = ["method", "problem", "target_rmse"]
    params = [
        ["rank", "pick_freeze"],
        ["additive", "ishigami", "g_function"],
        [0.01, 0.005, 0.001],
    ]

    def setup_cache(self):
        # Reuse each RMSE curve across all three targets and metrics.
        ns = 2**np.arange(6, 15)
        curves = {}
        for method in self.params[0]:
            try:
                _check_method(method)
            except NotImplementedError:
                continue
            for problem in self.params[1]:
                d, model, truth = _accuracy_problem(problem)
                dists = [stats.uniform()] * d
                errors = np.array([
                    _first_order_rmse(method, dists, int(n), model, truth)
                    for n in ns
                ])
                budgets = ns * (d + 2)
                curves[method, problem] = (budgets, errors)
        return curves

    setup_cache.timeout = 300

    def setup(self, curves, method, problem, target_rmse):
        _check_method(method)
        self.budgets, self.errors = curves[method, problem]

    def track_evaluations_to_target(self, curves, method, problem, target_rmse):
        return _evaluations_for_target(self.budgets, self.errors, target_rmse)

    track_evaluations_to_target.unit = "evaluations"

    def track_target_reached(self, curves, method, problem, target_rmse):
        return int(np.any(self.errors <= target_rmse))

    def track_budget_limit(self, curves, method, problem, target_rmse):
        return int(self.budgets[-1])

    track_budget_limit.unit = "evaluations"

    def track_rmse_at_limit(self, curves, method, problem, target_rmse):
        return float(self.errors[-1])


class SobolRankIntervalCoverage(Benchmark):
    """Descriptive marginal coverage of nominal 95% subsampling intervals."""

    param_names = ["method", "problem", "n"]
    params = [
        ["symmetric", "equal_tailed"],
        ["additive", "ishigami"],
        [1024, 4096],
    ]

    def setup_cache(self):
        # Skip revisions without the result object.
        try:
            stats.sobol_rank(np.arange(5), np.arange(5), return_result=True)
        except (AttributeError, TypeError):
            return {}

        results = {}
        for method in self.params[0]:
            for problem in self.params[1]:
                d, model, truth = _accuracy_problem(problem)
                for n in self.params[2]:
                    covered, widths = [], []
                    for rep in range(64):
                        rng = np.random.default_rng(81530 + rep)
                        x = rng.random((n, d))
                        y = model(x.T)
                        res = stats.sobol_rank(x, y, return_result=True)
                        ci = res.confidence_interval(method=method,
                                                     n_resamples=199, rng=rng)
                        # Undefined intervals do not cover the parameter.
                        covered.append((ci.low <= truth) & (truth <= ci.high))
                        widths.append(ci.high - ci.low)
                    results[method, problem, n] = (
                        np.mean(covered, axis=0), np.asarray(widths))
        return results

    setup_cache.timeout = 300

    def setup(self, results, method, problem, n):
        if (method, problem, n) not in results:
            raise NotImplementedError("Subsampling confidence intervals unavailable")
        self.coverage, self.widths = results[method, problem, n]

    def track_mean_marginal_coverage(self, results, method, problem, n):
        return float(np.mean(self.coverage))

    def track_worst_marginal_coverage(self, results, method, problem, n):
        return float(np.min(self.coverage))

    def track_mean_width(self, results, method, problem, n):
        return float(np.nanmean(self.widths))

    def track_fraction_defined(self, results, method, problem, n):
        return float(np.mean(np.isfinite(self.widths)))



class SobolRankSubsamplingCost(Benchmark):
    """Cost of uncertainty diagnostics on vector-valued responses."""

    params = ([256, 4096], [1, 8], [False, True])
    param_names = ["n", "outputs", "aggregate"]
    timeout = 120

    def setup(self, n, outputs, aggregate):
        rng = np.random.default_rng(951)
        x = rng.random((n, 4))
        y = rng.normal(size=(n, outputs)) + x[:, :1]
        try:
            self.result = stats.sobol_rank(x, y, return_result=True)
        except AttributeError as exc:
            raise NotImplementedError("Rank Sobol estimator unavailable") from exc
        if not hasattr(self.result, "subsample"):
            raise NotImplementedError("Subsampling diagnostics unavailable")
        self.diagnostics = self.result.subsample(
            n_resamples=99, aggregate=aggregate, rng=42,
        )

    def time_subsample(self, n, outputs, aggregate):
        self.result.subsample(n_resamples=99, aggregate=aggregate, rng=42)

    def peakmem_subsample(self, n, outputs, aggregate):
        self.result.subsample(n_resamples=99, aggregate=aggregate, rng=42)

    def time_reuse_three_interval_levels(self, n, outputs, aggregate):
        if not hasattr(self.diagnostics, "interval"):
            raise NotImplementedError("Interval reuse unavailable")
        for level in (0.90, 0.95, 0.99):
            self.diagnostics.interval(level)

    def time_recompute_three_interval_levels(self, n, outputs, aggregate):
        for level in (0.90, 0.95, 0.99):
            self.result.confidence_interval(
                level, n_resamples=99, aggregate=aggregate, rng=42,
            )


def _knn_comparison_problem(problem):
    if problem == "ishigami":
        d, model, first = _accuracy_problem("ishigami")
        return d, model, first, np.array([1-first[1], first[1], 1-sum(first)])
    # Centered unit-variance uniform inputs; one two-way interaction.
    def model(x):
        z = np.sqrt(12)*(x - 0.5)
        return z[0]*z[1] + z[2]

    return 3, model, np.array([0., 0., 0.5]), np.full(3, 0.5)


class SobolKNNComparison(Benchmark):
    """First and total-order error at identical model evaluation budgets."""

    param_names = ["method", "problem", "n"]
    params = [["knn", "pick_freeze"], ["interaction", "ishigami"], [256, 1024]]

    def setup(self, method, problem, n):
        if not hasattr(stats, "sobol_knn"):
            raise NotImplementedError("Nearest-neighbor Sobol estimator unavailable")
        d, self.model, self.first, self.total = _knn_comparison_problem(problem)
        self.dists = [stats.uniform()] * d
        self.budget = n*(d + 2)
        stats.qmc.Sobol(1, rng=np.random.default_rng(0))

    def _estimate(self, method, n, seed):
        rng = np.random.default_rng(seed)
        if method == "knn":
            x = rng.random((self.budget, len(self.dists)))
            res = stats.sobol_knn(x, self.model(x.T), n_neighbors=3,
                                  total_order=True)
            return res.closed, res.total_order
        res = stats.sobol_indices(func=self.model, n=n, dists=self.dists, rng=rng)
        return res.first_order, res.total_order

    def time_end_to_end(self, method, problem, n):
        self._estimate(method, n, 84214)

    def peakmem_end_to_end(self, method, problem, n):
        self._estimate(method, n, 84214)

    def track_rmse_first_order(self, method, problem, n):
        errors = [(self._estimate(method, n, seed)[0]-self.first)**2
                  for seed in range(16)]
        return float(np.sqrt(np.mean(errors)))

    def track_rmse_total_order(self, method, problem, n):
        errors = [(self._estimate(method, n, seed)[1]-self.total)**2
                  for seed in range(16)]
        return float(np.sqrt(np.mean(errors)))

    def track_model_evaluations(self, method, problem, n):
        return self.budget

    track_model_evaluations.unit = "evaluations"


class SobolKNNGroupCost(Benchmark):
    """Tree query cost for closed groups of different sizes."""

    param_names = ["n", "group_size", "n_neighbors"]
    params = [[1024, 4096], [1, 2, 4], [1, 5]]

    def setup(self, n, group_size, n_neighbors):
        if not hasattr(stats, "sobol_knn"):
            raise NotImplementedError("Nearest-neighbor Sobol estimator unavailable")
        rng = np.random.default_rng(674)
        self.x = rng.random((n, 5))
        self.y = self.x[:, 0]*self.x[:, 1] + self.x[:, 2]
        self.groups = [tuple(range(group_size))]

    def time_group(self, n, group_size, n_neighbors):
        stats.sobol_knn(self.x, self.y, groups=self.groups,
                        n_neighbors=n_neighbors, total_order=False)

    def peakmem_group(self, n, group_size, n_neighbors):
        stats.sobol_knn(self.x, self.y, groups=self.groups,
                        n_neighbors=n_neighbors, total_order=False)
