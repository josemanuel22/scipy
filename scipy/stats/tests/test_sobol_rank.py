import numpy as np
from numpy.testing import (assert_allclose, assert_array_equal, assert_equal,
                           assert_raises)
import pytest
from scipy import stats
from scipy.stats import ConstantInputWarning, DegenerateDataWarning


def _reference(x, y):
    """Literal form of the cyclic estimator, for well-scaled small data."""
    n = len(y)
    order = np.argsort(x)
    mean = np.mean(y)
    products = [y[order[j]] * y[order[(j+1) % n]] for j in range(n)]
    return (np.mean(products) - mean**2) / (np.mean(y*y) - mean**2)


def test_formula_and_cyclic_boundary():
    x = np.array([3, 0, 2, 1])
    y = np.array([3, 2, 4, 1])
    assert_allclose(stats.sobol_rank(x, y), [_reference(x, y)])
    # Sorted outputs [2, 1, 4, 3], cyclic centered product sum = -1.
    assert_allclose(stats.sobol_rank(x, y), [-0.2])


def test_row_permutation_invariance():
    rng = np.random.default_rng(413)
    x = rng.random((100, 4))
    y = rng.normal(size=100)
    p = rng.permutation(100)
    assert_allclose(stats.sobol_rank(x[p], y[p]), stats.sobol_rank(x, y),
                    rtol=0, atol=1e-14)


def test_monotonic_input_transformations():
    rng = np.random.default_rng(734)
    x = rng.random((100, 3))
    y = rng.normal(size=100)
    transformed = np.column_stack((np.exp(x[:, 0]), -x[:, 1], x[:, 2]**3))
    assert_allclose(stats.sobol_rank(transformed, y), stats.sobol_rank(x, y),
                    rtol=0, atol=1e-14)


def test_output_affine_invariance():
    rng = np.random.default_rng(524)
    x = rng.random((100, 3))
    y = rng.integers(-10, 11, size=100).astype(float)
    ref = stats.sobol_rank(x, y)
    assert_allclose(stats.sobol_rank(x, y + 1e15), ref, atol=1e-14)
    assert_allclose(stats.sobol_rank(x, -y * 1e200), ref, atol=1e-14)
    assert_allclose(stats.sobol_rank(x, y * 1e-300), ref, atol=1e-14)


def test_overflow_safe_centering():
    x = [2, 0, 1, 3]
    y = np.array([-1., 1., -0.5, 0.5])
    ref = stats.sobol_rank(x, y)
    with np.errstate(over='raise', invalid='raise', divide='raise'):
        assert_allclose(stats.sobol_rank(x, 1e308 * y), ref, atol=1e-14)


def test_large_integer_observations():
    x = np.array([3, 0, 2, 1], dtype=np.uint64)
    y = np.array([3, 2, 4, 1], dtype=np.int64)
    ref = stats.sobol_rank(x, y)
    assert_allclose(stats.sobol_rank(x + np.uint64(2**63), y + 2**60), ref)
    assert_allclose(stats.sobol_rank(x, y - 2**60), ref)
    assert_allclose(stats.sobol_rank(x, y.astype(np.uint64) + np.uint64(2**63)),
                    ref)


def test_additive_model():
    rng = np.random.default_rng(42)
    x = rng.random((20_000, 3))
    y = x[:, 0] + 2*x[:, 1]
    assert_allclose(stats.sobol_rank(x, y), [0.2, 0.8, 0.0],
                    rtol=0, atol=0.03)


def test_ishigami():
    rng = np.random.default_rng(573)
    x = rng.uniform(-np.pi, np.pi, size=(50_000, 3))
    y = np.sin(x[:, 0]) + 7*np.sin(x[:, 1])**2 + (
        0.1*x[:, 2]**4*np.sin(x[:, 0])
    )
    a, b = 7, 0.1
    variance = 0.5 + a*a/8 + b*np.pi**4/5 + b*b*np.pi**8/18
    first = np.array([0.5 + b*np.pi**4/5 + b*b*np.pi**8/50,
                      a*a/8, 0.0]) / variance
    assert_allclose(stats.sobol_rank(x, y), first, rtol=0, atol=0.025)


def test_multioutput():
    rng = np.random.default_rng(605)
    x = rng.random((200, 3))
    y = np.column_stack((x[:, 0], x[:, 1], x[:, 0] + x[:, 2]))
    res = stats.sobol_rank(x, y)
    assert_equal(res.shape, (3, 3))
    assert_allclose(res, [stats.sobol_rank(x, col) for col in y.T])
    assert_equal(stats.sobol_rank(x, y[:, :1]).shape, (1, 3))


def test_negative_estimate_not_clipped():
    # The cyclic correlation of two distinct output values is -1.
    assert_allclose(stats.sobol_rank([1, 2], [3, 5]), [-1])


def test_constant_output():
    x = np.arange(6).reshape(3, 2)
    y = np.column_stack(([1, 1, 1], [1, 2, 3]))
    with pytest.warns(ConstantInputWarning):
        res = stats.sobol_rank(x, y)
    assert_equal(res[0], [np.nan, np.nan])
    assert_allclose(res[1], stats.sobol_rank(x, y[:, 1]))


def test_output_ties_allowed():
    x, y = np.arange(4), np.array([0, 0, 1, 1])
    assert_allclose(stats.sobol_rank(x, y), [_reference(x, y)])


def test_input_ties_random_order():
    x = np.array([0, 1, 0, 1, 0, 2, 2, 1])
    y = np.array([3., 1., 5., 8., 2., 6., 4., 7.])
    priorities = np.random.default_rng(42).permutation(len(x))
    order = np.lexsort((priorities, x))
    for k in (1, 3):
        for cyclic in (True, False):
            expected = _lag_reference(np.argsort(order), y, k, cyclic)
            actual = stats.sobol_rank(x, y, rng=42, n_lags=k, cyclic=cyclic)
            assert_allclose(actual, [expected], atol=1e-14)
            assert_array_equal(actual, stats.sobol_rank(
                x, y, rng=np.random.default_rng(42), n_lags=k, cyclic=cyclic))


def test_input_ties_discrete_mixed_and_multioutput():
    rng = np.random.default_rng(914)
    b = rng.integers(0, 2, size=20_000)
    u = rng.random(len(b))
    mixed = np.where(b == 0, 0., u)
    x = np.column_stack((b, u, mixed))
    y = np.column_stack((u, b, mixed))
    res = stats.sobol_rank(x, y, rng=12, n_lags=3)
    assert_allclose(res[:, :2], [[0, 1], [1, 0], [.6, .2]], atol=.05)
    assert_allclose(res[2, 2], 1, atol=.02)
    for i, yi in enumerate(y.T):
        assert_allclose(res[i], stats.sobol_rank(x, yi, rng=12, n_lags=3),
                        atol=1e-14)


def test_input_ties_subsampling_priorities_and_workers():
    from concurrent.futures import ThreadPoolExecutor

    rng = np.random.default_rng(794)
    x = rng.integers(0, 3, size=(50, 2))
    y = rng.normal(size=len(x))
    res = stats.sobol_rank(x, y, rng=42, n_lags=3, return_result=True)
    draws = res.subsample(n_resamples=11, subsample_size=17, rng=5, batch=3)
    rng = np.random.default_rng(42)
    priorities = [rng.permutation(len(x)) for _ in range(x.shape[1])]
    rng = np.random.default_rng(5)
    expected = []
    for _ in range(11):
        idx = rng.choice(len(x), size=17, replace=False)
        orders = [np.lexsort((keys[idx], col[idx]))
                  for keys, col in zip(priorities, x.T)]
        expected.append([_lag_reference(np.argsort(order), y[idx], 3, False)
                         for order in orders])
    assert_allclose(draws.subsampling_distribution, np.array(expected).T,
                    atol=1e-14)
    with ThreadPoolExecutor(2) as executor:
        parallel = res.subsample(n_resamples=11, subsample_size=17, rng=5,
                                 batch=5, workers=executor.map)
    assert_array_equal(draws.subsampling_distribution,
                       parallel.subsampling_distribution)


def test_rank_rng_unused_without_ties():
    x = np.arange(10)
    y = x**2
    rng = np.random.default_rng(42)
    state = rng.bit_generator.state
    assert_array_equal(stats.sobol_rank(x, y, rng=rng),
                       stats.sobol_rank(x, y))
    assert_equal(rng.bit_generator.state, state)


def test_input_arrays_unchanged():
    x = np.array([[2, 1], [0, 3], [1, 2]])
    y = np.array([3., 1., 2.])
    xc, yc = x.copy(), y.copy()
    stats.sobol_rank(x, y)
    assert_array_equal(x, xc)
    assert_array_equal(y, yc)


def test_invalid_input():
    for x, y in [([], []), ([1], [1]), ([1, 2], [1]),
                 (np.ones((2, 0)), [1, 2]), ([1, 2], np.ones((2, 0))),
                 (1, 2), (np.ones((2, 2, 2)), [1, 2]),
                 ([1, np.nan], [1, 2]), ([1, 2], [1, np.inf]),
                 ([1, 2], [1+1j, 2+1j]), (['a', 'b'], [1, 2])]:
        with assert_raises(ValueError):
            stats.sobol_rank(x, y)


def test_confidence_interval_reference():
    rng = np.random.default_rng(1284)
    x = rng.random((50, 2))
    y = rng.normal(size=50)
    b, B, confidence = 15, 41, 0.9
    res = stats.sobol_rank(x, y, return_result=True)
    ref = np.array([_reference(col, y) for col in x.T])
    assert_allclose(res.first_order, ref, atol=1e-14)
    ci = res.confidence_interval(confidence, method="equal_tailed",
                                 n_resamples=B, subsample_size=b, rng=391)
    rng = np.random.default_rng(391)
    subsamples = []
    for _ in range(B):
        idx = rng.choice(len(y), size=b, replace=False)
        subsamples.append([_reference(col[idx], y[idx]) for col in x.T])
    errors = np.sqrt(b/len(y)) * (np.asarray(subsamples) - ref)
    qlo, qhi = np.quantile(errors, [0.05, 0.95], axis=0)
    assert_allclose(ci.low, ref - qhi, atol=1e-14)
    assert_allclose(ci.high, ref - qlo, atol=1e-14)

    symmetric = res.confidence_interval(confidence, n_resamples=B,
                                        subsample_size=b, rng=391)
    radius = np.quantile(np.abs(errors), confidence, axis=0)
    assert_allclose(symmetric.low, ref - radius, atol=1e-14)
    assert_allclose(symmetric.high, ref + radius, atol=1e-14)


def test_confidence_interval_multioutput():
    rng = np.random.default_rng(838)
    x = rng.random((100, 3))
    y = rng.normal(size=(100, 2))
    res = stats.sobol_rank(x, y, return_result=True)
    ci = res.confidence_interval(n_resamples=41, rng=975)
    assert_equal(ci.low.shape, (2, 3))
    assert_equal(ci.high.shape, (2, 3))
    for j in range(2):
        single = stats.sobol_rank(x, y[:, j], return_result=True)
        other = single.confidence_interval(n_resamples=41, rng=975)
        assert_allclose(ci.low[j], other.low, atol=1e-14)
        assert_allclose(ci.high[j], other.high, atol=1e-14)


def test_confidence_interval_result_opt_in():
    rng = np.random.default_rng(1243)
    x = rng.random((100, 2))
    y = rng.normal(size=100)
    expected = stats.sobol_rank(x, y)
    assert isinstance(expected, np.ndarray)
    res = stats.sobol_rank(x, y, return_result=True)
    assert_allclose(res.first_order, expected)
    reference = res.confidence_interval(n_resamples=31, rng=311)
    # Subsequent changes to caller-owned data do not change the interval.
    x[:] = 0
    y[:] = 0
    ci = res.confidence_interval(n_resamples=31, rng=311)
    assert_array_equal(ci.low, reference.low)
    assert_array_equal(ci.high, reference.high)


def test_confidence_interval_default_subsample_size():
    rng = np.random.default_rng(954)
    x = rng.random((100, 2))
    y = rng.normal(size=100)
    res = stats.sobol_rank(x, y, return_result=True)
    reference = res.confidence_interval(n_resamples=31,
                                        subsample_size=int(len(x)**0.7),
                                        rng=321)
    ci = res.confidence_interval(n_resamples=31, rng=np.random.default_rng(321))
    assert_array_equal(ci.low, reference.low)
    assert_array_equal(ci.high, reference.high)


def test_confidence_interval_affine_invariance():
    rng = np.random.default_rng(674)
    x = rng.random((100, 2))
    y = rng.integers(-10, 11, size=100)
    ref = stats.sobol_rank(x, y, return_result=True)
    # The result must retain the original large integer observations.
    transformed = stats.sobol_rank(x, y + 2**60, return_result=True)
    ci = ref.confidence_interval(n_resamples=41, rng=913)
    other = transformed.confidence_interval(n_resamples=41, rng=913)
    assert_allclose(ci.low, other.low, atol=1e-14)
    assert_allclose(ci.high, other.high, atol=1e-14)


def test_confidence_interval_degenerate():
    rng = np.random.default_rng(195)
    x = rng.random((40, 2))
    y = np.column_stack((np.ones(40), rng.normal(size=40)))
    with pytest.warns(ConstantInputWarning):
        res = stats.sobol_rank(x, y, return_result=True)
    with pytest.warns(DegenerateDataWarning):
        ci = res.confidence_interval(n_resamples=31, rng=871)
    assert_equal(ci.low[0], [np.nan, np.nan])
    assert_equal(ci.high[0], [np.nan, np.nan])
    assert np.all(np.isfinite(ci.low[1]))
    assert np.all(ci.low[1] <= ci.high[1])

    # The full response is nonconstant, but some subsamples are constant.
    z = np.zeros(40)
    z[0] = 1
    res = stats.sobol_rank(x, z, return_result=True)
    with pytest.warns(DegenerateDataWarning):
        ci = res.confidence_interval(n_resamples=31, subsample_size=4, rng=871)
    assert_equal(ci.low, [np.nan, np.nan])
    assert_equal(ci.high, [np.nan, np.nan])


def test_confidence_interval_validation():
    x = np.arange(10)
    y = x**2
    res = stats.sobol_rank(x, y, return_result=True)
    for kwargs in [dict(confidence_level=0), dict(confidence_level=1),
                   dict(confidence_level=np.nan), dict(n_resamples=1),
                   dict(n_resamples=2.5), dict(subsample_size=3),
                   dict(subsample_size=10), dict(subsample_size=6.5),
                   dict(method="unknown")]:
        with assert_raises(ValueError):
            res.confidence_interval(**kwargs)
    with assert_raises(ValueError):
        stats.sobol_rank(x, y, return_result="yes")
    res = stats.sobol_rank(x[:4], y[:4], return_result=True)
    with assert_raises(ValueError):
        res.confidence_interval()



def test_rank_model_evaluated_once():
    rng = np.random.default_rng(42)
    x = rng.random((100, 3))
    calls = []

    def model(z):
        calls.append(z.shape)
        return np.column_stack((z[:, 0], 2*z[:, 1]))

    res = stats.sobol_rank(x, model=model, return_result=True)
    y = np.column_stack((x[:, 0], 2*x[:, 1]))
    assert_allclose(res.first_order, stats.sobol_rank(x, y))
    res.subsample(n_resamples=10, rng=3)
    assert_equal(calls, [(100, 3)])
    assert_allclose(stats.sobol_rank(x[:, 0], model=lambda z: z[:, 0]),
                    stats.sobol_rank(x[:, 0], x[:, 0]))
    with pytest.raises(ValueError):
        stats.sobol_rank(x)
    with pytest.raises(ValueError):
        stats.sobol_rank(x, y, model=model)
    with pytest.raises(ValueError):
        stats.sobol_rank(x, model=42)
    with pytest.raises(ValueError):
        stats.sobol_rank(x, model=lambda z: z[:-1])


def test_aggregated_rank_weighted_formula():
    rng = np.random.default_rng(87)
    x = rng.random((81, 3))
    y = np.column_stack((x[:, 0], 3*x[:, 1], x[:, 0]*x[:, 2]))
    res = stats.sobol_rank(x, y, return_result=True)
    expected = np.average(res.first_order, weights=np.var(y, axis=0), axis=0)
    assert_allclose(res.aggregated_first_order, expected, atol=1e-14)
    # Orthogonal output changes preserve the trace-based index.
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    other = stats.sobol_rank(x, y @ q, return_result=True)
    assert_allclose(other.aggregated_first_order, expected, atol=1e-14)
    assert_allclose(stats.sobol_rank(x, y[:, 0], return_result=True)
                    .aggregated_first_order, res.first_order[0])


def test_aggregated_rank_extreme_scales_and_constants():
    x = np.arange(12.).reshape(6, 2)
    y = np.column_stack(([-1., 1., -0.5, 0.3, 0.9, -0.8],
                         [0.2, 0.4, -0.3, 0.6, -0.9, 0.1]))
    reference = stats.sobol_rank(x, y, return_result=True).aggregated_first_order
    scaled = y * np.finfo(float).max
    with np.errstate(over="raise", invalid="raise"):
        actual = stats.sobol_rank(x, scaled, return_result=True)
    assert_allclose(actual.aggregated_first_order, reference, atol=2e-13)
    with pytest.warns(ConstantInputWarning):
        actual = stats.sobol_rank(
            x, np.column_stack((y, np.ones(len(x)))), return_result=True,
        )
    assert_allclose(actual.aggregated_first_order, reference, atol=1e-14)
    with pytest.warns(ConstantInputWarning):
        all_constant = stats.sobol_rank(x, np.ones((len(x), 2)), return_result=True)
    assert np.all(np.isnan(all_constant.aggregated_first_order))


def test_subsampling_diagnostics_against_direct_calls():
    rng = np.random.default_rng(941)
    x = rng.random((70, 4))
    y = np.column_stack((rng.normal(size=70), x[:, 2]))
    res = stats.sobol_rank(x, y, return_result=True)
    n_resamples, b = 21, 17
    for aggregate in (False, True):
        got = res.subsample(n_resamples=n_resamples, subsample_size=b,
                            aggregate=aggregate, rng=17, batch=4)
        manual_rng = np.random.default_rng(17)
        samples = []
        for _ in range(n_resamples):
            idx = manual_rng.choice(len(x), size=b, replace=False)
            sub = stats.sobol_rank(x[idx], y[idx], return_result=True)
            samples.append(sub.aggregated_first_order if aggregate
                           else sub.first_order)
        expected = np.stack(samples, axis=-1)
        full = res.aggregated_first_order if aggregate else res.first_order
        assert_allclose(got.subsampling_distribution, expected)
        assert_equal(got.subsample_size, b)
        raw_std = np.std(expected, axis=-1, ddof=1)
        assert_allclose(got.subsampling_standard_error, raw_std)
        assert_allclose(got.standard_error, np.sqrt(b/len(x))*raw_std)
        assert_allclose(got.bias, np.mean(expected, axis=-1)-full)
        ci = res.confidence_interval(n_resamples=n_resamples,
                                     subsample_size=b, rng=17, aggregate=aggregate)
        assert_allclose(got.confidence_interval.low, ci.low)
        assert_allclose(got.confidence_interval.high, ci.high)


def test_subsampling_worker_map_and_batch():
    from concurrent.futures import ThreadPoolExecutor

    rng = np.random.default_rng(678)
    x = rng.random((60, 3))
    y = x[:, 0] + x[:, 1]
    result = stats.sobol_rank(x, y, return_result=True)
    reference = result.subsample(n_resamples=23, rng=32, batch=5)
    with ThreadPoolExecutor(max_workers=2) as pool:
        actual = result.subsample(n_resamples=23, rng=32,
                                  workers=pool.map, batch=7)
    assert_array_equal(actual.subsampling_distribution,
                       reference.subsampling_distribution)
    assert_array_equal(actual.standard_error, reference.standard_error)
    for kwargs in ({"batch": 0}, {"batch": 3.5}, {"workers": 0},
                   {"workers": 1.5}, {"aggregate": "yes"}):
        with pytest.raises(ValueError):
            result.subsample(n_resamples=5, **kwargs)


@pytest.mark.thread_unsafe
def test_subsampling_process_workers():
    rng = np.random.default_rng(195)
    x = rng.random((50, 2))
    result = stats.sobol_rank(x, x[:, 0] + x[:, 1], return_result=True)
    serial = result.subsample(n_resamples=9, rng=7)
    parallel = result.subsample(n_resamples=9, rng=7, workers=2, batch=3)
    assert_array_equal(serial.subsampling_distribution,
                       parallel.subsampling_distribution)


@pytest.mark.thread_unsafe
def test_sobol_rank_plot(mpl_agg):
    import matplotlib.pyplot as plt
    rng = np.random.default_rng(123)
    x = rng.random((70, 2))
    result = stats.sobol_rank(x, x, return_result=True)
    ci = result.confidence_interval(n_resamples=11, rng=32, aggregate=True)
    ax = result.plot(ci=ci, labels=["first", "second"])
    try:
        assert_equal(len(ax.lines[0].get_ydata()), 2)
        assert_equal([tick.get_text() for tick in ax.get_xticklabels()],
                     ["first", "second"])
        assert_equal(len(ax.collections), 1)
        with pytest.raises(ValueError):
            result.plot(ax=ax, labels=["one"])
        with pytest.raises(ValueError):
            result.plot(ax=ax, aggregate=False, output=3)
        full_ci = result.confidence_interval(n_resamples=11, rng=32)
        result.plot(ax=ax, aggregate=False, output=1, ci=full_ci)
    finally:
        plt.close(ax.figure)


@pytest.mark.thread_unsafe
def test_reuse_subsampling_intervals():
    import copy
    import importlib
    from unittest.mock import patch

    rng = np.random.default_rng(42)
    x = rng.random((80, 4))
    y = np.column_stack((x[:, 0] + x[:, 1], 3*x[:, 2]))
    res = stats.sobol_rank(x, y, return_result=True)
    for aggregate in (False, True):
        sample_rng = np.random.default_rng(77)
        inf = res.subsample(0.9, method="equal_tailed", rng=sample_rng,
                            aggregate=aggregate, subsample_size=17, n_resamples=41)
        assert_equal(inf.sample_size, len(x))
        assert_equal(inf.confidence_level, 0.9)
        assert_equal(inf.method, "equal_tailed")
        assert_array_equal(inf.interval().low, inf.confidence_interval.low)
        assert_array_equal(inf.interval().high, inf.confidence_interval.high)
        distribution = inf.subsampling_distribution.copy()
        low = inf.confidence_interval.low.copy()
        high = inf.confidence_interval.high.copy()
        rng_state = copy.deepcopy(sample_rng.bit_generator.state)

        expected = {}
        for level in (0.9, 0.95, 0.99):
            for method in ("symmetric", "equal_tailed"):
                expected[level, method] = res.confidence_interval(
                    level, method=method, rng=77, aggregate=aggregate,
                    subsample_size=17, n_resamples=41,
                )

        # A reused interval must not compute the underlying rank estimator.
        module = importlib.import_module(type(inf).__module__)
        with patch.object(module, "_sobol_rank_estimate",
                          side_effect=AssertionError("unexpected rank evaluation")):
            for (level, method), reference in expected.items():
                actual = inf.interval(level, method=method)
                assert_array_equal(actual.low, reference.low)
                assert_array_equal(actual.high, reference.high)
            ci90, ci99 = inf.interval(0.90), inf.interval(0.99)
            assert np.all(ci99.low <= ci90.low)
            assert np.all(ci99.high >= ci90.high)

        assert_equal(sample_rng.bit_generator.state, rng_state)
        assert_array_equal(inf.subsampling_distribution, distribution)
        assert_array_equal(inf.confidence_interval.low, low)
        assert_array_equal(inf.confidence_interval.high, high)


def test_reuse_subsampling_interval_degenerate_and_validation():
    x = np.arange(10.)
    with pytest.warns(ConstantInputWarning):
        res = stats.sobol_rank(x, np.ones_like(x), return_result=True)
    with pytest.warns(DegenerateDataWarning):
        inf = res.subsample(n_resamples=5, rng=21)
    with pytest.warns(DegenerateDataWarning):
        ci = inf.interval(0.99, method="equal_tailed")
    assert np.all(np.isnan(ci.low))
    assert np.all(np.isnan(ci.high))
    for kwargs in ({"confidence_level": 0.}, {"confidence_level": 1.},
                   {"confidence_level": np.nan}, {"method": "unknown"}):
        with pytest.raises(ValueError):
            inf.interval(**kwargs)


def test_sobol_rank_predict_object():
    rng = np.random.default_rng(42)
    x = rng.random((80, 3))

    class Predictor:
        def __init__(self):
            self.calls = 0

        def predict(self, design):
            self.calls += 1
            return np.column_stack((design[:, 0], 2*design[:, 1]))

    model = Predictor()
    res = stats.sobol_rank(x, model=model, return_result=True)
    y = np.column_stack((x[:, 0], 2*x[:, 1]))
    reference = stats.sobol_rank(x, y, return_result=True)
    assert_array_equal(res.first_order, reference.first_order)
    assert_array_equal(res.aggregated_first_order, reference.aggregated_first_order)
    inf = res.subsample(n_resamples=11, rng=3)
    inf.interval(0.99)
    assert_equal(model.calls, 1)
    assert_allclose(stats.sobol_rank(x, model=model.predict), reference.first_order)
    assert_equal(model.calls, 2)


def test_sobol_rank_callable_precedes_predict():
    x = np.arange(60.).reshape(20, 3)

    class CallableModel:
        def __call__(self, design):
            return design[:, 0]**2

        def predict(self, design):
            raise AssertionError("A callable model must be called directly.")

    assert_array_equal(stats.sobol_rank(x, model=CallableModel()),
                       stats.sobol_rank(x, x[:, 0]**2))

    class InvalidPredictor:
        predict = 42

    with pytest.raises(ValueError):
        stats.sobol_rank(x, model=InvalidPredictor())


def test_sobol_rank_predict_output_validation():
    x = np.arange(60.).reshape(20, 3)

    class InvalidShape:
        def predict(self, design):
            return design[:-1, 0]

    class NonfinitePrediction:
        def predict(self, design):
            return np.full(len(design), np.nan)

    for model in (InvalidShape(), NonfinitePrediction()):
        with pytest.raises(ValueError):
            stats.sobol_rank(x, model=model)


def _knn_reference(x, y, group, k):
    """Literal all-pairs calculation, independent of the tree and batching."""
    if not group:
        return np.zeros(y.shape[1])
    z = x[:, group]
    distances = np.sum((z[:, None, :] - z[None, :, :])**2, axis=-1)
    np.fill_diagonal(distances, np.inf)
    neighbors = np.argsort(distances, axis=1)[:, :k]
    numerator = np.sum((y[:, None, :] - y[neighbors])**2, axis=(0, 1))
    return 1 - numerator/(2*k*np.sum((y - y.mean(axis=0))**2, axis=0))


def test_sobol_knn_against_brute_force():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(51, 4))
    y = rng.normal(size=(51, 3)) + x[:, :3]
    groups = [(0,), (2, 1), (), (0, 1, 2, 3), (0,), (3,)]
    for k in (1, 4, len(x)-1):
        res = stats.sobol_knn(x, y, groups=groups, n_neighbors=k,
                             total_order=True)
        assert_equal(res.groups, ((0,), (1, 2), (), (0, 1, 2, 3), (0,), (3,)))
        ref = np.column_stack([_knn_reference(x, y, g, k) for g in groups])
        comp = [tuple(i for i in range(4) if i not in g) for g in groups]
        total = 1 - np.column_stack([_knn_reference(x, y, g, k) for g in comp])
        assert_allclose(res.closed, ref, rtol=0, atol=1e-14)
        assert_allclose(res.total_order, total, rtol=0, atol=1e-14)
        assert_allclose(res.aggregated_closed,
                        np.average(ref, weights=y.var(axis=0), axis=0),
                        atol=1e-14)
        assert_allclose(res.aggregated_total_order,
                        np.average(total, weights=y.var(axis=0), axis=0),
                        atol=1e-14)


def test_sobol_knn_interaction_known_answer():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(20_000, 3))
    y = x[:, 0]*x[:, 1] + x[:, 2]
    res = stats.sobol_knn(x, y, groups=[(0,), (1,), (2,), (0, 1)],
                         n_neighbors=3, total_order=True)
    assert_allclose(res.closed, [0, 0, .5, .5], atol=.06)
    assert_allclose(res.total_order, [.5, .5, .5, .5], atol=.06)


def test_sobol_knn_ishigami():
    rng = np.random.default_rng(412)
    x = rng.uniform(-np.pi, np.pi, (30_000, 3))
    y = np.sin(x[:, 0])*(1+0.1*x[:, 2]**4) + 7*np.sin(x[:, 1])**2
    res = stats.sobol_knn(x, y, n_neighbors=3, total_order=True)
    assert_allclose(res.closed, [.3139, .4424, 0], atol=.045)
    assert_allclose(res.total_order, [.5576, .4424, .2437], atol=.055)


def test_sobol_knn_model_and_workers():
    rng = np.random.default_rng(31)
    x = rng.random((300, 3))
    y = x[:, 0] + x[:, 1]
    expected = stats.sobol_knn(x, y, n_neighbors=4, total_order=True)

    class Predictor:
        calls = 0

        def predict(self, design):
            self.calls += 1
            return design[:, 0] + design[:, 1]

    model = Predictor()
    actual = stats.sobol_knn(x, model=model, n_neighbors=4, workers=2,
                             total_order=True)
    assert_equal(model.calls, 1)
    assert_array_equal(actual.closed, expected.closed)
    assert_array_equal(actual.total_order, expected.total_order)
    actual = stats.sobol_knn(x, model=model.predict, total_order=False,
                             n_neighbors=4)
    assert_array_equal(actual.closed, expected.closed)
    assert_equal(actual.total_order, None)
    assert_equal(actual.aggregated_total_order, None)
    assert_equal(model.calls, 2)


def test_sobol_knn_duplicate_rows_exclude_self():
    # If k = n - 1 all other rows must occur exactly once, even with ties.
    x = np.zeros((7, 2))
    y = np.arange(7.)
    res = stats.sobol_knn(x, y, n_neighbors=6, total_order=True)
    assert_allclose(res.closed, [-1/6, -1/6], atol=1e-14)
    assert_allclose(res.total_order, [7/6, 7/6], atol=1e-14)
    # Identical design points with distinct outputs cannot be self-pairs.
    x = np.repeat([0., 1., 2.], 2)
    y = np.arange(6.)
    res = stats.sobol_knn(x, y, total_order=True)
    assert_allclose(res.closed, [1 - 6/(2*np.sum((y-y.mean())**2))])
    assert_array_equal(res.total_order, [1.])


def test_sobol_knn_constant_outputs_and_shapes():
    rng = np.random.default_rng(701)
    x = rng.normal(size=(100, 2))
    y = x[:, 0]
    scalar = stats.sobol_knn(x, y, total_order=True)
    one = stats.sobol_knn(x, y[:, None])
    assert_equal(one.closed.shape, (1, 2))
    assert_array_equal(one.closed[0], scalar.closed)
    with pytest.warns(ConstantInputWarning):
        res = stats.sobol_knn(x, np.column_stack((y, np.ones(100))),
                             total_order=True)
    assert_array_equal(res.closed[0], scalar.closed)
    assert_array_equal(res.closed[1], [np.nan, np.nan])
    assert_array_equal(res.total_order[1], [np.nan, np.nan])
    assert_allclose(res.aggregated_closed, scalar.closed, atol=1e-14)
    assert_allclose(res.aggregated_total_order, scalar.total_order, atol=1e-14)
    with pytest.warns(ConstantInputWarning):
        res = stats.sobol_knn(x, np.ones((100, 2)), groups=[()],
                             total_order=True)
    assert_array_equal(res.aggregated_closed, [np.nan])
    assert_array_equal(res.aggregated_total_order, [np.nan])


def test_sobol_knn_permutations_and_affine_invariance():
    rng = np.random.default_rng(174)
    x = rng.normal(size=(123, 3))
    y = rng.integers(-20, 20, size=123)
    p = rng.permutation(len(x))
    groups = [(0, 2), (1,), (2, 1)]
    ref = stats.sobol_knn(x, y, groups=groups, n_neighbors=3, total_order=True)
    result = stats.sobol_knn(x[p]*7 + 4, y[p]*2 + 10**15,
                            groups=groups, n_neighbors=3, total_order=True)
    assert_allclose(result.closed, ref.closed, atol=1e-14)
    assert_allclose(result.total_order, ref.total_order, atol=1e-14)
    # Large integer offsets are subtracted before conversion to double.
    x_int = rng.choice(10_000, 123, replace=False).astype(np.int64)
    ref = stats.sobol_knn(x_int, y)
    result = stats.sobol_knn(x_int + 2**62, y)
    assert_allclose(result.closed, ref.closed, atol=1e-14)
    # A finite global scale avoids overflow in the squared distances.
    ref = stats.sobol_knn(x, y, groups=groups, total_order=True)
    result = stats.sobol_knn(x*1e300, y.astype(float)*1e300,
                            groups=groups, total_order=True)
    assert_allclose(result.closed, ref.closed, atol=1e-14)
    assert_allclose(result.total_order, ref.total_order, atol=1e-14)


def test_sobol_knn_total_order_opt_in():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(100, 5))
    y = np.column_stack((x[:, 0], x[:, 1]*x[:, 2]))
    groups = [(0,), (1, 2)]
    default = stats.sobol_knn(x, y, groups=groups)
    closed = stats.sobol_knn(x, y, groups=groups, total_order=False)
    both = stats.sobol_knn(x, y, groups=groups, total_order=True)
    for result in (default, closed):
        assert result.total_order is None
        assert result.aggregated_total_order is None
        assert_array_equal(result.closed, both.closed)
        assert_array_equal(result.aggregated_closed, both.aggregated_closed)
    assert_equal(both.total_order.shape, (2, 2))
    assert_equal(both.aggregated_total_order.shape, (2,))


def test_sobol_knn_input_validation():
    x = np.arange(24.).reshape(8, 3)
    y = x[:, 0]
    for kwargs in ({"groups": []}, {"groups": [(0, 0)]},
                   {"groups": [(3,)]}, {"groups": [(-1,)]},
                   {"groups": [(1.2,)]}, {"groups": [1]},
                   {"n_neighbors": 0}, {"n_neighbors": len(x)},
                   {"n_neighbors": 1.5}, {"workers": 0},
                   {"workers": -2}, {"workers": 1.5},
                   {"total_order": "yes"}):
        with pytest.raises(ValueError):
            stats.sobol_knn(x, y, **kwargs)
    with pytest.raises(ValueError):
        stats.sobol_knn(x, y[:-1])
    with pytest.raises(ValueError):
        stats.sobol_knn(x, model=42)
    with pytest.raises(ValueError):
        stats.sobol_knn(x, y, model=lambda z: z[:, 0])
    with pytest.raises(ValueError):
        stats.sobol_knn(x, np.full(len(x), np.inf))
    with pytest.raises(ValueError):
        stats.sobol_knn(x[:, :0], y)


def _lag_reference(x, y, n_lags, cyclic):
    z = y[np.argsort(x)] - np.mean(y)
    if cyclic:
        products = [np.mean(z * np.roll(z, -lag))
                    for lag in range(1, n_lags + 1)]
    else:
        products = [np.mean(z[:-lag] * z[lag:])
                    for lag in range(1, n_lags + 1)]
    return np.mean(products) / np.mean(z**2)


def test_lagged_rank_reference():
    rng = np.random.default_rng(591)
    x = rng.random((30, 2))
    y = rng.normal(size=30)
    assert_array_equal(stats.sobol_rank(x, y),
                       stats.sobol_rank(x, y, n_lags=1))
    for k in (1, 3, 29):
        for cyclic in (True, False):
            expected = [_lag_reference(col, y, k, cyclic) for col in x.T]
            assert_allclose(stats.sobol_rank(x, y, n_lags=k, cyclic=cyclic),
                            expected, atol=1e-14)
    assert_allclose(stats.sobol_rank(x, y, n_lags=3),
                    stats.sobol_rank(x, y, n_lags=3, cyclic=False))


def test_lagged_rank_multioutput_and_invariance():
    rng = np.random.default_rng(492)
    x = rng.random((100, 2))
    y = rng.integers(-10, 11, size=(100, 2)).astype(float)
    ref = stats.sobol_rank(x, y, n_lags=4)
    assert_allclose(ref, [stats.sobol_rank(x, col, n_lags=4) for col in y.T])
    assert_allclose(stats.sobol_rank(-x, y + 1e15, n_lags=4), ref, atol=1e-14)
    res = stats.sobol_rank(x, y, n_lags=4, return_result=True)
    assert res.n_lags == 4 and not res.cyclic
    assert_allclose(res.aggregated_first_order,
                    np.average(ref, axis=0, weights=np.var(y, axis=0)))


def test_lagged_rank_subsampling():
    rng = np.random.default_rng(362)
    x = rng.random((40, 2))
    y = rng.normal(size=40)
    for cyclic in (True, False):
        res = stats.sobol_rank(x, y, n_lags=3, cyclic=cyclic,
                               return_result=True)
        draws = res.subsample(n_resamples=11, subsample_size=12, rng=81)
        rng2 = np.random.default_rng(81)
        expected = []
        for _ in range(11):
            idx = rng2.choice(len(y), size=12, replace=False)
            expected.append([_lag_reference(col[idx], y[idx], 3, cyclic)
                             for col in x.T])
        assert_allclose(draws.subsampling_distribution, np.array(expected).T,
                        atol=1e-14)
    res = stats.sobol_rank(x, y, n_lags=8, return_result=True)
    with assert_raises(ValueError):
        res.subsample(subsample_size=8)


def test_invalid_rank_lags():
    x = np.arange(6)
    y = x**2
    for k in (0, -1, 6, 2.5, True, None):
        with assert_raises(ValueError):
            stats.sobol_rank(x, y, n_lags=k)
    with assert_raises(ValueError):
        stats.sobol_rank(x, y, cyclic="yes")
