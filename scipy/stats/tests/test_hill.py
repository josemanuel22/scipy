import numpy as np
from numpy.testing import (assert_allclose, assert_array_equal, assert_equal,
                           assert_raises, assert_warns)

from scipy import stats
from scipy.stats._axis_nan_policy import SmallSampleWarning


def test_exact_value():
    assert_allclose(stats.hill_estimator([1, 2, 4, 8], k=2),
                    1.5 * np.log(2))


def test_order_and_scale_invariance():
    x = np.array([4., 1., 8., 2.])
    ref = stats.hill_estimator(x, k=2)
    assert_allclose(stats.hill_estimator(x[::-1], k=2), ref)
    assert_allclose(stats.hill_estimator(1e100 * x, k=2), ref)


def test_input_unchanged():
    x = np.array([4., 1., 8., 2.])
    original = x.copy()
    stats.hill_estimator(x, k=2)
    assert_array_equal(x, original)


def test_ties_and_nonpositive_lower_tail():
    assert_equal(stats.hill_estimator([1, 2, 2, 2], k=2), 0)
    assert_allclose(stats.hill_estimator([-5, 0, 1, 2, 4], k=2),
                    1.5 * np.log(2))


def test_k_boundaries():
    assert_allclose(stats.hill_estimator([1, 2, 4], k=1), np.log(2))
    assert_allclose(stats.hill_estimator([1, 2, 4], k=2), 1.5 * np.log(2))
    assert_allclose(stats.hill_estimator([1, 2, 4], k=np.uint64(1)),
                    np.log(2))


def test_large_dynamic_range():
    expected = np.log(1e300) - np.log(1e-300)
    assert_allclose(stats.hill_estimator([1e-300, 1e300], k=1), expected)


def test_nearly_equal_large_observations():
    lower = 1e200
    upper = np.nextafter(lower, np.inf)
    expected = np.log1p((upper - lower) / lower)
    assert_equal(stats.hill_estimator([lower, upper], k=1), expected)


def test_pareto_simulation():
    rng = np.random.default_rng(42)
    for xi in (0.25, 0.5, 1.0, 2.0):
        x = stats.pareto.rvs(1 / xi, size=100_000, random_state=rng)
        assert_allclose(stats.hill_estimator(x, k=4000), xi, rtol=0.07)


def test_invalid_k():
    for k in (0, -1, True, np.bool_(False), 1.0, '1'):
        with assert_raises(ValueError):
            stats.hill_estimator([1, 2, 3], k=k)


def test_invalid_observations():
    for x in ([0, 1], [-1, 0, 3], [1, np.inf], [-np.inf, 1, 2],
              np.array([1+2j, 2+3j])):
        with assert_raises(ValueError):
            stats.hill_estimator(x, k=1)


def test_axis_keepdims():
    x = np.array([[1., 2., 4.], [1., 4., 16.]])
    ref = np.log(2) * np.array([1.5, 3.])
    assert_allclose(stats.hill_estimator(x, k=2, axis=1), ref)
    assert_allclose(stats.hill_estimator(x.T, k=2), ref)
    assert_allclose(stats.hill_estimator(x, k=2, axis=1, keepdims=True),
                    ref[:, None])
    assert_allclose(stats.hill_estimator(x, k=2, axis=None),
                    stats.hill_estimator(x.ravel(), k=2))


def test_nan_policy():
    x = np.array([[1., 2., np.nan, 4.], [1., 4., 16., 64.]])
    assert_allclose(stats.hill_estimator(x, k=2, axis=1),
                    [np.nan, 3 * np.log(2)])
    assert_allclose(stats.hill_estimator(x, k=2, axis=1, nan_policy='omit'),
                    [1.5 * np.log(2), 3 * np.log(2)])
    with assert_raises(ValueError):
        stats.hill_estimator(x, k=2, axis=1, nan_policy='raise')


def test_small_sample():
    with assert_warns(SmallSampleWarning):
        res = stats.hill_estimator([1, 2], k=2)
        assert_equal(res, np.nan)
    with assert_warns(SmallSampleWarning):
        res = stats.hill_estimator([1, np.nan, 2], k=2, nan_policy='omit')
        assert_equal(res, np.nan)
    with assert_warns(SmallSampleWarning):
        res = stats.hill_estimator([], k=1)
        assert_equal(res, np.nan)


def test_small_slice_after_nan_omission():
    x = [[1., np.nan, 2.], [1., 2., 4.]]
    with assert_warns(SmallSampleWarning):
        res = stats.hill_estimator(x, k=2, axis=1, nan_policy='omit')
    assert_allclose(res, [np.nan, 1.5 * np.log(2)])


def test_random_samples_against_sort():
    rng = np.random.default_rng(1492)
    x = rng.lognormal(size=1000)
    ordered = np.sort(x)
    for k in (1, 10, 100, 999):
        ref = np.mean(np.log(ordered[-k:] / ordered[-k-1]))
        assert_allclose(stats.hill_estimator(x, k=k), ref)
