import numpy as np
from numpy.testing import (assert_allclose, assert_array_equal, assert_equal,
                           assert_raises, assert_warns)
from scipy import stats
from scipy.stats import ConstantInputWarning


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
    with assert_warns(ConstantInputWarning):
        res = stats.sobol_rank(x, y)
    assert_equal(res[0], [np.nan, np.nan])
    assert_allclose(res[1], stats.sobol_rank(x, y[:, 1]))


def test_output_ties_allowed():
    x, y = np.arange(4), np.array([0, 0, 1, 1])
    assert_allclose(stats.sobol_rank(x, y), [_reference(x, y)])


def test_input_ties_rejected():
    with assert_raises(ValueError):
        stats.sobol_rank([1, 1, 2], [3, 4, 5])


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
