import math
from fractions import Fraction

import numpy as np
from numpy.testing import assert_allclose, assert_equal, assert_raises

import scipy.special as sc


def _exact_reference(n, k, x):
    # Independent reference: Jüttler's formula for the inverse Gram
    # matrix, evaluated in the Bernstein basis with rational arithmetic.
    result = Fraction(0)
    for j in range(n + 1):
        numerator = sum(
            (2*m + 1) * math.comb(n + m + 1, n - k)
            * math.comb(n - m, n - k)
            * math.comb(n + m + 1, n - j)
            * math.comb(n - m, n - j)
            for m in range(min(j, k) + 1)
        )
        result += Fraction(
            (-1)**(j + k) * numerator, math.comb(n, k)
        ) * x**j * (1 - x)**(n - j)
    return float(result)


def test_degree_zero_and_one():
    x = np.array([0, 0.25, 0.5, 1])
    assert_allclose(sc.eval_dual_bernstein(0, 0, x), 1)
    assert_allclose(sc.eval_dual_bernstein(1, 0, x), 4 - 6*x)
    assert_allclose(sc.eval_dual_bernstein(1, 1, x), 6*x - 2)


def test_degree_two():
    x = np.linspace(0, 1, 11)
    assert_allclose(sc.eval_dual_bernstein(2, 0, x), 30*x*x - 36*x + 9,
                    atol=1e-14)
    assert_allclose(sc.eval_dual_bernstein(2, 1, x), -60*x*x + 60*x - 9,
                    atol=1e-14)
    assert_allclose(sc.eval_dual_bernstein(2, 2, x), 30*x*x - 24*x + 3,
                    atol=1e-14)


def test_biorthogonality():
    for n in (1, 3, 5, 10, 15):
        x, weights = sc.roots_sh_legendre(n + 1)
        k = np.arange(n + 1)[:, None]
        bernstein = sc.binom(n, k) * x**k * (1 - x)**(n - k)
        dual = np.array([sc.eval_dual_bernstein(n, i, x)
                         for i in range(n + 1)])
        assert_allclose((dual * weights) @ bernstein.T, np.eye(n + 1),
                        rtol=0, atol=1e-9)


def test_symmetry():
    x = np.linspace(0, 1, 17)
    for n in (1, 5, 20, 64):
        for k in (0, n//3, n//2):
            ref = sc.eval_dual_bernstein(n, n - k, 1 - x)
            assert_allclose(sc.eval_dual_bernstein(n, k, x), ref,
                            rtol=3e-13, atol=1e-12)


def test_integral_and_sum():
    for n in (0, 4, 10):
        x, weights = sc.roots_sh_legendre(n + 1)
        dual = np.array([sc.eval_dual_bernstein(n, k, x)
                         for k in range(n + 1)])
        assert_allclose(dual @ weights, 1, atol=5e-11, rtol=0)
        assert_allclose(dual.sum(axis=0), n + 1, atol=5e-11, rtol=0)


def test_projection_coefficients():
    n = 8
    x, weights = sc.roots_sh_legendre(n + 1)
    k = np.arange(n + 1)
    dual = np.array([sc.eval_dual_bernstein(n, i, x) for i in k])
    # Bernstein coefficients of x**2 in degree n.
    ref = k * (k - 1) / (n * (n - 1))
    assert_allclose(dual @ (weights * x*x), ref, atol=1e-11, rtol=0)


def test_exact_reference():
    points = [Fraction(0), Fraction(1, 8), Fraction(3, 8),
              Fraction(1, 2), Fraction(1)]
    x = np.array([float(t) for t in points])
    for n in (3, 10, 32, 64, 128):
        for k in (0, n//3, n//2, n):
            ref = [_exact_reference(n, k, t) for t in points]
            assert_allclose(sc.eval_dual_bernstein(n, k, x), ref,
                            rtol=2e-12, atol=1e-10)


def test_scalar_and_array_shape():
    assert_equal(np.ndim(sc.eval_dual_bernstein(2, 1, 0.5)), 0)
    x = np.arange(6).reshape(2, 3) / 5
    assert_equal(sc.eval_dual_bernstein(2, 1, x).shape, (2, 3))
    assert_equal(sc.eval_dual_bernstein(2, 1, []).shape, (0,))


def test_complex_and_extrapolation():
    x = np.array([-1., 0.3+0.2j, 2.])
    assert_allclose(sc.eval_dual_bernstein(1, 0, x), 4 - 6*x)


def test_nonfinite_points():
    assert_equal(sc.eval_dual_bernstein(4, 2, np.nan), np.nan)


def test_integer_types():
    assert_allclose(sc.eval_dual_bernstein(np.int64(3), np.uint64(0), 0.),
                    16)


def test_invalid_parameters():
    for n, k in [(-1, 0), (2, -1), (2, 3), (2.0, 1), (2, 1.0),
                 (True, 0), (2, False), (2, [0, 1])]:
        with assert_raises(ValueError):
            sc.eval_dual_bernstein(n, k, 0.5)
    with assert_raises(TypeError):
        sc.eval_dual_bernstein(2, 1, ['abc'])


def test_large_central_coefficient():
    # The leading Legendre coefficient exceeds float64 range. Reference
    # obtained by summing the even terms at zero as exact fractions,
    # using P_{2j}(0) = (-1)**j * binom(2*j, j) / 4**j.
    expected = 1.431260860184191e307
    assert_allclose(sc.eval_dual_bernstein(1020, 510, 0.5), expected,
                    rtol=2e-13)
