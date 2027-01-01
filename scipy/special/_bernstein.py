"""Evaluation of dual Bernstein basis polynomials."""

import math
import operator

import numpy as np
from numpy.polynomial.legendre import legval

from scipy._lib._array_api import xp_capabilities


def _integer_parameter(value, name):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"`{name}` must be an integer.")
    try:
        return operator.index(value)
    except TypeError as exc:
        raise ValueError(f"`{name}` must be an integer.") from exc


def _dual_bernstein_legendre_coefficients(n, k):
    """Coefficients of the dual polynomial in shifted Legendre form."""
    # The Bernstein coefficient of the degree-m shifted Legendre
    # polynomial at index k (in degree n) is (-1)**m Q_m(k; 0, 0, n),
    # where Q is a Hahn polynomial. Multiplication by binom(n, k)
    # makes each coefficient an integer, by the degree elevation
    # formula. Use the resulting exact three-term recurrence.
    denominator = math.comb(n, k)
    # By degree elevation, |a_mk| <= binom(n, k) (sum of squares
    # bounded by the square of the sum). Leave headroom for Clenshaw.
    shift = max(0, denominator.bit_length() + (2*n + 1).bit_length() - 980)
    scaled_denominator = denominator << shift
    previous = 0
    current = denominator
    coefficients = np.empty(n + 1)
    for m in range(n + 1):
        coefficients[m] = ((2*m + 1) * current) / scaled_denominator
        if m < n:
            numerator = ((2*m + 1) * (2*k - n) * current
                         - m * (n + m + 1) * previous)
            previous, current = (
                current, numerator // ((m + 1) * (n - m))
            )
    return coefficients, shift


@xp_capabilities(np_only=True, reason="Uses numpy.polynomial.legendre.legval.")
def eval_dual_bernstein(n, k, x):
    r"""Evaluate a dual Bernstein polynomial.

    The dual Bernstein polynomials :math:`D_k^n(x)` are characterized
    by biorthogonality to the Bernstein basis on the unit interval:

    .. math::

        \int_0^1 D_k^n(x) B_j^n(x) \, dx = \delta_{kj},

    where :math:`B_j^n(x) = \binom{n}{j} x^j (1-x)^{n-j}`.

    Parameters
    ----------
    n : int
        Non-negative degree of the Bernstein basis.
    k : int
        Basis index, satisfying :math:`0 \leq k \leq n`.
    x : array_like
        Real or complex points at which to evaluate the polynomial.

    Returns
    -------
    ndarray or scalar
        Values of :math:`D_k^n(x)`, with the same shape as `x` or a scalar
        for scalar input.

    See Also
    --------
    eval_sh_legendre : Evaluate a shifted Legendre polynomial.
    scipy.interpolate.BPoly : Piecewise polynomial in Bernstein form.

    Notes
    -----
    Dual Bernstein polynomials recover the coefficients of the
    :math:`L^2([0,1])` projection of a function onto the Bernstein basis
    [1]_. In particular, if :math:`p(x) = \sum_{j=0}^n c_j B_j^n(x)`, then
    :math:`c_k = \int_0^1 p(x) D_k^n(x)\,dx`.

    Write the degree-:math:`m` shifted Legendre polynomial as
    :math:`P_m(2x-1) = \sum_{j=0}^n a_{mj} B_j^n(x)`, for
    :math:`m \leq n`. Orthogonality of the shifted Legendre basis gives

    .. math::

        D_k^n(x) = \sum_{m=0}^n (2m+1) a_{mk} P_m(2x-1).

    The coefficients :math:`a_{mk}` are signed Hahn polynomial values
    :math:`(-1)^m Q_m(k;0,0,n)`. The three-term recurrence in [2]_ is
    applied using Python integers and a common denominator
    :math:`\binom{n}{k}`. This avoids cancellation in the coefficient
    construction and does not require inversion of the Bernstein Gram
    matrix. The resulting floating-point Legendre series is evaluated
    with Clenshaw recursion.

    This is not a universal function: `n` and `k` must be scalar integers.
    For large degrees, dual polynomials can have very large magnitude;
    floating-point evaluation can lose relative accuracy near zeros or
    overflow. The coefficients are converted to double precision after
    the exact integer recurrence.

    Even accurate pointwise values can lead to severe cancellation
    when summed or integrated, especially for central indices at high
    degrees. The recurrence uses a power-of-two scale to reduce
    intermediate overflow, but this does not prevent loss of accuracy.

    .. versionadded:: 2.1.0

    References
    ----------
    .. [1] B. Jüttler, "The dual basis functions for the Bernstein
           polynomials", Advances in Computational Mathematics 8,
           345-352 (1998). https://doi.org/10.1023/A:1018912801267
    .. [2] NIST Digital Library of Mathematical Functions,
           Section 18.22(i), Hahn recurrence relations.
           https://dlmf.nist.gov/18.22

    Examples
    --------
    >>> from scipy.special import eval_dual_bernstein
    >>> eval_dual_bernstein(1, 0, [0, 0.5, 1])
    array([ 4.,  1., -2.])
    >>> eval_dual_bernstein(1, 1, [0, 0.5, 1])
    array([-2.,  1.,  4.])
    """
    n = _integer_parameter(n, "n")
    k = _integer_parameter(k, "k")
    if n < 0:
        raise ValueError("`n` must be non-negative.")
    if not 0 <= k <= n:
        raise ValueError("`k` must satisfy 0 <= k <= n.")

    x = np.asarray(x)
    if x.dtype.kind not in "biufc":
        raise TypeError("`x` must contain real or complex numbers.")
    x = x.astype(np.result_type(x.dtype, np.float64), copy=False)
    coefficients, shift = _dual_bernstein_legendre_coefficients(n, k)
    result = legval(2*x - 1, coefficients)
    while shift:
        step = min(shift, 1023)
        result *= 2.0**step
        shift -= step
    return result
