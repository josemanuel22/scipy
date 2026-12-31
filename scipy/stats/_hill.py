"""Estimation of the extreme value index of heavy-tailed distributions."""

import operator

import numpy as np

from scipy._lib._array_api import xp_capabilities
from ._axis_nan_policy import _axis_nan_policy_factory


def _validate_k(k):
    if isinstance(k, (bool, np.bool_)):
        raise ValueError("`k` must be a positive integer.")
    try:
        k = operator.index(k)
    except TypeError as exc:
        raise ValueError("`k` must be a positive integer.") from exc
    if k < 1:
        raise ValueError("`k` must be a positive integer.")
    return k


def _too_small(samples, kwds, axis=-1):
    return samples[0].shape[axis] <= _validate_k(kwds['k'])


@xp_capabilities(np_only=True, reason="Uses np.partition.")
@_axis_nan_policy_factory(
    lambda x: x, n_samples=1, n_outputs=1,
    result_to_tuple=lambda x, _: (x,), too_small=_too_small
)
def hill_estimator(x, k):
    r"""Estimate the extreme value index using the Hill estimator.

    Parameters
    ----------
    x : array_like
        Real-valued observations. The `k + 1` largest observations in each
        sample must be strictly positive. All observations, except NaNs
        handled according to `nan_policy`, must be finite.
    k : int
        Number of upper order statistics used in the estimate. Must be
        positive and smaller than the number of observations in each
        sample after omitting missing values, if applicable. Samples
        with at most `k` observations produce NaN.

    Returns
    -------
    tail_index : float or ndarray
        Estimate of the extreme value index, :math:`\xi`.

    See Also
    --------
    pareto : Pareto distribution.
    genpareto : Generalized Pareto distribution.

    Notes
    -----
    For an independent and identically distributed sample of size :math:`n`
    with a regularly varying right tail of index :math:`-1/\xi`, where
    :math:`\xi > 0`, the Hill estimator [1]_ is

    .. math::

        \widehat{\xi}_k = \frac{1}{k} \sum_{i=1}^{k}
        \log\left(\frac{X_{(n-i+1)}}{X_{(n-k)}}\right),

    where :math:`X_{(j)}` is the :math:`j`-th smallest observation.

    The estimate is the reciprocal of the survival-tail power exponent
    for a Pareto distribution. It is not the shape parameter of
    :func:`pareto`. The estimator is scale invariant under positive
    rescaling, but it is not location invariant.

    Under standard regular variation assumptions the estimator is
    consistent if :math:`k \to \infty` and :math:`k/n \to 0` as
    :math:`n \to \infty`. The choice of `k` balances bias and variance;
    threshold selection is not performed automatically.

    References
    ----------
    .. [1] B. M. Hill, "A Simple General Approach to Inference About the
           Tail of a Distribution", The Annals of Statistics, 3(5),
           1163-1174, 1975. https://doi.org/10.1214/aos/1176343247

    Examples
    --------
    >>> import numpy as np
    >>> from scipy import stats
    >>> stats.hill_estimator([1, 2, 4, 8], k=2)
    np.float64(1.0397207708399179)

    For Pareto observations with shape parameter 3, the extreme value
    index is 1/3.

    >>> rng = np.random.default_rng(42)
    >>> x = stats.pareto.rvs(3, size=100_000, random_state=rng)
    >>> estimate = stats.hill_estimator(x, k=4000)
    >>> abs(estimate - 1/3) < 0.02
    np.True_
    """
    k = _validate_k(k)
    x = np.asarray(x)
    if np.iscomplexobj(x):
        raise ValueError("`x` must contain real observations.")
    if not np.all(np.isfinite(x)):
        raise ValueError("`x` must contain finite observations.")

    # Ensure integer data do not overflow in differences, and accumulate
    # low-precision floating point inputs in at least double precision.
    x = x.astype(np.result_type(x.dtype, np.float64), copy=False)
    n = x.size

    # Only the k + 1 largest order statistics are needed.
    tail = np.partition(x, n - k - 1)[n - k - 1:]
    threshold = tail[0]
    if threshold <= 0:
        raise ValueError("The (k + 1)-th largest observation must be positive.")

    exceedances = tail[1:]
    # Differences of logarithms avoid overflow in the ratio. When the
    # ratio is close to one, log1p avoids cancellation instead.
    log_ratios = np.log(exceedances) - np.log(threshold)
    close = exceedances / 2 <= threshold
    log_ratios[close] = np.log1p(
        (exceedances[close] - threshold) / threshold
    )
    return np.mean(log_ratios)
