import inspect
import operator
from dataclasses import dataclass, field
from functools import partial
from typing import TYPE_CHECKING, Any
from collections.abc import Callable
import warnings

import numpy as np

from scipy.stats._common import ConfidenceInterval
from scipy.stats._qmc import _never_uses_global_rng, check_random_state
from scipy.stats._resampling import BootstrapResult, bootstrap
from scipy.stats._warnings_errors import ConstantInputWarning, DegenerateDataWarning
from scipy.stats import qmc
from scipy.spatial import cKDTree
from scipy._lib._array_api import xp_capabilities
from scipy._lib._util import MapWrapper, _transition_to_rng


if TYPE_CHECKING:
    import numpy.typing as npt
    from scipy._lib._util import DecimalNumber, IntNumber


__all__ = [
    'sobol_indices', 'sobol_rank', 'sobol_knn'
]


def f_ishigami(x: "npt.ArrayLike") -> "npt.NDArray[np.inexact[Any]]":
    r"""Ishigami function.

    .. math::

        Y(\mathbf{x}) = \sin x_1 + 7 \sin^2 x_2 + 0.1 x_3^4 \sin x_1

    with :math:`\mathbf{x} \in [-\pi, \pi]^3`.

    Parameters
    ----------
    x : array_like ([x1, x2, x3], n)

    Returns
    -------
    f : array_like (n,)
        Function evaluation.

    References
    ----------
    .. [1] Ishigami, T. and T. Homma. "An importance quantification technique
       in uncertainty analysis for computer models." IEEE,
       :doi:`10.1109/ISUMA.1990.151285`, 1990.
    """
    x = np.atleast_2d(x)
    f_eval = (
        np.sin(x[0])
        + 7 * np.sin(x[1])**2
        + 0.1 * (x[2]**4) * np.sin(x[0])
    )
    return f_eval


def sample_A_B(
    n,
    dists,
    rng=None
):
    """Sample two matrices A and B.

    Uses a Sobol' sequence with 2`d` columns to have 2 uncorrelated matrices.
    This is more efficient than using 2 random draw of Sobol'.
    See sec. 5 from [1]_.

    Output shape is (d, n).

    References
    ----------
    .. [1] Saltelli, A., P. Annoni, I. Azzini, F. Campolongo, M. Ratto, and
       S. Tarantola. "Variance based sensitivity analysis of model
       output. Design and estimator for the total sensitivity index."
       Computer Physics Communications, 181(2):259-270,
       :doi:`10.1016/j.cpc.2009.09.018`, 2010.
    """
    d = len(dists)
    # to preserve existing output, don't change to new argument until
    # SPEC 7 deprecations expire (nominally SciPy 2.4)
    with warnings.catch_warnings():
        message = "Use of keyword argument `seed` is deprecated"
        warnings.filterwarnings("ignore", message=message,
                                category=DeprecationWarning)
        A_B = qmc.Sobol(d=2*d, seed=rng, bits=64).random(n).T
    A_B = A_B.reshape(2, d, -1)
    try:
        for d_, dist in enumerate(dists):
            A_B[:, d_] = dist.ppf(A_B[:, d_])
    except AttributeError as exc:
        message = "Each distribution in `dists` must have method `ppf`."
        raise ValueError(message) from exc
    return A_B


def sample_AB(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """AB matrix.

    AB: rows of B into A. Shape (d, d, n).

    - Copy A into d "pages"
    - In the first page, replace 1st rows of A with 1st row of B.
    ...
    - In the dth page, replace dth row of A with dth row of B.
    - return the stack of pages

    """
    d, n = A.shape
    AB = np.tile(A, (d, 1, 1))
    i = np.arange(d)
    AB[i, i] = B[i]
    return AB


def saltelli_2010(
    f_A: np.ndarray, f_B: np.ndarray, f_AB: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    r"""Saltelli2010 formulation.

    .. math::

        S_i = \frac{1}{N} \sum_{j=1}^N
        f(\mathbf{B})_j (f(\mathbf{AB}^{(i)})_j - f(\mathbf{A})_j)

    .. math::

        S_{T_i} = \frac{1}{N} \sum_{j=1}^N
        (f(\mathbf{A})_j - f(\mathbf{AB}^{(i)})_j)^2

    Parameters
    ----------
    f_A, f_B : array_like (s, n)
        Function values at A and B, respectively
    f_AB : array_like (d, s, n)
        Function values at each of the AB pages

    Returns
    -------
    s, st : array_like (s, d)
        First order and total order Sobol' indices.

    References
    ----------
    .. [1] Saltelli, A., P. Annoni, I. Azzini, F. Campolongo, M. Ratto, and
       S. Tarantola. "Variance based sensitivity analysis of model
       output. Design and estimator for the total sensitivity index."
       Computer Physics Communications, 181(2):259-270,
       :doi:`10.1016/j.cpc.2009.09.018`, 2010.
    """
    # Empirical variance calculated using output from A and B which are
    # independent. Output of AB is not independent and cannot be used
    var = np.var([f_A, f_B], axis=(0, -1))

    # We divide by the variance to have a ratio of variance
    # this leads to eq. 2
    s = np.mean(f_B * (f_AB - f_A), axis=-1) / var  # Table 2 (b)
    st = 0.5 * np.mean((f_A - f_AB) ** 2, axis=-1) / var  # Table 2 (f)

    return s.T, st.T


@dataclass
class BootstrapSobolResult:
    first_order: BootstrapResult
    total_order: BootstrapResult


@dataclass
class SobolResult:
    first_order: np.ndarray
    total_order: np.ndarray
    _indices_method: Callable
    _f_A: np.ndarray
    _f_B: np.ndarray
    _f_AB: np.ndarray
    _A: np.ndarray | None = None
    _B: np.ndarray | None = None
    _AB: np.ndarray | None = None
    _bootstrap_result: BootstrapResult | None = None

    def bootstrap(
        self,
        confidence_level: "DecimalNumber" = 0.95,
        n_resamples: "IntNumber" = 999,
        *,
        rng: np.random.Generator | None = None
    ) -> BootstrapSobolResult:
        """Bootstrap Sobol' indices to provide confidence intervals.

        Parameters
        ----------
        confidence_level : float, default: ``0.95``
            The confidence level of the confidence intervals.
        n_resamples : int, default: ``999``
            The number of resamples performed to form the bootstrap
            distribution of the indices.
        rng : `numpy.random.Generator`, optional
            Pseudorandom number generator state. When `rng` is None, a new
            `numpy.random.Generator` is created using entropy from the
            operating system. Types other than `numpy.random.Generator` are
            passed to `numpy.random.default_rng` to instantiate a ``Generator``.

        Returns
        -------
        res : BootstrapSobolResult
            Bootstrap result containing the confidence intervals and the
            bootstrap distribution of the indices.

            An object with attributes:

            first_order : BootstrapResult
                Bootstrap result of the first order indices.
            total_order : BootstrapResult
                Bootstrap result of the total order indices.
            See `BootstrapResult` for more details.

        """
        def statistic(idx):
            f_A_ = self._f_A[:, idx]
            f_B_ = self._f_B[:, idx]
            f_AB_ = self._f_AB[..., idx]
            return self._indices_method(f_A_, f_B_, f_AB_)

        n = self._f_A.shape[1]

        res = bootstrap(
            [np.arange(n)], statistic=statistic, method="BCa",
            n_resamples=n_resamples,
            confidence_level=confidence_level,
            bootstrap_result=self._bootstrap_result,
            rng=np.random.default_rng(rng)
        )
        self._bootstrap_result = res

        first_order = BootstrapResult(
            confidence_interval=ConfidenceInterval(
                res.confidence_interval.low[0], res.confidence_interval.high[0]
            ),
            bootstrap_distribution=res.bootstrap_distribution[0],
            standard_error=res.standard_error[0],
        )
        total_order = BootstrapResult(
            confidence_interval=ConfidenceInterval(
                res.confidence_interval.low[1], res.confidence_interval.high[1]
            ),
            bootstrap_distribution=res.bootstrap_distribution[1],
            standard_error=res.standard_error[1],
        )

        return BootstrapSobolResult(
            first_order=first_order, total_order=total_order
        )


@xp_capabilities(np_only=True)
@_transition_to_rng('random_state', replace_doc=False,
                    uses_global_rng=_never_uses_global_rng)
def sobol_indices(
    *,
    func,
    n,
    dists=None,
    method='saltelli_2010',
    rng=None
):
    r"""Global sensitivity indices of Sobol'.

    Parameters
    ----------
    func : callable or dict(str, array_like)
        If `func` is a callable, function to compute the Sobol' indices from.
        Its signature must be::

            func(x: ArrayLike) -> ArrayLike

        with ``x`` of shape ``(d, n)`` and output of shape ``(s, n)`` where:

        - ``d`` is the input dimensionality of `func`
          (number of input variables),
        - ``s`` is the output dimensionality of `func`
          (number of output variables), and
        - ``n`` is the number of samples (see `n` below).

        Function evaluation values must be finite.

        If `func` is a dictionary, contains the function evaluations from three
        different arrays. Keys must be: ``f_A``, ``f_B`` and ``f_AB``.
        ``f_A`` and ``f_B`` should have a shape ``(s, n)`` and ``f_AB``
        should have a shape ``(d, s, n)``.
        This is an advanced feature and misuse can lead to wrong analysis.
    n : int
        Number of samples used to generate the matrices ``A`` and ``B``.
        Must be a power of 2. The total number of points at which `func` is
        evaluated will be ``n*(d+2)``.
    dists : list(distributions), optional
        List of each parameter's distribution. The distribution of parameters
        depends on the application and should be carefully chosen.
        Parameters are assumed to be independently distributed, meaning there
        is no constraint nor relationship between their values.

        Distributions must be an instance of a class with a ``ppf``
        method.

        Must be specified if `func` is a callable, and ignored otherwise.
    method : Callable or str, default: 'saltelli_2010'
        Method used to compute the first and total Sobol' indices.

        If a callable, its signature must be::

            func(f_A: np.ndarray, f_B: np.ndarray, f_AB: np.ndarray)
            -> tuple[np.ndarray, np.ndarray]

        with ``f_A, f_B`` of shape ``(s, n)`` and ``f_AB`` of shape
        ``(d, s, n)``.
        These arrays contain the function evaluations from three different sets
        of samples.
        The output is a tuple of the first and total indices with
        shape ``(s, d)``.
        This is an advanced feature and misuse can lead to wrong analysis.
    rng : `numpy.random.Generator`, optional
        Pseudorandom number generator state. When `rng` is None, a new
        `numpy.random.Generator` is created using entropy from the
        operating system. Types other than `numpy.random.Generator` are
        passed to `numpy.random.default_rng` to instantiate a ``Generator``.

        .. versionchanged:: 1.15.0

            As part of the `SPEC-007 <https://scientific-python.org/specs/spec-0007/>`_
            transition from use of `numpy.random.RandomState` to
            `numpy.random.Generator`, this keyword was changed from `random_state` to
            `rng`. For an interim period, both keywords will continue to work, although
            only one may be specified at a time. After the interim period, function
            calls using the `random_state` keyword will emit warnings. Following a
            deprecation period, the `random_state` keyword will be removed.

    Returns
    -------
    res : SobolResult
        An object with attributes:

        first_order : ndarray of shape (s, d)
            First order Sobol' indices.
        total_order : ndarray of shape (s, d)
            Total order Sobol' indices.

        And method:

        bootstrap(confidence_level: float, n_resamples: int) -> BootstrapSobolResult
            A method providing confidence intervals on the indices.
            See `scipy.stats.bootstrap` for more details.

            The bootstrapping is done on both first and total order indices,
            and they are available in `BootstrapSobolResult` as attributes
            ``first_order`` and ``total_order``.

    Notes
    -----
    The Sobol' method [1]_, [2]_ is a variance-based Sensitivity Analysis which
    obtains the contribution of each parameter to the variance of the
    quantities of interest (QoIs; i.e., the outputs of `func`).
    Respective contributions can be used to rank the parameters and
    also gauge the complexity of the model by computing the
    model's effective (or mean) dimension.

    .. note::

        Parameters are assumed to be independently distributed. Each
        parameter can still follow any distribution. In fact, the distribution
        is very important and should match the real distribution of the
        parameters.

    It uses a functional decomposition of the variance of the function to
    explore

    .. math::

        \mathbb{V}(Y) = \sum_{i}^{d} \mathbb{V}_i (Y) + \sum_{i<j}^{d}
        \mathbb{V}_{ij}(Y) + ... + \mathbb{V}_{1,2,...,d}(Y),

    introducing conditional variances:

    .. math::

        \mathbb{V}_i(Y) = \mathbb{\mathbb{V}}[\mathbb{E}(Y|x_i)]
        \qquad
        \mathbb{V}_{ij}(Y) = \mathbb{\mathbb{V}}[\mathbb{E}(Y|x_i x_j)]
        - \mathbb{V}_i(Y) - \mathbb{V}_j(Y),

    Sobol' indices are expressed as

    .. math::

        S_i = \frac{\mathbb{V}_i(Y)}{\mathbb{V}[Y]}
        \qquad
        S_{ij} =\frac{\mathbb{V}_{ij}(Y)}{\mathbb{V}[Y]}.

    :math:`S_{i}` corresponds to the first-order term which apprises the
    contribution of the i-th parameter, while :math:`S_{ij}` corresponds to the
    second-order term which informs about the contribution of interactions
    between the i-th and the j-th parameters. These equations can be
    generalized to compute higher order terms; however, they are expensive to
    compute and their interpretation is complex.
    This is why only first order indices are provided.

    Total order indices represent the global contribution of the parameters
    to the variance of the QoI and are defined as:

    .. math::

        S_{T_i} = S_i + \sum_j S_{ij} + \sum_{j,k} S_{ijk} + ...
        = 1 - \frac{\mathbb{V}[\mathbb{E}(Y|x_{\sim i})]}{\mathbb{V}[Y]}.

    First order indices sum to at most 1, while total order indices sum to at
    least 1. If there are no interactions, then first and total order indices
    are equal, and both first and total order indices sum to 1.

    .. warning::

        Negative Sobol' values are due to numerical errors. Increasing the
        number of points `n` should help.

        The number of sample required to have a good analysis increases with
        the dimensionality of the problem. e.g. for a 3 dimension problem,
        consider at minima ``n >= 2**12``. The more complex the model is,
        the more samples will be needed.

        Even for a purely additive model, the indices may not sum to 1 due
        to numerical noise.

    References
    ----------
    .. [1] Sobol, I. M.. "Sensitivity analysis for nonlinear mathematical
       models." Mathematical Modeling and Computational Experiment, 1:407-414,
       1993.
    .. [2] Sobol, I. M. (2001). "Global sensitivity indices for nonlinear
       mathematical models and their Monte Carlo estimates." Mathematics
       and Computers in Simulation, 55(1-3):271-280,
       :doi:`10.1016/S0378-4754(00)00270-6`, 2001.
    .. [3] Saltelli, A. "Making best use of model evaluations to
       compute sensitivity indices."  Computer Physics Communications,
       145(2):280-297, :doi:`10.1016/S0010-4655(02)00280-1`, 2002.
    .. [4] Saltelli, A., M. Ratto, T. Andres, F. Campolongo, J. Cariboni,
       D. Gatelli, M. Saisana, and S. Tarantola. "Global Sensitivity Analysis.
       The Primer." 2007.
    .. [5] Saltelli, A., P. Annoni, I. Azzini, F. Campolongo, M. Ratto, and
       S. Tarantola. "Variance based sensitivity analysis of model
       output. Design and estimator for the total sensitivity index."
       Computer Physics Communications, 181(2):259-270,
       :doi:`10.1016/j.cpc.2009.09.018`, 2010.
    .. [6] Ishigami, T. and T. Homma. "An importance quantification technique
       in uncertainty analysis for computer models." IEEE,
       :doi:`10.1109/ISUMA.1990.151285`, 1990.

    Examples
    --------
    The following is an example with the Ishigami function [6]_

    .. math::

        Y(\mathbf{x}) = \sin x_1 + 7 \sin^2 x_2 + 0.1 x_3^4 \sin x_1,

    with :math:`\mathbf{x} \in [-\pi, \pi]^3`. This function exhibits strong
    non-linearity and non-monotonicity.

    Remember, Sobol' indices assumes that samples are independently
    distributed. In this case we use a uniform distribution on each marginals.

    >>> import numpy as np
    >>> from scipy.stats import sobol_indices, uniform
    >>> rng = np.random.default_rng()
    >>> def f_ishigami(x):
    ...     f_eval = (
    ...         np.sin(x[0])
    ...         + 7 * np.sin(x[1])**2
    ...         + 0.1 * (x[2]**4) * np.sin(x[0])
    ...     )
    ...     return f_eval
    >>> indices = sobol_indices(
    ...     func=f_ishigami, n=1024,
    ...     dists=[
    ...         uniform(loc=-np.pi, scale=2*np.pi),
    ...         uniform(loc=-np.pi, scale=2*np.pi),
    ...         uniform(loc=-np.pi, scale=2*np.pi)
    ...     ],
    ...     rng=rng
    ... )
    >>> indices.first_order
    array([0.31637954, 0.43781162, 0.00318825])
    >>> indices.total_order
    array([0.56122127, 0.44287857, 0.24229595])

    Confidence interval can be obtained using bootstrapping.

    >>> boot = indices.bootstrap(rng=rng)

    Then, this information can be easily visualized.

    >>> import matplotlib.pyplot as plt
    >>> fig, axs = plt.subplots(1, 2, figsize=(9, 4))
    >>> _ = axs[0].errorbar(
    ...     [1, 2, 3], indices.first_order, fmt='o',
    ...     yerr=[
    ...         indices.first_order - boot.first_order.confidence_interval.low,
    ...         boot.first_order.confidence_interval.high - indices.first_order
    ...     ],
    ... )
    >>> axs[0].set_ylabel("First order Sobol' indices")
    >>> axs[0].set_xlabel('Input parameters')
    >>> axs[0].set_xticks([1, 2, 3])
    >>> _ = axs[1].errorbar(
    ...     [1, 2, 3], indices.total_order, fmt='o',
    ...     yerr=[
    ...         indices.total_order - boot.total_order.confidence_interval.low,
    ...         boot.total_order.confidence_interval.high - indices.total_order
    ...     ],
    ... )
    >>> axs[1].set_ylabel("Total order Sobol' indices")
    >>> axs[1].set_xlabel('Input parameters')
    >>> axs[1].set_xticks([1, 2, 3])
    >>> plt.tight_layout()
    >>> plt.show()

    .. note::

        By default, `scipy.stats.uniform` has support ``[0, 1]``.
        Using the parameters ``loc`` and ``scale``, one obtains the uniform
        distribution on ``[loc, loc + scale]``.

    This result is particularly interesting because the first order index
    :math:`S_{x_3} = 0` whereas its total order is :math:`S_{T_{x_3}} = 0.244`.
    This means that higher order interactions with :math:`x_3` are responsible
    for the difference. Almost 25% of the observed variance
    on the QoI is due to the correlations between :math:`x_3` and :math:`x_1`,
    although :math:`x_3` by itself has no impact on the QoI.

    The following gives a visual explanation of Sobol' indices on this
    function. Let's generate 1024 samples in :math:`[-\pi, \pi]^3` and
    calculate the value of the output.

    >>> from scipy.stats import qmc
    >>> n_dim = 3
    >>> p_labels = ['$x_1$', '$x_2$', '$x_3$']
    >>> sample = qmc.Sobol(d=n_dim, rng=rng).random(1024)
    >>> sample = qmc.scale(
    ...     sample=sample,
    ...     l_bounds=[-np.pi, -np.pi, -np.pi],
    ...     u_bounds=[np.pi, np.pi, np.pi]
    ... )
    >>> output = f_ishigami(sample.T)

    Now we can do scatter plots of the output with respect to each parameter.
    This gives a visual way to understand how each parameter impacts the
    output of the function.

    >>> fig, ax = plt.subplots(1, n_dim, figsize=(12, 4))
    >>> for i in range(n_dim):
    ...     xi = sample[:, i]
    ...     ax[i].scatter(xi, output, marker='+')
    ...     ax[i].set_xlabel(p_labels[i])
    >>> ax[0].set_ylabel('Y')
    >>> plt.tight_layout()
    >>> plt.show()

    Now Sobol' goes a step further:
    by conditioning the output value by given values of the parameter
    (black lines), the conditional output mean is computed. It corresponds to
    the term :math:`\mathbb{E}(Y|x_i)`. Taking the variance of this term gives
    the numerator of the Sobol' indices.

    >>> mini = np.min(output)
    >>> maxi = np.max(output)
    >>> n_bins = 10
    >>> bins = np.linspace(-np.pi, np.pi, num=n_bins, endpoint=False)
    >>> dx = bins[1] - bins[0]
    >>> fig, ax = plt.subplots(1, n_dim, figsize=(12, 4))
    >>> for i in range(n_dim):
    ...     xi = sample[:, i]
    ...     ax[i].scatter(xi, output, marker='+')
    ...     ax[i].set_xlabel(p_labels[i])
    ...     for bin_ in bins:
    ...         idx = np.where((bin_ <= xi) & (xi <= bin_ + dx))
    ...         xi_ = xi[idx]
    ...         y_ = output[idx]
    ...         ave_y_ = np.mean(y_)
    ...         ax[i].plot([bin_ + dx/2] * 2, [mini, maxi], c='k')
    ...         ax[i].scatter(bin_ + dx/2, ave_y_, c='r')
    >>> ax[0].set_ylabel('Y')
    >>> plt.tight_layout()
    >>> plt.show()

    Looking at :math:`x_3`, the variance
    of the mean is zero leading to :math:`S_{x_3} = 0`. But we can further
    observe that the variance of the output is not constant along the parameter
    values of :math:`x_3`. This heteroscedasticity is explained by higher order
    interactions. Moreover, a heteroscedasticity is also noticeable on
    :math:`x_1` leading to an interaction between :math:`x_3` and :math:`x_1`.
    On :math:`x_2`, the variance seems to be constant and thus null interaction
    with this parameter can be supposed.

    This case is fairly simple to analyse visually---although it is only a
    qualitative analysis. Nevertheless, when the number of input parameters
    increases such analysis becomes unrealistic as it would be difficult to
    conclude on high-order terms. Hence the benefit of using Sobol' indices.

    """
    rng = check_random_state(rng)

    n_ = int(n)
    if not (n_ & (n_ - 1) == 0) or n != n_:
        raise ValueError(
            "The balance properties of Sobol' points require 'n' "
            "to be a power of 2."
        )
    n = n_

    if not callable(method):
        indices_methods = {
            "saltelli_2010": saltelli_2010,
        }
        try:
            method = method.lower()
            indices_method_ = indices_methods[method]
        except KeyError as exc:
            message = (
                f"{method!r} is not a valid 'method'. It must be one of"
                f" {set(indices_methods)!r} or a callable."
            )
            raise ValueError(message) from exc
    else:
        indices_method_ = method
        sig = inspect.signature(indices_method_)

        if set(sig.parameters) != {'f_A', 'f_B', 'f_AB'}:
            message = (
                "If 'method' is a callable, it must have the following"
                f" signature: {inspect.signature(saltelli_2010)}"
            )
            raise ValueError(message)

    def indices_method(f_A, f_B, f_AB):
        """Wrap indices method to ensure proper output dimension.

        1D when single output, 2D otherwise.
        """
        return np.squeeze(indices_method_(f_A=f_A, f_B=f_B, f_AB=f_AB))

    if callable(func):
        if dists is None:
            raise ValueError(
                "'dists' must be defined when 'func' is a callable."
            )

        def wrapped_func(x):
            return np.atleast_2d(func(x))

        A, B = sample_A_B(n=n, dists=dists, rng=rng)
        AB = sample_AB(A=A, B=B)

        f_A = wrapped_func(A)

        if f_A.shape[1] != n:
            raise ValueError(
                "'func' output should have a shape ``(s, -1)`` with ``s`` "
                "the number of output."
            )

        def funcAB(AB):
            d, d, n = AB.shape
            AB = np.moveaxis(AB, 0, -1).reshape(d, n*d)
            f_AB = wrapped_func(AB)
            return np.moveaxis(f_AB.reshape((-1, n, d)), -1, 0)

        f_B = wrapped_func(B)
        f_AB = funcAB(AB)
    else:
        message = (
            "When 'func' is a dictionary, it must contain the following "
            "keys: 'f_A', 'f_B' and 'f_AB'."
            "'f_A' and 'f_B' should have a shape ``(s, n)`` and 'f_AB' "
            "should have a shape ``(d, s, n)``."
        )
        try:
            f_A, f_B, f_AB = map(lambda arr: arr.copy(), np.atleast_2d(
                func['f_A'], func['f_B'], func['f_AB']
            ))
        except KeyError as exc:
            raise ValueError(message) from exc

        if f_A.shape[1] != n or f_A.shape != f_B.shape or \
                f_AB.shape == f_A.shape or f_AB.shape[-1] % n != 0:
            raise ValueError(message)

    # Normalization by mean
    # Sobol', I. and Levitan, Y. L. (1999). On the use of variance reducing
    # multipliers in monte carlo computations of a global sensitivity index.
    # Computer Physics Communications, 117(1) :52-61.
    mean = np.mean([f_A, f_B], axis=(0, -1)).reshape(-1, 1)
    f_A -= mean
    f_B -= mean
    f_AB -= mean

    # Compute indices
    # Filter warnings for constant output as var = 0
    with np.errstate(divide='ignore', invalid='ignore'):
        first_order, total_order = indices_method(f_A=f_A, f_B=f_B, f_AB=f_AB)

    # null variance means null indices
    first_order[~np.isfinite(first_order)] = 0
    total_order[~np.isfinite(total_order)] = 0

    res = dict(
        first_order=first_order,
        total_order=total_order,
        _indices_method=indices_method,
        _f_A=f_A,
        _f_B=f_B,
        _f_AB=f_AB,
    )

    if callable(func):
        res.update(
            dict(
                _A=A,
                _B=B,
                _AB=AB,
            )
        )

    return SobolResult(**res)


@dataclass
class SobolRankSubsampleResult:
    """Subsampling diagnostics for first-order Sobol' estimates.

    Attributes
    ----------
    confidence_interval : ConfidenceInterval
        Pointwise interval for the full-sample estimator.
    subsampling_distribution : ndarray
        Unscaled subsample estimates; the last axis indexes replicates.
    standard_error : ndarray
        Estimated full-sample standard error, obtained by multiplying
        the sample standard deviation of the replicates by sqrt(b / n).
    subsampling_standard_error : ndarray
        Unscaled standard deviation of the subsample replicates (ddof=1).
    bias : ndarray
        Mean subsample estimate minus the full-sample estimate. This
        measures their discrepancy, not necessarily the bias of the
        full-sample estimator. No bias correction is applied.
    subsample_size : int
        Number of observations in each subsample.
    sample_size : int
        Number of observations in the original sample.
    confidence_level : float
        Level used for the stored confidence interval.
    method : str
        Method used for the stored confidence interval.
    """

    confidence_interval: ConfidenceInterval
    subsampling_distribution: np.ndarray
    standard_error: np.ndarray
    subsampling_standard_error: np.ndarray
    bias: np.ndarray
    subsample_size: int
    sample_size: int
    confidence_level: float
    method: str
    _estimate: np.ndarray = field(repr=False)

    def interval(self, confidence_level=None, *, method=None):
        """Recalculate a pointwise interval from the stored subsamples.

        Parameters
        ----------
        confidence_level : float, optional
            Confidence level strictly between zero and one. Defaults to
            the level used for the stored confidence interval.
        method : {'symmetric', 'equal_tailed'}, optional
            Quantile inversion method. Defaults to the method used for
            the stored confidence interval.

        Returns
        -------
        ci : ConfidenceInterval
            Interval with the same shape as the original statistic.

        Warns
        -----
        DegenerateDataWarning
            At least one replicate distribution is constant or nonfinite.
            Its interval is undefined.

        Notes
        -----
        This computes new quantiles of the same scaled subsampling errors.
        It does not evaluate the model, sort observations, draw new
        subsamples, or modify the stored confidence interval. See
        `SobolRankResult.subsample` for the statistical assumptions.
        """
        if confidence_level is None:
            confidence_level = self.confidence_level
        if method is None:
            method = self.method
        confidence_level = _sobol_rank_validate_interval(confidence_level, method)
        estimate = self._estimate.ravel()
        samples = self.subsampling_distribution.reshape(estimate.size, -1).T
        valid = _sobol_rank_valid_subsamples(estimate, samples)
        factor = np.sqrt(self.subsample_size/self.sample_size)
        low, high = _sobol_rank_interval_from_samples(
            estimate, samples, valid, factor, confidence_level, method,
        )
        if not np.all(valid):
            warnings.warn("Some subsampling distributions are degenerate; "
                          "the corresponding intervals are undefined.",
                          DegenerateDataWarning, stacklevel=2)
        return ConfidenceInterval(low.reshape(self._estimate.shape),
                                  high.reshape(self._estimate.shape))


@dataclass
class SobolRankResult:
    """Rank-based first-order Sobol' estimates and their inference.

    Attributes
    ----------
    first_order : ndarray
        Componentwise indices.
    aggregated_first_order : ndarray
        Indices aggregated across outputs, weighted by their variances.
        Constant output components contribute zero weight.
    n_lags : int
        Maximum lag used for the point estimate and its subsamples.
    cyclic : bool
        Whether products wrap around the sorted sample.
    """

    first_order: np.ndarray
    _x: np.ndarray = field(repr=False)
    _y: np.ndarray = field(repr=False)
    aggregated_first_order: np.ndarray
    n_lags: int = 1
    cyclic: bool = True
    _tie_breakers: dict[int, np.ndarray] = field(default_factory=dict,
                                               repr=False)

    def confidence_interval(self, confidence_level=0.95, *,
                            method="symmetric", n_resamples=999,
                            subsample_size=None, rng=None, aggregate=False,
                            workers=1, batch=None):
        r"""Pointwise confidence intervals by subsampling.

        Parameters
        ----------
        confidence_level : float, default: 0.95
            Confidence level of each interval, strictly between 0 and 1.
        method : {'symmetric', 'equal_tailed'}, default: 'symmetric'
            Use a symmetric interval centered at the full-sample estimate,
            or invert the equal-tailed quantiles of the subsampling errors.
        n_resamples : int, default: 999
            Number of randomly drawn subsamples. Each subsample is drawn
            uniformly without replacement, independently of other subsamples.
            Must be at least two; larger values reduce Monte Carlo error.
        subsample_size : int, optional
            Number of paired observations in each subsample. Must be at least
            four and less than the number of observations. The default is
            max(4, floor(n**0.7)), where n is the original sample size.
            This is a heuristic, not a generally optimal choice.
        rng : int or numpy.random.Generator, optional
            Random number generator or seed used to draw subsamples.
            If None, a new generator is initialized from system entropy.

        aggregate : bool, default: False
            If True, calculate intervals for the aggregated indices.
        workers : int or map-like callable, default: 1
            Parallel execution as described in `subsample`.
        batch : int, optional
            Maximum number of subsamples submitted at once; defaults to 64.

        Returns
        -------
        ci : ConfidenceInterval
            Object with attributes 'low' and 'high', each an array with the
            same shape as the first-order estimates.

        Warns
        -----
        DegenerateDataWarning
            At least one interval is undefined because its subsampling
            distribution is constant or contains undefined estimates.
            The corresponding interval endpoints are NaN.

        Notes
        -----
        Subsampling [1]_ avoids creating new ties through repeated
        observations. Existing ties use the random tie-breaking priorities
        of the full-sample estimate. Let :math:`\widehat S_n` be the full-sample
        estimate and :math:`\widehat S_{b,j}` the estimate from subsample
        :math:`j` of size :math:`b`. Define the subsampling errors

        .. math::

            e_j = \sqrt{b/n}(\widehat S_{b,j}-\widehat S_n).

        Let :math:`\alpha` be one minus the confidence level. The symmetric
        interval uses the :math:`(1-\alpha)`-quantile :math:`q` of the
        absolute errors :math:`|e_j|`:

        .. math::

            [\widehat S_n-q,\widehat S_n+q].

        For the equal-tailed interval, let :math:`q_p` be the p-quantile
        of the signed errors. The resulting interval is

        .. math::

            [\widehat S_n-q_{1-\alpha/2},\widehat S_n-q_{\alpha/2}].

        The intervals are not clipped to [0, 1].

        This is an asymptotic procedure for IID observations when the
        root-n centered estimator has a continuous, nondegenerate limiting
        distribution and the subsample size tends to infinity with
        :math:`b/n\to 0`. These conditions do not hold for all models or
        all data sets, in particular when the asymptotic variance vanishes.
        Finite-sample coverage is not guaranteed. The intervals are
        marginal, not simultaneous across multiple inputs or outputs,
        and are sensitive to the subsample size.

        See Also
        --------
        subsample : Return the interval together with subsampling diagnostics.

        References
        ----------
        .. [1] D. N. Politis and J. P. Romano, "Large Sample Confidence
               Regions Based on Subsamples under Minimal Assumptions",
               Annals of Statistics 22(4), 2031-2050, 1994.
               :doi:`10.1214/aos/1176325770`
        """
        return self.subsample(
            confidence_level, method=method, n_resamples=n_resamples,
            subsample_size=subsample_size, rng=rng, aggregate=aggregate,
            workers=workers, batch=batch,
        ).confidence_interval

    def subsample(self, confidence_level=0.95, *, method="symmetric",
                  n_resamples=999, subsample_size=None, rng=None,
                  aggregate=False, workers=1, batch=None):
        r"""Estimate sampling uncertainty and return the subsampling diagnostics.

        Parameters
        ----------
        confidence_level : float, default: 0.95
            Pointwise confidence level, strictly between zero and one.
        method : {'symmetric', 'equal_tailed'}, default: 'symmetric'
            Invert the absolute or equal-tailed quantiles of subsampling errors.
        n_resamples : int, default: 999
            Number of subsamples drawn independently without replacement.
        subsample_size : int, optional
            Number of paired observations per subsample. At least four
            and less than the original sample size. The default is
            max(4, floor(n**0.7)), a heuristic.
        rng : int or numpy.random.Generator, optional
            Random-number generator or seed.
        aggregate : bool, default: False
            If True, calculate diagnostics for the variance-weighted
            aggregate instead of the componentwise estimates.
        workers : int or map-like callable, default: 1
            Number of worker processes (-1 uses all available CPUs),
            or a callable with signature workers(func, iterable) that
            returns results in input order. For multiprocessing, the
            main module must be importable by the worker processes.
        batch : int, optional
            Maximum number of subsamples submitted to workers at once.
            The default is 64.

        Returns
        -------
        result : SobolRankSubsampleResult
            Confidence interval, raw subsampling distribution, standard
            error, unscaled subsampling standard error and bias diagnostic.

        Warns
        -----
        DegenerateDataWarning
            At least one replicate distribution is constant or nonfinite.
            Its interval and uncertainty diagnostics are NaN.

        Notes
        -----
        Paired subsampling [1]_ avoids creating new ties through repeated
        observations. The random tie-breaking priorities of the full sample
        are retained on each subsample. Let :math:`\widehat S_n` be the full-sample
        estimate and :math:`\widehat S_{b,j}` the estimate on subsample
        :math:`j`. Define the subsampling errors

        .. math::

            e_j = \sqrt{b/n}(\widehat S_{b,j}-\widehat S_n).

        At confidence level :math:`1-\alpha`, the symmetric interval
        uses the :math:`1-\alpha` quantile :math:`q` of
        :math:`|e_j|` and has endpoints
        :math:`\widehat S_n-q,\widehat S_n+q`.
        The equal-tailed interval has endpoints
        :math:`\widehat S_n-q_{1-\alpha/2},\widehat S_n-q_{\alpha/2}`
        using quantiles of the signed errors.

        The standard error estimates the full-sample uncertainty by
        scaling the sample standard deviation of the replicates by
        :math:`\sqrt{b/n}`. The reported bias is the unscaled difference
        between the average subsample estimate and the full-sample
        estimate; it is not a generally consistent estimate of the
        full-sample bias. The raw distribution and its unscaled
        standard deviation are also available for diagnostics.
        No clipping or bias correction is performed.

        These intervals are asymptotic and marginal, not simultaneous.
        They require IID observations and a continuous, nondegenerate
        root-n centered limiting distribution, with b growing and b/n
        tending to zero. Finite-sample coverage is not guaranteed.
        Aggregate statistics recompute variance weights on every
        subsample. The random samples are generated in a fixed order
        in the calling process, independently of the worker count. Use
        the result's `interval` method to obtain other confidence levels
        or interval methods from those same draws without resampling.

        References
        ----------
        .. [1] D. N. Politis and J. P. Romano, "Large Sample Confidence
               Regions Based on Subsamples under Minimal Assumptions",
               Annals of Statistics 22(4), 2031-2050, 1994.
               :doi:`10.1214/aos/1176325770`
        """
        confidence_level = _sobol_rank_validate_interval(confidence_level, method)
        if not isinstance(aggregate, (bool, np.bool_)):
            raise ValueError("`aggregate` must be a boolean.")

        n = len(self._x)
        if n < 5:
            raise ValueError("At least five observations are required for "
                             "subsampling confidence intervals.")
        try:
            n_resamples = operator.index(n_resamples)
        except TypeError as exc:
            raise ValueError("`n_resamples` must be an integer.") from exc
        if n_resamples < 2:
            raise ValueError("`n_resamples` must be at least two.")

        if subsample_size is None:
            b = max(4, int(n**0.7))
        else:
            try:
                b = operator.index(subsample_size)
            except TypeError as exc:
                raise ValueError("`subsample_size` must be an integer.") from exc
        if not 4 <= b < n:
            raise ValueError("`subsample_size` must be at least four and "
                             "less than the number of observations.")

        if b <= self.n_lags:
            raise ValueError("`subsample_size` must exceed `n_lags`.")

        if batch is None:
            batch = 64
        try:
            batch = operator.index(batch)
        except TypeError as exc:
            raise ValueError("`batch` must be a positive integer.") from exc
        if batch < 1:
            raise ValueError("`batch` must be a positive integer.")
        if not callable(workers):
            try:
                workers = operator.index(workers)
            except TypeError as exc:
                raise ValueError("`workers` must be -1, a positive integer "
                                 "or a map-like callable.") from exc
            if workers != -1 and workers < 1:
                raise ValueError("`workers` must be -1 or a positive integer.")

        rng = np.random.default_rng(rng)
        statistic = self.aggregated_first_order if aggregate else self.first_order
        estimate = statistic.ravel()
        samples = np.empty((n_resamples, estimate.size), dtype=estimate.dtype)
        y = self._y[:, None] if self._y.ndim == 1 else self._y
        task = partial(_sobol_rank_subsample, aggregate=aggregate,
                       n_lags=self.n_lags, cyclic=self.cyclic)
        with MapWrapper(workers) as mapper:
            for start in range(0, n_resamples, batch):
                stop = min(start + batch, n_resamples)
                selections = (rng.choice(n, size=b, replace=False)
                              for _ in range(stop - start))
                # Transfer only the selected observations to worker processes,
                # not the whole design for each replicate.
                subset = ((self._x[idx], y[idx],
                           {i: keys[idx]
                            for i, keys in self._tie_breakers.items()})
                          for idx in selections)
                samples[start:stop] = list(mapper(task, subset))

        valid = _sobol_rank_valid_subsamples(estimate, samples)
        factor = np.sqrt(b/n)
        std = np.full_like(estimate, np.nan)
        raw_std = np.full_like(estimate, np.nan)
        bias = np.full_like(estimate, np.nan)
        if np.any(valid):
            selected = samples[:, valid]
            raw_std[valid] = np.std(selected, axis=0, ddof=1)
            std[valid] = factor * raw_std[valid]
            bias[valid] = np.mean(selected, axis=0) - estimate[valid]
        low, high = _sobol_rank_interval_from_samples(
            estimate, samples, valid, factor, confidence_level, method,
        )
        if not np.all(valid):
            warnings.warn("Some subsampling distributions are degenerate; "
                          "the corresponding intervals are undefined.",
                          DegenerateDataWarning, stacklevel=2)

        shape = statistic.shape
        ci = ConfidenceInterval(low.reshape(shape), high.reshape(shape))
        return SobolRankSubsampleResult(
            ci, samples.T.reshape(shape + (n_resamples,)),
            std.reshape(shape), raw_std.reshape(shape), bias.reshape(shape), b,
            n, confidence_level, method, statistic.copy(),
        )

    def plot(self, *, ax=None, aggregate=True, output=0, ci=None, labels=None):
        """Plot first-order indices with optional precomputed intervals.

        Parameters
        ----------
        ax : matplotlib.axes.Axes, optional
            Axes on which to plot. If omitted, create new axes.
        aggregate : bool, default: True
            Plot the aggregated indices; if False, plot one output component.
        output : int, default: 0
            Output component when `aggregate` is False.
        ci : ConfidenceInterval, optional
            Precomputed interval matching the selected indices. A full
            componentwise interval can be supplied when aggregate=False.
        labels : sequence of str, optional
            Labels of the input variables.

        Returns
        -------
        ax : matplotlib.axes.Axes
            The axes containing the plot. Matplotlib is only required
            when this method is used.
        """
        if not isinstance(aggregate, (bool, np.bool_)):
            raise ValueError("`aggregate` must be a boolean.")
        if aggregate:
            values = self.aggregated_first_order
        else:
            output = operator.index(output)
            components = np.atleast_2d(self.first_order)
            if not 0 <= output < len(components):
                raise ValueError("`output` is outside the available components.")
            values = components[output]

        if ci is not None:
            low, high = np.asarray(ci.low), np.asarray(ci.high)
            if (not aggregate and low.shape == high.shape
                    and low.shape == self.first_order.shape):
                low, high = np.atleast_2d(low)[output], np.atleast_2d(high)[output]
            if low.shape != values.shape or high.shape != values.shape:
                raise ValueError("`ci` must match the plotted indices.")
        if labels is None:
            labels = [str(i + 1) for i in range(len(values))]
        if len(labels) != len(values):
            raise ValueError("`labels` must contain one entry per input.")

        if ax is None:
            import matplotlib.pyplot as plt
            _, ax = plt.subplots()
        positions = np.arange(len(values))
        ax.plot(positions, values, "o", label="First order")
        if ci is not None:
            ax.vlines(positions, low, high, label="Confidence interval")
        ax.set_xticks(positions, labels=labels)
        ax.set_xlabel("Input")
        ax.set_ylabel("Sobol' index")
        return ax


def _sobol_rank_validate_interval(confidence_level, method):
    confidence_level = float(confidence_level)
    if not 0 < confidence_level < 1:
        raise ValueError("`confidence_level` must be strictly between 0 and 1.")
    if method not in ("symmetric", "equal_tailed"):
        raise ValueError("`method` must be 'symmetric' or 'equal_tailed'.")
    return confidence_level


def _sobol_rank_valid_subsamples(estimate, samples):
    valid = np.isfinite(estimate) & np.all(np.isfinite(samples), axis=0)
    valid[valid] = np.ptp(samples[:, valid], axis=0) > 0
    return valid


def _sobol_rank_interval_from_samples(estimate, samples, valid, factor,
                                     confidence_level, method):
    """Apply the same interval formula to original or reused draws."""
    low = np.full_like(estimate, np.nan)
    high = np.full_like(estimate, np.nan)
    if np.any(valid):
        errors = factor * (samples[:, valid] - estimate[valid])
        if method == "symmetric":
            radius = np.quantile(np.abs(errors), confidence_level, axis=0)
            low[valid] = estimate[valid] - radius
            high[valid] = estimate[valid] + radius
        else:
            alpha = 1 - confidence_level
            q_low, q_high = np.quantile(errors, [alpha/2, 1-alpha/2], axis=0)
            low[valid] = estimate[valid] - q_high
            high[valid] = estimate[valid] - q_low
    return low, high


@xp_capabilities(np_only=True, reason="Uses NumPy sorting and validation.")
def sobol_rank(x, y=None, *, model=None, return_result=False,
               n_lags=1, cyclic=None, rng=None):
    r"""Estimate first-order Sobol' indices from paired sample data.

    Compute first-order global sensitivity indices using the rank-based
    estimator of Gamboa et al. [1]_. A single sample of inputs and model
    evaluations is sufficient; a pick-freeze design is not needed.

    Parameters
    ----------
    x : array_like, shape (n, d) or (n,)
        Real, finite input observations. Rows represent the `n` independent
        realizations and columns the `d` input variables. The input
        variables are assumed to be independent. Continuous, discrete
        and mixed real-valued inputs are accepted; tied observations
        within each column are ordered randomly. At least two observations
        are required.
    y : array_like, shape (n,) or (n, s), optional
        Real, finite model outputs paired with the rows of `x`. If there are
        multiple output variables, indices are computed separately for
        each of the `s` columns. Supply either `y` or `model`, not both.
    model : callable or object with a predict method, optional
        A vectorized callable accepting an array of shape (n, d) and
        returning outputs of shape (n,) or (n, s), or an object whose
        callable `predict` method has the same signature. If the object
        is itself callable, it is called directly. The model is evaluated
        once on the supplied design; no additional samples are generated.
        It must not modify its inputs.
    return_result : bool, default: False
        If True, return a result object retaining copies of the input data,
        with a method for computing subsampling confidence intervals.
    n_lags : int, default: 1
        Average estimates for lags 1 through `n_lags`. Must be positive
        and less than the number of observations.
    cyclic : bool or None, optional
        If True, wrap products around the sorted sample at each lag.
        If False, use only pairs within the sample. The default (None)
        preserves the cyclic estimator for one lag and uses noncyclic
        pairs when averaging multiple lags.
    rng : int or numpy.random.Generator, optional
        Random number generator or seed for uniformly breaking ties in
        each input column. If None, a new generator is initialized from
        system entropy. When there are no input ties, the estimate is
        deterministic and no random numbers are drawn.

    Returns
    -------
    res : ndarray or SobolRankResult
        Estimated first-order Sobol' indices, of shape (d,) for
        one-dimensional `y` or (s, d) for two-dimensional `y`.
        A constant output has undefined indices, so its entries are NaN.
        If `return_result` is True, the estimates are available in the
        `first_order` attribute of the result. It also exposes
        `aggregated_first_order` and methods `confidence_interval`,
        `subsample` and `plot`.

    Warns
    -----
    ConstantInputWarning
        At least one output column is constant.

    See Also
    --------
    sobol_indices : Estimate first-order and total-order Sobol' indices
        using a pick-freeze design.
    sobol_knn : Estimate closed and total-order indices from paired data.
    chatterjeexi : Chatterjee's rank correlation coefficient.

    Notes
    -----
    .. versionadded:: 2.1.0

    The first-order Sobol' index of input :math:`X_i` for scalar output
    :math:`Y` with finite, nonzero variance is

    .. math::

        S_i = \frac{\operatorname{Var}(\mathbb{E}[Y\mid X_i])}
                    {\operatorname{Var}(Y)}.

    Let :math:`y_{(j;i)}` denote the output paired with the :math:`j`-th
    smallest observation of input :math:`X_i`, and define
    :math:`y_{(n+1;i)} = y_{(1;i)}`. The rank estimator in [1]_, Section 4,
    is

    .. math::

        \widehat S_i =
        \frac{\sum_{j=1}^n (y_{(j;i)}-\bar y)
                          (y_{(j+1;i)}-\bar y)}
             {\sum_{j=1}^n (y_j-\bar y)^2}.

    Centering the values before forming the products is algebraically
    equivalent to the cyclic estimator and avoids cancellation when
    the output has a large mean. Sorting each input requires
    :math:`O(n\log n)` time per variable. All indices use the same
    `n` model evaluations, in contrast to pick-freeze designs [2]_.

    With `n_lags` greater than one, average the lagged estimators inspired
    by Klein and Rochet [5]_. For noncyclic pairs, writing
    :math:`z_j=y_{(j;i)}-\bar y` and :math:`K` for `n_lags`,

    .. math::

        \widehat S_i =
        \frac{1}{K}\sum_{\ell=1}^{K}
        \frac{\sum_{j=1}^{n-\ell}z_j z_{j+\ell}/(n-\ell)}
             {\sum_{j=1}^n z_j^2/n}.

    Centering preserves invariance to shifts of the output even without
    cyclic pairing. The cyclic variant includes all n pairs per lag.
    More lags cost :math:`O(Kn)` per input and output and may reduce
    variance at the expense of bias. The asymptotic efficiency result
    in [5]_ requires a growing lag count under their regularity conditions;
    a fixed lag count does not guarantee efficiency. Subsampling uses
    the same lag count and boundary convention and requires a subsample
    size larger than `n_lags`.

    By the law of total variance, the first-order index can also be
    expressed in terms of the residual variance:

    .. math::

        S_i = 1 - \frac{\mathbb{E}[\operatorname{Var}(Y\mid X_i)]}
                         {\operatorname{Var}(Y)}.

    Devroye et al. [3]_ study a related nearest-neighbor estimator of
    the residual variance. By default this function uses the cyclic
    rank-based estimator of [1]_.

    The assumptions for consistency and asymptotic normality for
    continuous inputs are discussed in [1]_. Although the population indices are between zero
    and one, finite-sample estimates can be negative, and the sum of
    estimated first-order indices is not constrained to one.
    No clipping or renormalization is performed.

    For vector-valued responses the aggregated index is the sum of the
    componentwise conditional-mean variances divided by the sum of the
    componentwise variances, equivalently a variance-weighted mean of the
    componentwise indices. Constant components contribute zero weight.
    The aggregate is undefined when every output is constant.

    Tied input observations are ordered uniformly at random, independently
    of the outputs, following the tie-breaking convention of Chatterjee
    [6]_. A separate random ordering is used for each tied input column.
    The same ordering is shared by all output components and lags and
    retained in subsamples. The original continuous-input asymptotic
    normality and inference results do not automatically extend to
    discrete or mixed inputs. Output ties are allowed. The function
    does not provide interaction or total-order indices. Pointwise
    subsampling confidence intervals [4]_ are available when
    `return_result=True`, under the conditions described in the
    result's `confidence_interval` method. For dependent inputs, the ratios
    of conditional variances need not obey the independent-input Sobol'
    variance decomposition.

    References
    ----------
    .. [1] F. Gamboa, P. Gremaud, T. Klein and A. Lagnoux, "Global
           sensitivity analysis: A novel generation of mighty estimators
           based on rank statistics", Bernoulli 28(4), 2345-2374, 2022.
           :doi:`10.3150/21-BEJ1421`
    .. [2] F. Gamboa, A. Janon, T. Klein, A. Lagnoux and C. Prieur,
           "Statistical inference for Sobol pick-freeze Monte Carlo method",
           Statistics 50(4), 881-902, 2016.
           :doi:`10.1080/02331888.2015.1105803`
    .. [3] L. Devroye, L. Györfi, G. Lugosi and H. Walk, "A nearest
           neighbor estimate of the residual variance", Electronic
           Journal of Statistics 12(1), 1752-1778, 2018.
           :doi:`10.1214/18-EJS1438`
    .. [4] D. N. Politis and J. P. Romano, "Large Sample Confidence
           Regions Based on Subsamples under Minimal Assumptions",
           Annals of Statistics 22(4), 2031-2050, 1994.
           :doi:`10.1214/aos/1176325770`

    .. [5] T. Klein and P. Rochet, "Efficiency of the averaged rank-based
           estimator for first order Sobol index inference", Statistics &
           Probability Letters 207, 110015, 2024.
           :doi:`10.1016/j.spl.2023.110015`
    .. [6] S. Chatterjee, "A New Coefficient of Correlation", Journal of
           the American Statistical Association 116(536), 2009-2022, 2021.
           :doi:`10.1080/01621459.2020.1758115`

    Examples
    --------
    For three independent uniform inputs with
    :math:`Y = X_1 + 2X_2`, the theoretical first-order indices are
    :math:`(1/5, 4/5, 0)`.

    >>> import numpy as np
    >>> from scipy.stats import sobol_rank
    >>> rng = np.random.default_rng(42)
    >>> x = rng.random((20_000, 3))
    >>> y = x[:, 0] + 2*x[:, 1]
    >>> np.allclose(sobol_rank(x, y), [0.2, 0.8, 0.0], atol=0.03)
    True

    Average the first five lagged estimates without cyclic pairing.

    >>> np.allclose(sobol_rank(x, y, n_lags=5), [0.2, 0.8, 0.0], atol=0.03)
    True

    Discrete inputs are supported by breaking ties at random. A seed
    makes the estimate reproducible.

    >>> x_discrete = rng.integers(0, 2, size=(20_000, 2))
    >>> y_discrete = x_discrete[:, 0] + 2*x_discrete[:, 1]
    >>> np.allclose(sobol_rank(x_discrete, y_discrete, rng=42),
    ...             [0.2, 0.8], atol=0.03)
    True

    Confidence intervals can be calculated from the same paired sample,
    without further model evaluations. Here, we request a result object
    and a 95% pointwise interval for each first-order index.

    >>> res = sobol_rank(x, y, return_result=True)
    >>> ci = res.confidence_interval(rng=42, n_resamples=199)
    >>> ci.low.shape, ci.high.shape
    ((3,), (3,))

    Multiple outputs can be analyzed with the same input sample.

    >>> y = np.column_stack((x[:, 0], x[:, 1]))
    >>> np.allclose(sobol_rank(x, y), [[1, 0, 0], [0, 1, 0]], atol=0.03)
    True

    Evaluate a model directly and access the aggregated estimates and
    subsampling diagnostics.

    >>> res = sobol_rank(x, model=lambda z: z[:, :2], return_result=True)
    >>> np.allclose(res.aggregated_first_order, [0.5, 0.5, 0], atol=0.03)
    True
    >>> diagnostics = res.subsample(n_resamples=19, rng=42, aggregate=True)
    >>> diagnostics.subsampling_distribution.shape
    (3, 19)
    >>> diagnostics.standard_error.shape
    (3,)

    A fitted estimator object with a vectorized predict method can also
    be passed directly as the model. For example, an estimator exposing
    the following interface requires no adapter or additional dependency.

    >>> class Predictor:
    ...     def predict(self, design):
    ...         return design[:, 0] + 2*design[:, 1]
    >>> np.allclose(sobol_rank(x, model=Predictor()), [0.2, 0.8, 0], atol=0.03)
    True

    Reuse the same draws to calculate other confidence levels.

    >>> ci90 = diagnostics.interval(0.90)
    >>> ci99 = diagnostics.interval(0.99)
    >>> bool(np.all(ci99.high - ci99.low >= ci90.high - ci90.low))
    True
    """
    x, y, scalar_output = _sobol_sample_data(x, y, model)
    if not isinstance(return_result, (bool, np.bool_)):
        raise ValueError("`return_result` must be a boolean.")
    if isinstance(n_lags, (bool, np.bool_)):
        raise ValueError("`n_lags` must be a positive integer.")
    try:
        n_lags = operator.index(n_lags)
    except TypeError as exc:
        raise ValueError("`n_lags` must be a positive integer.") from exc
    if not 1 <= n_lags < len(x):
        raise ValueError("`n_lags` must be positive and less than the "
                         "number of observations.")
    if cyclic is None:
        cyclic = n_lags == 1
    elif not isinstance(cyclic, (bool, np.bool_)):
        raise ValueError("`cyclic` must be a boolean or None.")
    y_original = y[:, 0] if scalar_output else y

    rng = np.random.default_rng(rng)
    indices, aggregated, constant, tie_breakers = _sobol_rank_estimate(
        x, y, n_lags=n_lags, cyclic=cyclic, rng=rng)
    if np.any(constant):
        warnings.warn("An output is constant; its Sobol' indices are undefined.",
                      ConstantInputWarning, stacklevel=2)
    first_order = indices[0] if scalar_output else indices
    if return_result:
        return SobolRankResult(first_order, x.copy(), y_original.copy(),
                               aggregated, n_lags, cyclic,
                               _tie_breakers=tie_breakers)
    return first_order


def _sobol_sample_data(x, y, model):
    x = np.asarray(x)
    if x.ndim not in (1, 2):
        raise ValueError("`x` must be one- or two-dimensional.")
    x = x[:, None] if x.ndim == 1 else x
    if len(x) < 2 or x.shape[1] == 0:
        raise ValueError("`x` must contain at least two observations and one column.")
    if x.dtype.kind not in "biuf" or not np.all(np.isfinite(x)):
        raise ValueError("`x` must contain only finite real-valued observations.")
    if (y is None) == (model is None):
        raise ValueError("Supply exactly one of `y` and `model`.")
    if model is not None:
        evaluate = model if callable(model) else getattr(model, "predict", None)
        if not callable(evaluate):
            raise ValueError("`model` must be callable or have a callable "
                             "`predict` method.")
        y = evaluate(x)
    y = np.asarray(y)
    if y.ndim not in (1, 2):
        raise ValueError("`y` must be one- or two-dimensional.")
    scalar_output = y.ndim == 1
    y = y[:, None] if y.ndim == 1 else y
    if len(x) != len(y):
        raise ValueError("`x` and `y` must have the same number of rows.")
    if y.shape[1] == 0:
        raise ValueError("`y` must contain at least one column.")
    if y.dtype.kind not in "biuf" or not np.all(np.isfinite(y)):
        raise ValueError("`y` must contain only finite real-valued observations.")
    return x, y, scalar_output


def _sobol_centered_outputs(y):
    # Removing a common origin before scaling preserves differences
    # between nearly equal, large outputs. If the subtraction overflows
    # for a column, scale that column first.
    overflow_factor = np.ones(y.shape[1], dtype=np.result_type(y.dtype, np.float64))
    if y.dtype.kind in "iu":
        # Unsigned subtraction of the column minimum gives the exact
        # nonnegative integer differences, even for signed integer data.
        origin = np.min(y, axis=0).astype(np.uint64)
        centered = (y.astype(np.uint64) - origin).astype(np.float64)
    else:
        y = y.astype(np.result_type(y.dtype, np.float64), copy=False)
        with np.errstate(over='ignore'):
            centered = y - y[0]
        overflow = ~np.all(np.isfinite(centered), axis=0)
        if np.any(overflow):
            z = y[:, overflow]
            overflow_factor[overflow] = np.max(np.abs(z), axis=0)
            z = z / overflow_factor[overflow]
            centered[:, overflow] = z - z[0]

    scale = np.max(np.abs(centered), axis=0)
    constant = scale == 0
    centered /= np.where(constant, 1, scale)
    centered -= np.mean(centered, axis=0)
    denominator = np.sum(centered**2, axis=0)
    return centered, denominator, scale, overflow_factor


def _sobol_aggregate(indices, denominator, scale, overflow_factor):
    # Recover the relative unscaled variances without forming potentially
    # overflowing squares. Constants have zero weight, not NaN weight.
    valid = denominator > 0
    if indices.shape[0] == 1:
        aggregated = indices[0].copy()
    elif np.any(valid):
        log_weight = (2*np.log(scale[valid]) + 2*np.log(overflow_factor[valid])
                      + np.log(denominator[valid]))
        with np.errstate(under="ignore"):
            weights = np.exp(log_weight - np.max(log_weight))
            weights /= np.sum(weights)
        aggregated = weights @ indices[valid]
    else:
        aggregated = np.full(indices.shape[1], np.nan, dtype=indices.dtype)
    return aggregated


def _sobol_rank_estimate(x, y, *, rng=None, tie_breakers=None,
                         n_lags=1, cyclic=True):
    """Compute estimates and retain the random tie-breaking priorities."""
    if tie_breakers is None:
        tie_breakers = {}
    centered, denominator, scale, overflow_factor = _sobol_centered_outputs(y)
    constant = scale == 0
    # Work on one input at a time; the outputs are sorted according to
    # the input ranks, not according to their own values.
    indices = np.empty((y.shape[1], x.shape[1]), dtype=centered.dtype)
    for i, xi in enumerate(x.T):
        if i in tie_breakers:
            order = np.lexsort((tie_breakers[i], xi))
        else:
            order = np.argsort(xi)
            sorted_x = xi[order]
            if np.any(sorted_x[1:] == sorted_x[:-1]):
                # Unique random priorities give a uniform ordering within
                # each tie block without possible random-key collisions.
                tie_breakers[i] = rng.permutation(len(xi))
                order = np.lexsort((tie_breakers[i], xi))
        ordered = centered[order]
        numerator = np.zeros_like(denominator)
        n = len(ordered)
        for lag in range(1, n_lags + 1):
            products = np.sum(ordered[:-lag] * ordered[lag:], axis=0)
            if cyclic:
                products += np.sum(ordered[-lag:] * ordered[:lag], axis=0)
            else:
                products *= n / (n - lag)
            numerator += products
        numerator /= n_lags
        indices[:, i] = np.divide(numerator, denominator,
                                  out=np.full_like(numerator, np.nan),
                                  where=denominator != 0)

    aggregated = _sobol_aggregate(indices, denominator, scale, overflow_factor)
    return indices, aggregated, constant, tie_breakers


def _sobol_rank_subsample(subset, *, aggregate, n_lags=1, cyclic=True):
    # Restrict the full-sample random priorities to the selected rows.
    # Sampling without replacement cannot create new ties. Workers do
    # not draw random tie-breakers or evaluate the model again.
    x, y, tie_breakers = subset
    indices, aggregated, _, _ = _sobol_rank_estimate(
        x, y, tie_breakers=tie_breakers, n_lags=n_lags, cyclic=cyclic)
    return aggregated if aggregate else indices.ravel()


@dataclass
class SobolKNNResult:
    """Closed and total-order Sobol' indices for groups of inputs.

    Attributes
    ----------
    groups : tuple of tuple of int
        Sorted input column indices in each group, in the requested group order.
    closed : ndarray
        Componentwise closed (group) indices.
    total_order : ndarray or None
        Componentwise total-order indices, or None if not requested.
    aggregated_closed : ndarray
        Closed indices weighted by the output component variances.
    aggregated_total_order : ndarray or None
        Total-order indices weighted by the output component variances,
        or None if not requested.
    """

    groups: tuple[tuple[int, ...], ...]
    closed: np.ndarray
    total_order: np.ndarray | None
    aggregated_closed: np.ndarray
    aggregated_total_order: np.ndarray | None


@xp_capabilities(np_only=True, reason="Uses a CPU spatial tree.")
def sobol_knn(x, y=None, *, model=None, groups=None, n_neighbors=1,
              total_order=False, workers=1):
    r"""Estimate closed and total-order Sobol' indices from paired data.

    Use a nearest-neighbor estimator of the residual variance [1]_ to
    estimate sensitivity indices for arbitrary groups of input variables.
    Only one sample of inputs and model outputs is needed.

    Parameters
    ----------
    x : array_like, shape (n, d) or (n,)
        Real, finite input observations, with independent rows and
        at least two observations. Input variables must be independent
        for the usual interpretation of total-order Sobol' indices.
        Neighbors are selected by Euclidean distance within each group;
        rescale input columns before calling if their units differ.
    y : array_like, shape (n,) or (n, s), optional
        Real, finite responses paired with the rows of `x`. Indices
        are computed for each output component. Supply either `y`
        or `model`, not both.
    model : callable or object with a predict method, optional
        Vectorized model with the same interface as in `sobol_rank`.
        It is evaluated exactly once, on `x`.
    groups : sequence of sequences of int, optional
        Groups of zero-based input column indices, e.g.
        [(0,), (1, 2)]. Columns may appear in multiple groups, but
        not twice within one group. An empty group is allowed; its
        closed index is zero. By default, use all singleton groups.
    n_neighbors : int, default: 1
        Number of other observations used for each point, between
        one and n - 1 inclusive. Larger values average more pairs
        but can increase smoothing bias.
    total_order : bool, default: False
        If True, also estimate the total-order index for each group by
        using its complement. By default, only closed indices are computed.
        Total-order estimation may be costly and statistically inaccurate
        when the complement has many input variables.
    workers : int, default: 1
        Number of threads used for the spatial queries. Use -1 for all
        available processors.

    Returns
    -------
    res : SobolKNNResult
        The `closed` and `total_order` fields have shape (g,) for a
        one-dimensional response or (s, g) for a two-dimensional
        response, where g is the number of groups. A constant output
        component has undefined indices (NaN). The aggregated fields
        have shape (g,) and weight the componentwise estimates by
        their variances, excluding constant components.
        Both total-order fields are None if `total_order` is False.

    Warns
    -----
    ConstantInputWarning
        At least one output component is constant.

    See Also
    --------
    sobol_rank : Rank-based estimator of first-order indices.
    sobol_indices : Pick-freeze first-order and total-order estimators.
    scipy.spatial.cKDTree : Nearest-neighbor search.

    Notes
    -----
    .. versionadded:: 2.1.0

    For an output Y with finite, nonzero variance, the closed index
    of a set A of input columns is

    .. math::

        S_A = \frac{\operatorname{Var}(\mathbb{E}[Y\mid X_A])}
                     {\operatorname{Var}(Y)}
            = 1 - \frac{\mathbb{E}[\operatorname{Var}(Y\mid X_A)]}
                         {\operatorname{Var}(Y)}.

    For a deterministic model with independent inputs, the total-order
    index includes all ANOVA contributions involving at least one
    variable in A and equals :math:`1-S_{A^c}`, where :math:`A^c`
    is the complement of A. For dependent inputs, this complement
    identity still defines a conditional-variance ratio, but it does
    not have the same ANOVA interpretation. Input independence and
    determinism are not checked.

    Let :math:`N_k(i; A)` be the k nearest *other* rows to row i
    in the columns A. With :math:`\bar y` the sample mean, the
    estimate for a nonempty A is

    .. math::

        \widehat S_A = 1 -
        \frac{\sum_{i=1}^n\sum_{j\in N_k(i;A)}(y_i-y_j)^2}
             {2k\sum_{i=1}^n(y_i-\bar y)^2}.

    For k=1, this is the squared-difference residual-variance estimator
    described in [1]_, Equation (7), with earlier work in [2]_, normalized
    by the empirical variance. For larger k, this implementation averages
    squared differences over k neighbors. The related estimator in [3]_
    instead uses sample splitting and cross-products. See [4]_ and [5]_
    for sensitivity analysis based on paired samples.
    Unlike the cyclic estimator in `sobol_rank`, the nearest-neighbor
    graph can be directed, with unequal in-degrees. The estimate
    is not necessarily identical even for singleton groups.

    Exact Euclidean queries use a spatial tree [6]_. Self-neighbors
    are excluded even when input rows coincide. Ties in distance can
    be resolved in the tree's internal order; results with ties can
    depend on the ordering of rows. In particular, deterministic tie
    selection can lead to inconsistency; the random tie-breaking scheme
    in [5]_ is not implemented here. The coordinates are represented
    in double precision for the search. No clipping or normalization
    of the estimates is applied; sampling error can produce negative
    closed indices or total-order indices above one.

    Nearest-neighbor smoothing bias can be substantial for large
    groups or small samples. The dimension of the conditioning set
    also affects tree search cost. For a singleton total-order index,
    neighbors are found in d - 1 dimensions, rather than one dimension
    as for a first-order index. Thus total-order estimation is opt-in.
    These point estimators do not
    currently provide confidence intervals: inference for the rank
    estimator is not automatically valid for the nearest-neighbor
    estimator.

    References
    ----------
    .. [1] E. Liitiäinen, F. Corona and A. Lendasse, "Residual variance
           estimation using a nearest neighbor statistic", Journal of
           Multivariate Analysis 101(4), 811-823, 2010.
           :doi:`10.1016/j.jmva.2009.12.020`
    .. [2] L. Devroye, D. Schäfer, L. Györfi and H. Walk, "The estimation
           problem of minimum mean squared error", Statistics & Decisions
           21(1), 15-28, 2003.
           :doi:`10.1524/stnd.21.1.15.20315`
    .. [3] L. Devroye, L. Györfi, G. Lugosi and H. Walk, "A nearest
           neighbor estimate of the residual variance", Electronic
           Journal of Statistics 12(1), 1752-1778, 2018.
           :doi:`10.1214/18-EJS1438`
    .. [4] F. Gamboa, P. Gremaud, T. Klein and A. Lagnoux, "Global
           sensitivity analysis: A novel generation of mighty estimators
           based on rank statistics", Bernoulli 28(4), 2345-2374, 2022.
           :doi:`10.3150/21-BEJ1421`
    .. [5] B. Broto, F. Bachoc and M. Depecker, "Variance Reduction for
           Estimation of Shapley Effects and Adaptation to Unknown Input
           Distribution", SIAM/ASA Journal on Uncertainty Quantification
           8(2), 693-716, 2020. :doi:`10.1137/18M1234631`
    .. [6] S. Maneewongvatana and D. M. Mount, "Analysis of approximate
           nearest neighbor searching with clustered point sets", 1999.
           https://arxiv.org/abs/cs/9901013

    Examples
    --------
    Suppose the independent inputs are standard normal and the model
    is :math:`Y=X_1 X_2+X_3`. The first two inputs have zero first-order
    indices but a closed joint index of one half. Each input has a
    total-order index of one half.

    >>> import numpy as np
    >>> from scipy.stats import sobol_knn
    >>> rng = np.random.default_rng(42)
    >>> x = rng.normal(size=(20_000, 3))
    >>> y = x[:, 0]*x[:, 1] + x[:, 2]
    >>> res = sobol_knn(x, y, groups=[(0,), (1,), (2,), (0, 1)],
    ...                 n_neighbors=3, total_order=True)
    >>> np.allclose(res.closed, [0, 0, 0.5, 0.5], atol=0.07)
    True
    >>> np.allclose(res.total_order, [0.5, 0.5, 0.5, 0.5], atol=0.07)
    True
    """
    x, y, scalar_output = _sobol_sample_data(x, y, model)
    n, d = x.shape
    groups = _sobol_knn_groups(groups, d)
    if not isinstance(total_order, (bool, np.bool_)):
        raise ValueError("`total_order` must be a boolean.")
    try:
        n_neighbors = operator.index(n_neighbors)
    except TypeError as exc:
        raise ValueError("`n_neighbors` must be an integer.") from exc
    if not 1 <= n_neighbors < n:
        raise ValueError("`n_neighbors` must be between 1 and n - 1.")
    try:
        workers = operator.index(workers)
    except TypeError as exc:
        raise ValueError("`workers` must be -1 or a positive integer.") from exc
    if workers != -1 and workers < 1:
        raise ValueError("`workers` must be -1 or a positive integer.")

    centered, denominator, scale, overflow_factor = _sobol_centered_outputs(y)
    constant = denominator == 0
    if np.any(constant):
        warnings.warn("An output is constant; its Sobol' indices are undefined.",
                      ConstantInputWarning, stacklevel=2)

    # Reuse estimates for repeated groups and complements.
    cache = {(): np.where(constant, np.nan, 0).astype(centered.dtype)}

    def closed(group):
        if group not in cache:
            cache[group] = _sobol_knn_closed(
                x[:, group], centered, denominator, n_neighbors, workers,
            )
        return cache[group]

    values = np.column_stack([closed(group) for group in groups])
    totals = None
    if total_order:
        complements = [tuple(i for i in range(d) if i not in group)
                       for group in groups]
        totals = 1 - np.column_stack([closed(group) for group in complements])
    aggregated = _sobol_aggregate(values, denominator, scale, overflow_factor)
    aggregated_total = None
    if total_order:
        aggregated_total = _sobol_aggregate(
            totals, denominator, scale, overflow_factor,
        )
    if scalar_output:
        values = values[0]
        if total_order:
            totals = totals[0]
    return SobolKNNResult(groups, values, totals, aggregated, aggregated_total)


def _sobol_knn_groups(groups, d):
    if groups is None:
        return tuple((i,) for i in range(d))
    try:
        groups = tuple(tuple(operator.index(i) for i in group)
                       for group in groups)
    except TypeError as exc:
        raise ValueError("`groups` must be a sequence of sequences "
                         "of integers.") from exc
    if not groups:
        raise ValueError("`groups` must contain at least one group.")
    for group in groups:
        if len(set(group)) != len(group):
            raise ValueError("A group must not contain duplicate columns.")
        if any(i < 0 or i >= d for i in group):
            raise ValueError("A group contains an out-of-range column index.")
    return tuple(tuple(sorted(group)) for group in groups)


def _sobol_knn_closed(x, centered, denominator, k, workers):
    # Translate and uniformly rescale the conditioning coordinates before
    # the spatial query, preserving the Euclidean metric while avoiding
    # overflow in squared distances. Relative column scales are restored
    # in log space, so nearly equal large integer inputs retain precision.
    coordinates, _, scale, overflow = _sobol_centered_outputs(x)
    active = scale > 0
    if np.any(active):
        log_scale = np.log(scale[active]) + np.log(overflow[active])
        with np.errstate(under="ignore"):
            ratio = np.exp(log_scale - np.max(log_scale))
        coordinates[:, active] *= ratio
    coordinates = coordinates.astype(np.float64, copy=False)
    tree = cKDTree(coordinates)
    n, s = centered.shape
    numerator = np.zeros(s, dtype=centered.dtype)
    # Query in batches to bound the number of temporary neighbor/output
    # entries. Exclude self by row ID, not by zero distance: duplicate
    # coordinates are valid, and self need not appear first (or at all).
    batch = max(1, min(8192, 2**18 // ((k + 1)*s)))
    for start in range(0, n, batch):
        stop = min(start + batch, n)
        ids = np.arange(start, stop)
        _, neighbors = tree.query(coordinates[start:stop], k=k+1,
                                  workers=workers)
        self_hit = neighbors == ids[:, None]
        keep = ~self_hit
        keep[:, -1] &= np.any(self_hit, axis=1)
        neighbors = neighbors[keep].reshape(stop-start, k)
        differences = centered[start:stop, None, :] - centered[neighbors]
        numerator += np.sum(differences**2, axis=(0, 1))
    ratio = np.divide(numerator/(2*k), denominator,
                      out=np.full_like(numerator, np.nan),
                      where=denominator != 0)
    return 1 - ratio
