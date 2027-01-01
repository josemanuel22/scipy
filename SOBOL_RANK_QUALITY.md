# Sobol rank validation (personal fork only)

This branch is separate from the proposed upstream `sobol-rank` branch.
It adds a fork-specific quality gate without modifying SciPy's own workflows.
Keep it out of an upstream pull request.

## Checks

A push to `sobol-rank-quality` runs the main quality checks and a
platform/Python compatibility matrix:

- **Lint:** SciPy's own lint configuration and `spin lint` on the changes
  relative to the fork's `main`.
- **Build wheel:** compile the exact revision once with Python 3.13 and
  system OpenBLAS on Linux; upload the SciPy wheel and its runtime
  dependency wheels as a commit-named Actions artifact.
- **Regression:** download the shared wheel bundle and run the new rank
  tests and existing sensitivity analysis tests against the installed
  build. Run the shipped test files in an isolated directory and load
  SciPy's pytest hooks, coverage and timeout plugins explicitly.
- **OpenTURNS cross-validation:** download the same bundle, install
  only the OpenTURNS reference, and compare the seven paired samples.
- **R cross-validation:** download the same bundle, install only
  R and CRAN sensitivity, and compare the seven paired samples.
- **Targeted coverage:** require at least 90% executable-line coverage
  for the public entry points, shared numerical helpers, confidence interval wrapper
  and subsampling method, including interval reuse.
  This threshold is separate from the coverage of the pre-existing
  sensitivity-analysis module. The workflow prints the missing lines
  if the threshold is not met.
- **Examples:** run the `sobol_rank` and `sobol_knn` docstring examples on the installed
  SciPy package and fail if no examples execute or any example fails.
- **ASV smoke:** run the sensitivity benchmark suite in quick mode.
  This checks that the benchmarks execute; noisy hosted-runner timings
  are not used as a speed-regression threshold.

The two cross-validation matrix jobs, regression job, and Linux/Python
3.13 compatibility job depend only
on the successful wheel build, not on each other or on lint. Matrix
fail-fast is disabled: a failure in one reference implementation does not
cancel the other. Each job runs on its own clean runner, installs from
the same downloaded wheel bundle, and does not compile SciPy again. A
failed wheel build necessarily blocks these dependent jobs. The other platform/Python builds run independently.

A green result is useful evidence, not a proof of statistical validity
or portability. Full upstream CI, broader regression tests, numerical
review, and human review are still required. The initial coverage
threshold is a proposed gate, to be verified by the first real run.
AI-assisted implementation and quality checks require human review
under SciPy's AI policy.

## Update validation after extending the implementation

After merging new work into the feature branch, synchronize the
validation branch and push it:

```bash
git switch sobol-rank-quality
git merge sobol-rank
git push origin sobol-rank-quality
```

If GitHub Actions are disabled for the fork, enable them in its Actions
tab first. The workflow runs on a push to this validation branch; it
does not run on changes to the feature branch by itself.

## Independent cross-library validation

In separate jobs, the workflow installs OpenTURNS 1.26 or the CRAN
`sensitivity` 1.31.0 package with R 4.5.2. It calls their public rank-based estimators
(`RankSobolSensitivityAlgorithm.getFirstOrderIndices` and
`sensitivity::sobolrank` followed by `sensitivity::tell`) on the same
paired observations as the installed SciPy function.

The pinned reference implementations divide the cyclic covariance
(with divisor n) by the sample variance (with divisor n - 1).
SciPy uses divisor n for both. Thus, for nonconstant outputs and inputs
with distinct ranks, multiply each raw reference estimate by
`n / (n - 1)` before comparing with SciPy.

Seven deterministic cases cover two observations, cyclic boundaries,
an additive model, its row permutation, multiple outputs, the Ishigami
function, and a ten-dimensional Sobol g-function. No clipping is applied.
Inputs are shared across implementations rather than independently sampled.
All corrected indices must agree within relative tolerance 2e-10 and
absolute tolerance 2e-12. The two-point case ensures that omitting the
normalization is readily detectable.

The separate `sobol-rank-cross-validation-openturns` and
`sobol-rank-cross-validation-r` Actions artifacts record the selected
reference's version, SciPy Git revision, NumPy version, dimensions, raw
and corrected indices, and maximum absolute differences by case. A report
from a successful reference job is available even if the other job fails. The aggregate also is checked against OpenTURNS, and against a variance-
weighted combination of R's marginal estimators. On a multivariate case,
seven exactly matched subsample draws compare the raw distributions and
derived uncertainty diagnostics after normalization at each sample size.
The native interval procedures and fitted reference distributions are
not asserted to be identical; their defaults and scaling conventions
differ. The cross-library comparison does not establish confidence-interval
coverage, correctness with tied inputs, or large-offset numerical stability.

Run either reference manually with the installed candidate SciPy and the
corresponding pinned external package (Rscript on PATH for the R backend).
Neither invocation requires the other reference package:

```bash
python tools/quality/cross_validate_sobol_rank.py --backend openturns --report openturns.json
python tools/quality/cross_validate_sobol_rank.py --backend r --report r.json
```

Reference implementations (versioned source, for the normalization):

- [OpenTURNS v1.26, RankSobolSensitivityAlgorithm](https://github.com/openturns/openturns/blob/v1.26/lib/src/Uncertainty/Algorithm/Sensitivity/RankSobolSensitivityAlgorithm.cxx)
- [CRAN sensitivity v1.31.0, sobolrank](https://github.com/cran/sensitivity/blob/1.31.0/R/sobolrank.R)

These external packages are validation-only dependencies, not proposed
runtime or test dependencies of upstream SciPy.


## Python, NumPy and operating-system compatibility

The current upstream branch declares Python >= 3.13 in `pyproject.toml`;
Python 3.12 is intentionally excluded because it cannot install this
revision. The supported matrix implemented here is:

| Operating system / architecture | Python | Minimum NumPy | Other NumPy |
| --- | --- | --- | --- |
| Linux x86_64 | 3.13 | 2.1.3 | latest stable compatible |
| Linux x86_64 | 3.14 | 2.3.4 | latest stable compatible |
| macOS ARM64 | 3.13 | 2.1.3 | latest stable compatible |
| macOS ARM64 | 3.14 | 2.3.4 | latest stable compatible |
| Windows x64 | 3.13 | 2.1.3 | latest stable compatible |
| Windows x64 | 3.14 | 2.3.4 | latest stable compatible |

NumPy 2.1.3 is the project's minimum dependency. NumPy 2.3.4 is
the conservative minimum for Python 3.14 in this matrix: it is the
first NumPy release based on the final Python 3.14.0 release
(earlier 2.3.x releases targeted prereleases).

Each operating-system/Python combination produces one wheel, not one
wheel per NumPy version. Linux/Python 3.13 reuses the main build
artifact. The other five combinations use SciPy's upstream pinned
cibuildwheel, OpenBLAS, and wheel-repair tooling. The two NumPy versions
are installed in distinct temporary virtual environments; the
same prebuilt SciPy wheel is installed without dependencies or a
second compilation. If the minimum-version test fails, the
latest-version test still runs. Other matrix entries are not cancelled
if one fails. The compatibility matrix does not run the full SciPy test
suite or compare R/OpenTURNS on every platform, only the new and existing
sensitivity-analysis tests on the six combinations.

Before running tests, `diagnose_sobol_rank.py` checks `pip check`,
the package import locations, exact Git revision in CI, and a known
two-point rank-index result. It records Python, NumPy and SciPy versions,
paths, compiled extension locations, build configuration, runtime BLAS
details and native linkage where available. If checking or testing
fails, diagnostics are also collected in a fresh process so the
original error remains visible. This applies to the primary regression
and reference jobs as well as the compatibility checks.

Each compatibility combination publishes the compiled wheel for seven
days, even if a numerical test fails after building it. The original
workflow for an earlier commit is not cancelled by a push to a new
commit. New runs may take longer and consume more runner time. Linux
uses x86_64, macOS uses ARM64, and Windows uses x64; this is not coverage
of every architecture or of all upstream SciPy configurations.


## Extended public API

The feature branch retains the original point estimate and interval
defaults. Optional features include:

```python
res = stats.sobol_rank(x, model=lambda z: z[:, :2], return_result=True)
point = res.first_order
aggregate = res.aggregated_first_order
diagnostics = res.subsample(n_resamples=199, rng=42, aggregate=True)
stderr = diagnostics.standard_error
bias_diagnostic = diagnostics.bias
samples = diagnostics.subsampling_distribution
ax = res.plot(ci=diagnostics.confidence_interval)
```

The model runs only once on the supplied design. No model evaluations
are repeated during inference. The standard error scales the standard
deviation of the raw subsample estimates by sqrt(b/n); the unscaled
standard deviation and the mean subsample-minus-full estimate are
available separately. The bias diagnostic is not an estimate of the
full-sample bias without further assumptions. The optional
`workers` and `batch` arguments preserve the random draws and support
map-like callables or worker processes. Visualization uses Matplotlib
only on demand; the compatible plotting dependency is installed in
the focused compatibility test environments.

The additional ASV benchmark measures the time and peak memory of
subsampling diagnostics for scalar/vector outputs and aggregate mode.


### Reusing subsample estimates

A subsampling result keeps the full-sample estimate and the sample sizes
needed to calculate new quantile intervals from its existing distribution:

```python
inf = res.subsample(rng=42, n_resamples=199, aggregate=True)
ci90 = inf.interval(0.90)
ci95 = inf.interval(0.95)
ci99 = inf.interval(0.99)
ci_equal_tailed = inf.interval(0.95, method="equal_tailed")
```

This changes neither the stored interval nor the draws. Inference still
uses the same pointwise asymptotic procedure; arbitrary confidence levels
do not establish simultaneous coverage. The tests compare the reused
intervals to fresh runs driven by exactly the same random seed, verify
non-mutation and absence of rank-estimator calls, and check degenerate
replicate distributions. ASV compares the cost of obtaining three levels
with reuse versus recalculation.


### Models exposing predict

The `model` argument also accepts an object that exposes a callable
`predict(X)` method, such as a fitted scikit-learn regressor. No
scikit-learn dependency is introduced. A callable object retains the
existing direct-call semantics, even if it also has `predict`.

```python
res = stats.sobol_rank(x, model=regressor, return_result=True)
# Equivalent to model=regressor.predict for a non-callable regressor.
```

Tests use protocol-compatible dummy objects, check shape and finite-value
validation, and verify that the model is evaluated exactly once, including
when subsequently requesting uncertainty estimates.


## Group and total-order indices by nearest neighbors

```python
res = stats.sobol_knn(x, y, groups=[(0,), (1, 2)], n_neighbors=3)
print(res.closed, res.total_order)
```

The new API leaves the cyclic rank estimator unchanged and reuses its
sample validation, numerically stable centering and output aggregation.
It uses exact Euclidean cKDTree queries on the conditioning columns:
the squared differences of paired outputs estimate residual variance.
It excludes each observation itself by row ID, including at tied input
coordinates. Duplicate group/complement estimates are reused. The
complement identity has the usual Sobol ANOVA interpretation for
independent inputs and deterministic models. No clipping is performed;
nearest-neighbor methods have smoothing bias, particularly in high
conditioning dimensions. This API deliberately does not inherit the
rank-specific subsampling intervals.

Tests compare all outputs and groups to an independent brute-force
implementation, check the analytical interaction and Ishigami models,
scalar/vector responses, variance-weighted aggregation, input validation,
duplicate rows, threading, model evaluation count, and numerical scaling.
The existing regression and compatibility jobs execute the combined test
file; the new public entry point and shared helpers are subject to the
targeted 90% line-coverage gate. Reference-library comparisons still check
the original cyclic estimator, not the new nearest-neighbor estimator.

ASV additionally compares first- and total-order RMSE, end-to-end time,
memory and model evaluation budgets with the existing pick-freeze method
on equal evaluation budgets for interaction and Ishigami models, and
times closed index estimation for various group sizes and neighbor counts.
These are empirical comparisons, not a guarantee of higher accuracy.
