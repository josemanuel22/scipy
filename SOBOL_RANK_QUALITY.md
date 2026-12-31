# Sobol rank validation (personal fork only)

This branch is separate from the proposed upstream `sobol-rank` branch.
It adds a fork-specific quality gate without modifying SciPy's own workflows.
Keep it out of an upstream pull request.

## Checks

A push to `sobol-rank-quality` runs two independent jobs:

- **Lint:** SciPy's own lint configuration and `spin lint` on the changes
  relative to the fork's `main`.
- **Build and regression:** compile and install the exact revision with
  Python 3.13 and system OpenBLAS on Linux; run the new rank tests and
  the existing sensitivity analysis tests against the installed build.
- **Targeted coverage:** require at least 90% executable-line coverage
  for each of `sobol_rank` and `SobolRankResult.confidence_interval`.
  This threshold is separate from the coverage of the pre-existing
  sensitivity-analysis module. The workflow prints the missing lines
  if the threshold is not met.
- **Examples:** run the `sobol_rank` docstring examples on the installed
  SciPy package and fail if no examples execute or any example fails.
- **ASV smoke:** run the sensitivity benchmark suite in quick mode.
  This checks that the benchmarks execute; noisy hosted-runner timings
  are not used as a speed-regression threshold.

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

The workflow installs OpenTURNS 1.26 and the CRAN `sensitivity` 1.31.0
package with R 4.5.2. It calls their public rank-based estimators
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

The `sobol-rank-cross-validation` Actions artifact records package
versions, dimensions, raw and corrected indices, and maximum absolute
differences by case. Only the point estimators are compared here;
statistical uncertainty, confidence intervals, tied inputs, and
large-offset cancellation are not covered by this cross-library check.

Run manually with the installed candidate SciPy, the pinned external
packages and Rscript on PATH:

```bash
python tools/quality/cross_validate_sobol_rank.py --report cross-validation.json
```

Reference implementations (versioned source, for the normalization):

- [OpenTURNS v1.26, RankSobolSensitivityAlgorithm](https://github.com/openturns/openturns/blob/v1.26/lib/src/Uncertainty/Algorithm/Sensitivity/RankSobolSensitivityAlgorithm.cxx)
- [CRAN sensitivity v1.31.0, sobolrank](https://github.com/cran/sensitivity/blob/1.31.0/R/sobolrank.R)

These external packages are validation-only dependencies, not proposed
runtime or test dependencies of upstream SciPy.
