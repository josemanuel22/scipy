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
