# WHV-X3 · Can a different map explain the very same classifier?

**Post hoc.** The [pilot](progress.md) revealed that a tissue-only control preserved every validation decision and randomization did not erase all spatial structure. This document specifies a numerical and interpretability audit before evaluating the alternative maps. No use of clinical labels in the audit. The independent clinical study remains separate.

## Why test this

[Grad-CAM](https://doi.org/10.1109/ICCV.2017.74) weighs feature maps with gradients of a target output. Here the regional features undergo mean centering **after** spatial pooling. A negative coefficient on a tissue fraction can give positive evidence for AD when a fraction is below its training mean. Multiplying the same negative coefficient by the original nonnegative occupancy produces a negative contribution wherever that tissue is present. A positive-only heatmap can hide a strong term in the actual decision. A blank area does not exclude such an effect.

This question draws on [implementation invariance](https://proceedings.mlr.press/v70/sundararajan17a.html), [input shifts](https://arxiv.org/abs/1711.00867) and [earlier work on Grad-CAM dependence on representation](https://arxiv.org/abs/1907.10901). We do not claim the general phenomenon is new. Our test concerns the specific behavior of normalized anatomical measurements inside the trained 3D network.

## Identity

For each member let A(j,v) denote an uncentered anatomical channel on the terminal grid, m(j) its fold-training mean, s(j) its scale and w(j) the fitted coefficient. Write <·> for mean across the 16³ spatial positions v. Let g(v) be any field with mean one. Then the original regional logit is

    sum_j [w(j) / s(j)] [<A(j,v)> – m(j)]
      = < sum_j [w(j) / s(j)] [A(j,v) – m(j) g(v)] >.

This identity holds for every supported input. Move the centering into the map and choose either g(v)=1 or g(v)=B(v)/<B(v)>, where B is the local mean occupied intracranial fraction from the same input. Both put the same total reference signal into the logit. One spreads it uniformly over the field of view, the other over the estimated foreground. Neither defines an individual counterfactual or a new clinical standard. All other spatial terms, biases, weights, calibration and decisions stay fixed. The feature tensors being explained differ. They are not new heatmaps computed at the original layer with a modified gradient.

The target is the calibrated AD score p. For a terminal affine readout followed by a mean over V voxels, each branch's derivative includes the factor p(1−p) times calibration slope divided by 3V. Use the appropriate raw or centered features in the signed weighted sum, combine all three seeds, then interpolate using the original centers. Do not normalize maps until comparing positive support. Distinguish the exact logit identity from interpretive validity of any visualization.

## Independent calculation

Reimplement the 3D convolution, pooling, four-group normalization, activation, residual, regional fractions, affine readout, calibration, signed map and spatial interpolation in double precision in NumPy. PyTorch is permitted to load the sealed weights and to supply the original reference values. Compare each original member logit, ensemble score and signed 64³ field. Require errors at most 0.0001, 0.00001 and 0.000001 respectively, and identical decisions. Require the alternative forms to give the same logit within 0.000000001 and identical calls. Report observed extrema, including differences from the app's separate single-precision replay tolerance of 0.000001. Failures of these checks stop interpretation. This audit begins at the processed tensor and cannot independently certify segmentation.

Use the 11 historical validation cases as the focal sample with P1 refits. Repeat separately for the 32 original training cases using the three models that omitted each participant's fold, with P1's pooled calibration. Retain all cases, reverify the lock, replay the stored signed validation fields and preserve the original display algorithm. Report any missing comparisons. The same team and hardware perform both calculations.

## Measurements

- Primary descriptive comparison is top-positive-decile Dice between original and foreground-centered signed AD maps on the common mask (intracranial occupancy above 0.1). Use [X1](secondary-analyses.md) tie and insufficient-support rules. Also compare uniform centering and the regional-only and spatial-only components of the original map. Components use the derivative of the same full score.
- Report per-person rank correlations, top-decile eligibility, positive mass outside common foreground, the fraction of absolute component mass from the regional term before summing signs, and whether a region's integrated uncentered weighted signal has a sign opposite its centered logit term. For the last comparison use the seed-averaged uncalibrated terms and exclude absolute values below 0.00001 in either quantity. Count terms descriptively within each person, never as independent observations.
- Use 10,000 participant bootstrap draws for mean intervals within each development sample. No threshold adjustment or model selection. Matching probabilities cannot resolve which reference map localizes a biological process. No image, activation field or individual anatomical result is released.
