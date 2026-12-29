# WHV-P3 · Do rankings change when a pair shares one fitted model?

**Exploratory sensitivity analysis.** Specified after P1, S2 and the clean transfer comparison, before training any of the new pairs. The poor historical decision results and the mix of calibration scales across held-out folds motivated this additional question. The original primary measure, candidate, advancement criteria and 363 planned fits stay unchanged. This analysis cannot choose a model or a cutoff.

## Why fit again?

In a pooled cross-validation AUROC, an AD case and a control can receive scores from two different networks and calibration functions. In this sample only some of the 21 × 11 comparisons use the same training participants. For a ranking comparison, hold out both members together. See [Airola and colleagues](https://proceedings.mlr.press/v8/airola10a.html) on AUC estimation in small samples. The number of training examples changes between procedures. Differences cannot be attributed to calibration alone.

## Fixed comparison

- Keep the historical validation and all old or new external sources out. Use the immutable 32-person P1 training split. Form all 231 possible AD–CN pairs. Give each pair exactly one vote in each arm. Train on the other **20 AD and 10 CN people**. Never pass the two omitted images through the optimizer, scaling, model selection or early stopping. This produces repeated measurements of 32 people.
- Compare B (all 64 axial positions) against A (nine fixed positions) on the identical normalized volumes. Retain the original encoder, seed triplet 101, 307, 809, per-person loss and weighting, 36 epochs, augmentation, optimizer, learning-rate schedule and CPU inference. For a pair with sorted zero-based training indices i and j, use 100 + 32i + j as the run's fold number in the original random-stream formula. It is identical between A and B and independent of which member has AD. Use a fixed permutation (PCG64 seed 57031) for work order. This adds 1,386 neural fits to the supplementary experiments.
- Independently refit all six original logistic controls for each pair. Use the 30 training people for the mean, standard deviation and penalized fit. Retain the original feature sets and penalties. No age or clinical covariates enter the paired image models.
- Freeze the evaluation code first. Keep histories and weights privately. Require all 231 pairs, three fits in each arm and all six controls. Validate exact participant omissions, all histories and file digests, check finite values, and reload the neural checkpoints for a separate CPU replay of all predictions on the omitted pairs. A failed fit or inconsistent comparison blocks the summary. No use of an interim result for adjustment.

## Reporting

Average raw logits from the three final models for each arm and pair. Count 1 when the AD logit is higher, 0.5 for an exact tie and 0 otherwise. The focal result is mean B minus A concordance in percentage points. Also report ties, arm wins and losses, seed-specific estimates, within-pair seed disagreement and all six controls. Show conventional four-fold pooled and within-fold results separately. A ranking is insufficient to estimate a clinically useful threshold, calibration or sensitivity.

Perform 10,000 participant resamples separately within AD and CN with seed 57032, crossing the sampled rows and columns of the fixed comparison matrices. Use the same draws for every arm, preserving multiplicity. Give descriptive 2.5th and 97.5th percentiles and the range after omitting all comparison edges incident to one person at a time. Both calculations keep all fits fixed. They exclude refitting uncertainty, including the effect of a person's appearance in training for other pairs. Never analyze the 231 outcomes as independent Bernoulli trials. Do not claim population-level coverage, a new sample, or an external test.

The experiment covers the two matched axial models because they isolate the original coverage question. The original 3D models and all post hoc model variants retain their own nested and historical evaluations.
