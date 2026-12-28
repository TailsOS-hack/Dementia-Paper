# Whole-volume study amendment · 28 December 2026

**Status** Proposed amendment for independent scientific review. The original [Round 3 protocol](../kevin_paper_20261011/round3/protocol.json) and every execution gate remain in force. No external evaluation, clinical use or registration is implied. This amendment predates fitting the historical development pilot.

## Question and population

Does increasing axial coverage improve classification of source-diagnosed Alzheimer's dementia (AD) versus cognitively normal controls (CN) at independent institutions? Do three views or a joint 3D model add value? Are scores robust to acquisition shifts, and are the highlighted regions influential?

Use [one eligible structural T1 MRI per linked participant](data-eligibility.md). Keep the earliest qualifying mild cognitive impairment (MCI) participants separate across all visits. The binary endpoint cannot establish biological AD, future conversion or the cause of a patient's symptoms.

## Comparisons

| Arm | Input to one shared prediction per person | Purpose |
|---|---|---|
| A | Nine fixed axial positions on the common grid | Matched sparse reference |
| B | Every axial position on that grid | Primary coverage comparison against A |
| C | All axial, coronal and sagittal positions | Additional orientations and fusion vs B |
| D | Entire 3D input to spatial convolutions | Joint context vs B and C |
| N | Native axial depth, area-averaged in plane | Check dependence on axial resampling |
| E | A 3D network with explicit tissue compartment inputs | Exploratory anatomical prior |

**Change of priority.** B minus A isolates coverage more closely than a comparison to the legacy model. Lock this amendment, sample size and all analysis code before a custodian releases any independent outcomes. Preserve the original comparison against the unchanged Round 1 equal-probability ensemble as a separate target. Report fixed Cortex/Round 2 and a development-recalibrated historical comparator where authorized. Keep older evidence separate when input, population or label definitions differ.

Match A and B on preprocessing, subjects, axial encoder, pooling, optimizer, seed list, grid, training budget and augmentations. One loss per person. No slice gets its own independent label. Count the complete acquired stack, every brain-bearing plane supported by resampling and any background-only planes excluded by masking. Assert all brain-bearing planes have positive geometric support with impulse, permutation, rotation and anisotropy fixtures. Positive support does not require a nonzero attribution. Report intrinsic resolution alongside every interpolated view.

## Independent study

- Require at least two independent development institutions and two untouched evaluation institutions. Verify provenance, permissions, participant linkage across datasets, pretraining provenance and institution identity. An independent custodian keeps evaluation images, labels and linkage keys sealed.
- Split by global person before fitting anything. Tune on development institutions with one institution left out at a time. Fit imputation, scaling, augmentation, class weights and any harmonization inside each training fold. Reserve a separate development calibration sample. Lock class definitions, failure rules, operating points, inference environment and hashes before evaluation.
- Use logistic calibration on the reserved set. Maximize specificity at sensitivity of at least 90% using all eligible denominators, then take the highest qualifying threshold. If calibration fails, sensitivity is infeasible or there is no score variation, stop for review. No tuning on external outcomes.
- At each site, balanced accuracy equals the mean of sensitivity and specificity. The primary estimate averages the paired B minus A differences equally across sites. Count abstentions and processing failures as incorrect, also report coverage and conditional performance. Use 10,000 participant-paired bootstrap resamples stratified by site and class. Report two-sided 95% intervals conditional on the observed sites and exact binomial intervals by class. Flag sparse and degenerate strata.
- Show each confusion matrix, AUROC, precision–recall performance, Brier score, calibration intercept and slope, reliability curves and denominators where estimable. Analyze shifts by scanner, field strength, acquisition, quality, age and recorded demographic groups with missingness and uncertainty. Prespecify multiplicity control for confirmatory secondary tests. Keep exploratory comparisons descriptive.
- Apply frozen models to MCI at the index visit. Show site-specific eligible, failed and scored counts, medians, quartiles, paired score changes, above-cutoff fractions with exact intervals and fixed AD-target map summaries. No binary accuracy or conversion claims for MCI.
- Simulate joint power from blinded class counts and plausible paired discordance, using the existing [sample size implementation](../../research/dementia_round3/sample_size.py) after review of the amended estimand. Retain the original advancement target separately. It requires at least five percentage points improvement with paired lower limit above zero, and both sensitivity and specificity of at least 85% with exact lower limits of at least 80% at each site. These are research goals. A negative finding can be informative.

## Development-only experiment WHV-P1

A local feasibility experiment uses only 32 original Besga training participants and 11 historical validation participants. It cannot open any Round 3 gate. It uses available local hardware, a compact grid with intensity normalization and automated anatomical segmentation in place of the proposed confirmatory registration pipeline. No new inference on previous test groups. The validation set has been seen historically and will be reported as development evidence.

1. Predefine four stratified training folds with seed 28012. Train A, B, C, D, N and E with seeds 101, 307 and 809. Use a common 64-cubed grid for A–E and one sample per participant. Retain the full axial stack for N. Use 36 epochs per fit, matching updates for A and B. Record any engineering deviations before scoring validation. Include a demographics-only model, a regional-volume model, a mask and a background control. Estimate technical robustness on development data.
2. Average the three seed outputs. Use pooled out-of-fold predictions on the 32 training participants for regularized monotone logistic calibration and threshold selection. Treat this as an internal estimate. Fit final models on all 32. Select the full-volume research candidate among D and E by out-of-fold balanced accuracy, then lower Brier score and then D. Keep all arms visible, even if a simpler baseline wins. Lock the candidate, transforms and thresholds before evaluating the 11 validation scans. Preserve the previous application and models.
3. Evaluate each frozen ensemble on the same 11 participants. Report actual error counts and uncertainty. Suppress disclosive cells. Investigate mask boundaries, noise, smooth intensity changes, contrast, motion, resolution, head position and failure handling. These perturbations cannot substitute for genuine repeat scans and independent sites.
4. Reproduce the displayed prediction with gradients in evaluation mode, to absolute error at most 0.000001. Use the displayed class score before thresholding and a separate fixed AD target for comparisons. Combine signed contributions before scaling. Record layer centers, interpolation, inversion to scan coordinates, spatial support, flat maps and failures.
5. Compare score drops for the highest 10% of brain support against matched random and low-support regions. Match by tissue, geometry and size where feasible and document approximation. Vary the fraction and replacement method. Check independent occlusion, weight randomization, perturbation stability and boundary mass. Summarize paired effects by participant. Poor agreement or failed controls limit a map to exploratory visualization.

## Reporting

Create a reproducible participant flow, exclusions, model card, code and environment record, full results including nulls, protocol deviations, limitations and provider attribution. Review [CLAIM](https://pubmed.ncbi.nlm.nih.gov/38809149/), [TRIPOD+AI](https://www.bmj.com/content/385/bmj-2023-078378), [PROBAST+AI](https://www.bmj.com/content/388/bmj-2024-082505) and [STARD-AI](https://www.nature.com/articles/s41591-025-03953-8). Confirm authorship, overlap with earlier work, AI assistance, ethics, rights, conflicts and funding before release. No clinical deployment or submission is part of this implementation.
