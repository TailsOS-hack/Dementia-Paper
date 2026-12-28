# Paired scanner substudy · WHV-R1

**Recorded before model fitting and scoring.** This is an additional technical study. Its images are excluded from calibration, model selection, clinical accuracy estimates and all diagnostic training.

## Source

[Warrington and colleagues, ON-Harmony v2.0.1](https://doi.org/10.18112/openneuro.ds004712.v2.0.1), [Scientific Data 12, 609 (2025)](https://doi.org/10.1038/s41597-025-04822-2). The release records CC0 and describes defacing using the UK Biobank procedure. The public [data dictionary](https://github.com/OpenNeuroDatasets/ds004712/blob/2.0.1/participants.json) records age at first imaging, self-reported sex and phase. No names, imaging files, identifiers or participant-level outputs are part of this update.

The pinned index contains 165 T1 acquisitions with 165 distinct SHA-256 digests. All 20 healthy volunteers have a first session on six 3 T scanners each. The hardware varies by phase. Nine volunteers have five further acquisitions on one scanner each. These volunteers are aged 19 to 50, outside the development cohort's age range. Interpret only technical variation. Do not report diagnostic sensitivity, specificity or predictive values from this sample.

## Analysis

1. Lock the whole-volume candidate using Besga training folds only. Use identical preprocessing, brain segmentation, weights and threshold for all scanner sessions. Process each raw T1 independently. Retain failures and their technical reasons.
2. For the first acquisition on each scanner, calculate each participant's median absolute difference in model score over available cross-scanner pairs. Report the mean of these participant medians and its percentile interval over 10,000 bootstrap resamples of people. Show complete-six-scanner counts, any class changes, and maximum minus minimum score per person as aggregate summaries. A person requires two valid scans to contribute a pair.
3. Repeat within the one scanner with six acquisitions for each of the nine eligible participants. Compare within and across scanners in the same participants. Report acquisition failures and incomplete pairs. Sessions never count as independent volunteers.
4. Align the scan grids using intensities only, with rigid transformations estimated without attributions. For a fixed AD target, compare within-brain ranks and Dice overlap of the highest 10% of support, retaining blank or unalignable maps in the failure count. Use the first available session of each comparison as its registration reference. Report registration overlap and any quality exclusions. Inspect scanner-specific summaries and uncertainty before drawing conclusions.
5. Evaluate instability with the original frozen threshold. A stable result in a younger population could reflect score saturation or constant predictions. Report score spread and threshold behavior together. This substudy cannot distinguish all site, sequence, manufacturer, participant movement and visit effects.

## Reproduction

Obtain the public release only after reviewing its current terms. Use a protected directory outside the checkout. The fetcher reads the pinned OpenNeuro metadata and annex checksums and retrieves the corresponding T1w objects from the public OpenNeuro S3 bucket. The preprocessing command uses the same scan path as inference and cannot load a classifier.

```sh
python -m cortex.study.harmony_fetch "$PRIVATE/harmony"
python -m cortex.study.harmony_prepare "$PRIVATE/harmony" "$PRIVATE/harmony-tensors"
```

For registration, initialize at the image center and estimate a six-parameter rigid transform on the common physical grid using intensity correlation and linear interpolation. Resample the signed gradients only after the transform is fixed. Require mask Dice of at least 0.85 against the reference to include a map. Reject flat or insufficiently positive maps. Keep all usable scores in score analyses even if alignment fails. Compute the median over pairs for each person, followed by the mean of these summaries. Use the first acceptable reference within each comparison group. Retain acquisition and registration failures separately. The scanner-level tables describe coverage, signal spread and score variation only.
