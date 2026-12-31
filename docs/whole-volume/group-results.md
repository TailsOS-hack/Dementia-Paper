# Giving extra weight to harder groups

**WHV-L16 · 31 December 2026 UTC · provisional development analysis.** These results retain the assignments in the original [three-group experiment](center-results.md). A later [file review](release-findings.md) identified conflicting diagnoses for the same image. The original run was in progress at discovery. We preserved it to measure what the original procedure did. Refer to the [separate refit](reconciled-evaluation.md) for the approach after exclusions.

## Primary comparison

During fitting, we increased the weights of source and diagnosis combinations with higher recent loss. We compared the original weighting with this [adaptive procedure](group-risk.md) on the same two whole-volume networks, E and V. A source group contributed no training images or calibration information when we assessed its performance. The experimental raw cutoff was zero. E was specified as the main comparison.

The lowest of the three sensitivities and three specificities was **45.5% for fixed E and 45.5% for adaptive E**. The difference in that minimum was 0.0 (−5.6 to 0.0) percentage points. The least accurate class can differ between models or between samples.

| Change | Minimum (points) | Mean balanced (points) | Mean AUROC |
| --- | ---: | ---: | ---: |
| Adaptive E minus fixed E | 0.0 (−5.6 to 0.0) | −0.5 (−1.7 to 0.5) | −0.0004 (−0.0030 to 0.0029) |
| Adaptive V minus fixed V | 0.0 (−3.7 to 1.3) | 0.1 (−0.6 to 0.8) | 0.0006 (−0.0102 to 0.0125) |

We used 10,000 paired resamples within source and class for the 95% percentile intervals. We recomputed each minimum before taking the paired difference. Ties and small groups can give irregular intervals. We computed changes before rounding, so subtracting the displayed rates can give a slightly different result. Sampling is conditional on the three groups and these fits. We did not adjust for selecting hypotheses in earlier work.

## Original source groups

| Omitted source | Fitting | Sensitivity (%) | Specificity (%) | Balanced (%) | AUROC |
| --- | --- | ---: | ---: | ---: | ---: |
| Besga | Fixed E | 90.5 | 45.5 | 68.0 | 0.840 |
| Besga | Adaptive E | 90.5 | 45.5 | 68.0 | 0.840 |
| Besga | Fixed V | 95.2 | 45.5 | 70.3 | 0.797 |
| Besga | Adaptive V | 95.2 | 45.5 | 70.3 | 0.805 |
| Bogotá | Fixed E | 59.1 | 82.2 | 70.7 | 0.796 |
| Bogotá | Adaptive E | 59.1 | 80.0 | 69.5 | 0.800 |
| Bogotá | Fixed V | 68.2 | 84.4 | 76.3 | 0.801 |
| Bogotá | Adaptive V | 68.2 | 84.4 | 76.3 | 0.793 |
| Santiago | Fixed E | 56.1 | 84.0 | 70.0 | 0.892 |
| Santiago | Adaptive E | 52.3 | 86.7 | 69.5 | 0.887 |
| Santiago | Fixed V | 48.6 | 80.0 | 64.3 | 0.812 |
| Santiago | Adaptive V | 47.7 | 81.3 | 64.5 | 0.814 |

Each planned record contributes to the denominator for its class. A missing scan receives no credit. We kept [all 281 records](center-coverage.md), including the 23 without a usable volume. AUROC uses available case and control pairs. Differences between source groups need not reflect a demographic effect.

| Fit | Class minimum (%) | Mean balanced (%) | AUROC | Secondary (%) | Primary (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed E | 45.5 | 69.6 | 0.843 | 70.9 | Unavailable |
| Adaptive E | 45.5 | 69.0 | 0.842 | 70.6 | Unavailable |
| Fixed V | 45.5 | 70.3 | 0.803 | 67.4 | Unavailable |
| Adaptive V | 45.5 | 70.4 | 0.804 | 67.9 | Unavailable |

The class minimum and mean balanced accuracy use raw zero. We gave source groups equal weight in each mean. The secondary column uses the cutoff maximizing balanced accuracy in calibration. The primary column uses the earlier study rule requiring at least 90% sensitivity in calibration. Failure to choose a cutoff in a training subset prevents a three-group mean.

## Development requirements for adaptive E

| Requirement | Met |
| --- | --- |
| Lower percentile above zero for the minimum | No |
| Mean balanced accuracy preserved | No |
| No group AUROC loss greater than 0.02 | Yes |
| Identical coverage | Yes |
| Both labels returned in each group | Yes |

The main comparison did not meet all development requirements. Results for V cannot substitute for the planned comparison. The [acquisition stability checks](group-evaluation.md) use separate repeated and motion-affected images. The classifier in Cortex was unchanged.

## Scanner stability in volunteers

We reused the [ON-Harmony acquisitions](repeatability.md) with the final fits from all three source groups. The study had 165 acquisitions from 20 volunteers. Both procedures scored the same 147 acquisitions before forming pairs. Each person contributed equally after averaging their available pairs. The contrast is adaptive minus fixed, with a paired 95% percentile interval from 10,000 resamples of people.

| Setting | Model | People | Pairs | Fixed | Adaptive | Difference |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Across scanners | E | 20/20 | 247/300 | 0.3062 | 0.3125 | 0.0063 (−0.0023 to 0.0168) |
| Across scanners | V | 20/20 | 247/300 | 0.3617 | 0.3272 | −0.0345 (−0.0747 to 0.0166) |
| One scanner | E | 8/9 | 111/135 | 0.2103 | 0.2027 | −0.0077 (−0.0204 to 0.0294) |
| One scanner | V | 8/9 | 111/135 | 0.2915 | 0.2454 | −0.0461 (−0.1816 to 0.0557) |

The measure divides the mean absolute change in raw output by the between-person sample standard deviation of the reference outputs. For different scanners the reference is each participant’s mean over usable first scans. The secondary within-scanner measure uses the initial run at that scanner. Nine volunteers had repeat acquisitions there. Eight had enough usable scans for a pair and all eight had a usable first run. See the [clarification about missing first scans](group-evaluation.md).

The planned point estimate for E increased slightly across scanners. The interval includes no difference. The direction fails the specified condition for further experiments. Stability in volunteers is a technical measure. It does not establish diagnostic accuracy or clinical benefit. Motion is evaluated separately.

Data from [Warrington et al.](https://doi.org/10.1038/s41597-025-04822-2), [ON-Harmony v2.0.1](https://doi.org/10.18112/openneuro.ds004712.v2.0.1). Both executions reproduced the same comparisons. An independent recount checked the pair counts, standard deviations and intervals.

## Numerical verification

We compared 42 new neural fits with a second execution in another local installation. Each execution used 1,512 training epochs and 222,912 presentations including repeats. The weight tensors, training histories and adaptation records matched for all 42. The two CPU replays gave identical score and decision-rule records. Each [independent calculation](group-evaluation.md) checked 558 estimates, 9,288 network outputs and 516 signed fields. The largest absolute field discrepancy was 6.46e-08. Both implementations used the same machine. Reproduction supplies no additional study participants.

Data credit and processing conditions are [documented for the development sources](brainlat-development.md). No individual results or weights accompany this report.
