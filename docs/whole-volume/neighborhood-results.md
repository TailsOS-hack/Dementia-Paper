# Does local 3D context improve the ranking?

**WHV-L13 · exploratory development results.** Changing which cells were next to one another changed the network's output. Knowing the neighborhood did little for classification. The average change in AUROC for Near versus Set was **−0.00070 (−0.00261 to 0.00119)**. The interval includes zero. The comparison with the simpler five-measurement model J also failed the criterion for taking Near forward.

**Data review.** This table uses the original release assignments. A subsequent [release-wide check](release-integrity.md) found a conflicting assignment outside the original binary image screen. Treat all figures here as provisional development comparisons, even where the arithmetic reproduced exactly.

## The same records and the same image checks

We used the [same three development groups](center-coverage.md). Every assessment left its entire contributing group out of both fitting and calibration. The [study plan](neighborhood-study.md) followed earlier results. It covered 281 records, 258 with supported scans. The same 17 Alzheimer’s dementia (AD) and six cognitively normal (CN) records had no usable image for any model. A repeat fit on these same records checks reproducibility. It adds no independent observations.

All three new models add a learned correction to J. Near uses the signal and estimated tissue fractions in each cell and a summary of its 26 neighbors. Set replaces the local summary with one from every other cell. Labels uses the local summary but drops the direct intensity channel and its moments. Segmentation still uses MRI. All three see 32,768 cells per scan after averaging adjacent blocks. E is the earlier 3D network **retrained in this comparison**. Its scores are distinct from the installed P1 fit.

## Ranking on common inputs

| Omitted group | Near | Set | Labels | J | E | Near minus Set (95% interval) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Besga | 0.8528 | 0.8528 | 0.8528 | 0.8528 | 0.8398 | 0.0000 (0.0000 to 0.0000) |
| Bogotá | 0.7919 | 0.7919 | 0.7919 | 0.7919 | 0.7960 | 0.0000 (0.0000 to 0.0000) |
| Santiago | 0.8775 | 0.8795 | 0.8913 | 0.8908 | 0.8919 | −0.0021 (−0.0078 to 0.0036) |
| Equal average | 0.8407 | 0.8414 | 0.8453 | 0.8452 | 0.8426 | −0.0007 (−0.0026 to 0.0012) |

AUROC measures how often a scored AD record ranks above a scored control, with half credit for ties. The last row gives the groups equal weight regardless of size. Each interval uses 10,000 paired record resamples within source and class, conditional on the fitted models and groups.

| Comparison | Change in AUROC (95% interval) |
| --- | ---: |
| Near minus Set | −0.00070 (−0.00261 to 0.00119) |
| Near minus J | −0.00446 (−0.00920 to −0.00010) |
| Near minus Labels | −0.00462 (−0.00938 to −0.00022) |
| Near minus E | −0.00185 (−0.02327 to 0.02072) |
| Set minus J | −0.00376 (−0.00782 to −0.00011) |
| Labels minus J | 0.00016 (0.00000 to 0.00056) |

| Model | AUROC (95% interval) | Age-restricted AUROC | Brier loss |
| --- | ---: | ---: | ---: |
| Near | 0.8407 (0.7693 to 0.9010) | 0.8176 | 0.1691 |
| Set | 0.8414 (0.7704 to 0.9016) | 0.8185 | 0.1678 |
| Labels | 0.8453 (0.7743 to 0.9057) | 0.8214 | 0.1658 |
| J | 0.8452 (0.7742 to 0.9055) | 0.8214 | 0.1657 |
| E | 0.8426 (0.7705 to 0.9035) | 0.8223 | 0.1681 |

The age-restricted comparisons use pairs no more than three years apart. Brier loss is the mean squared error of the calibrated score on available cases. The difference between Near and J is small and negative. This was one of several exploratory comparisons. These results cannot establish that spatial information in general is unhelpful.

## The original decision rule was unavailable in two comparisons

There were too few available AD scans in two training combinations to meet the required 90% calibration sensitivity. Even a perfect classifier of the available images could not have met that requirement there. Only the combination leaving Santiago out supplied the required cutoff. Here is how that cutoff performed in Santiago.

| Model | Santiago sensitivity (%) | Santiago specificity (%) | Santiago balanced accuracy (%) |
| --- | ---: | ---: | ---: |
| Near | 83.2 (75.7 to 89.7) | 28.0 (18.7 to 38.7) | 55.6 (49.4 to 61.9) |
| Set | 83.2 (75.7 to 89.7) | 29.3 (18.7 to 40.0) | 56.3 (50.0 to 62.6) |
| Labels | 82.2 (74.8 to 88.8) | 22.7 (13.3 to 32.0) | 52.5 (46.5 to 58.5) |
| J | 82.2 (74.8 to 88.8) | 24.0 (14.7 to 33.3) | 53.1 (47.1 to 59.3) |
| E | 84.1 (76.6 to 90.7) | 6.7 (1.3 to 13.3) | 45.4 (41.0 to 49.8) |

The following equal-group comparisons use two other rules from the plan. One maximizes balanced accuracy on calibration records. The other calls AD at a raw logit of zero or higher. Both charge every unavailable result against its own class. The intervals are in percentage points around the reported rates.

| Model | Rule | Sensitivity (%) | Specificity (%) | Balanced accuracy (%) |
| --- | ---: | ---: | ---: | ---: |
| Near | Secondary balanced | 69.7 (61.1 to 77.3) | 73.1 (62.3 to 83.9) | 71.4 (64.5 to 78.1) |
| Near | Zero | 68.9 (60.7 to 76.9) | 70.6 (60.0 to 81.4) | 69.7 (63.1 to 76.4) |
| Set | Secondary balanced | 83.7 (76.2 to 90.5) | 51.8 (40.8 to 62.8) | 67.8 (61.1 to 74.3) |
| Set | Zero | 69.2 (61.0 to 77.2) | 70.1 (59.4 to 81.0) | 69.7 (63.0 to 76.3) |
| Labels | Secondary balanced | 84.0 (76.6 to 90.8) | 49.1 (38.1 to 60.0) | 66.6 (60.0 to 73.1) |
| Labels | Zero | 70.5 (62.3 to 78.5) | 70.6 (59.9 to 81.4) | 70.5 (63.8 to 77.2) |
| J | Secondary balanced | 84.0 (76.6 to 90.8) | 50.0 (39.0 to 60.9) | 67.0 (60.5 to 73.6) |
| J | Zero | 70.5 (62.3 to 78.5) | 70.6 (59.9 to 81.4) | 70.5 (63.8 to 77.2) |
| E | Secondary balanced | 77.8 (69.9 to 85.0) | 64.0 (53.5 to 75.0) | 70.9 (64.3 to 77.5) |
| E | Zero | 68.5 (59.8 to 77.0) | 70.6 (59.8 to 81.4) | 69.6 (62.6 to 76.4) |

## What changed the output?

| Correction | Added magnitude | Occupied shuffle | Low gain | High gain | Changed axes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Near | 0.07325 | 0.04642 | 0.02750 | 0.03201 | 0.00000 |
| Set | 0.05667 | 0.00000 | 0.02810 | 0.02683 | 0.00000 |
| Labels | 0.01729 | 0.01688 | 0.00000 | 0.00000 | 0.00000 |

Each column shows an equal-group mean absolute logit difference on available scans. The first compares each corrected score with J. The remaining columns compare each corrected score with its own unmodified value after shuffling cells within the occupied support, multiplying signal by 0.85 or 1.15, or jointly permuting and reversing axes. Values are rounded to five decimals. Set was unchanged within numerical tolerance under arbitrary cell permutations. Neither signal change affected Labels. The axis transformations did not change a zero-cutoff decision. Shuffling disrupts many relationships at once and does not describe a real acquisition.

The signed field accounts for the added spatial term. Reconstructing the full logit also requires the fitted intercept and the five-measurement contribution. The field cannot show which anatomical changes caused disease. The [Cortex display](model-card.md) uses a separate classifier and explanation.

## Reproduction and interpretation

All 63 fits matched on repeat across 2,268 epochs, with identical scores, corrections and calibration rules. The independent checks covered 34,056 network outputs, 1,548 signed fields, 6,708 perturbations, 40 calibration records and 3,200 estimates across both executions. [The summation audit](neighborhood-rounding.md) explains why the first check stopped on three single-precision values and how all 84,541,440 common input values were then reconstructed exactly.

Both repetitions failed the required ranking improvements over Set and J. Scanner and motion comparisons are separate requirements. They cannot reverse that ranking decision. No replacement of the installed model or claim of independent clinical validation follows.

[Method and training](neighborhood-training.md) · [Source limitations](clinical-reference.md) · [Earlier three-group results](center-results.md)

Sources include [Besga et al.](https://doi.org/10.5281/zenodo.3935636) and [Prado et al.](https://doi.org/10.1038/s41597-023-02806-8) through [FOMO260K](https://doi.org/10.1038/s41597-026-07688-0). We prepared whole-volume MRI grids and performed noncommercial training and analysis under the [collection terms](https://creativecommons.org/licenses/by-nc-sa/4.0/). Only aggregate results are included.
