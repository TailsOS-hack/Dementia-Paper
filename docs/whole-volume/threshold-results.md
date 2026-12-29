# WHV-U1 · How much one calibration record changed the decision

**Post hoc development audit, 29 December 2026 UTC.** For E, the 3D model with tissue measurements, **4 of 32 people** changed class under at least one calibration deletion. There were eight changes among 768 repeated decisions. All eight shifted from AD to CN. The most extreme absolute score change across all deletions was 0.1889. This is sensitivity to the calibration sample with weights held fixed. It does not estimate a future error rate.

## Paired deletions

The [analysis plan](threshold-audit.md) covers four nested outer folds. Each outer fold provided eight evaluation scores. Each of its 24 inner calibration records was omitted in turn. The other scores, the fitted network and its training data stayed fixed. The removed record could still have contributed to fitting other weights. None of the 11 reused validation participants entered this analysis.

| Model | People ever changed / 32 | Changes / 768 | To AD | To CN | Max shift | Max after AD deletion | Max after CN deletion |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 3 | 6 | 0 | 6 | 0.0287 | 0.0179 | 0.0287 |
| B | 3 | 6 | 0 | 6 | 0.0316 | 0.0182 | 0.0316 |
| C | 4 | 8 | 0 | 8 | 0.0296 | 0.0174 | 0.0296 |
| D | 0 | 0 | 0 | 0 | 0.0278 | 0.0161 | 0.0278 |
| N | 0 | 0 | 0 | 0 | 0.0329 | 0.0199 | 0.0329 |
| E | 4 | 8 | 0 | 8 | 0.1889 | 0.1889 | 0.1173 |
| F | 4 | 8 | 0 | 8 | 0.1829 | 0.1829 | 0.1066 |
| G | 3 | 6 | 0 | 6 | 0.1623 | 0.1623 | 0.0913 |
| H | 2 | 4 | 0 | 4 | 0.1660 | 0.1660 | 0.0973 |
| I | 3 | 6 | 0 | 6 | 0.1508 | 0.1508 | 0.0957 |
| J | 3 | 6 | 0 | 6 | 0.1291 | 0.1291 | 0.0968 |

Max shift is in score units on a 0 to 1 scale. For each model all changes followed removal of an AD calibration record (504 evaluations). No CN deletion changed a decision (264 evaluations), although the fitted score could move. Every change had both original and modified margins outside ±0.000001. No evaluation point tied the cutoff and no decision disagreed with comparison on the uncalibrated scale, either originally or after deletion.

## Why the pattern repeats

The best specificity at 90% or higher sensitivity, with ties going to the largest qualifying cutoff, puts the threshold at the second lowest AD score for folds with 15 or 16 AD calibration records. This is still the second position after any single AD deletion. Removing either of the two lowest records can raise the cutoff to the former third value. A strictly increasing calibration transformation preserves that ordering. This explains both the direction and why each affected participant changed class exactly twice. A classifier that always returns the same class would also pass a stability check, so stability alone is insufficient for model selection.

An independent replay in standard-library Python verified the training index, selected manifests and individual fit records. It recomputed mean raw logits from three seeds, enumerated every observed AD cutoff satisfying the integer count constraint and chose the highest, without any logistic fit. All 352 baseline decisions matched. All 8,448 deletion comparisons reproduced the per-model counts of changes, affected people, directions and deleted classes. The repetitions share records and fitted networks.

## Calibration, by fold

In the order below, folds 1–3 each used 16 AD and 8 CN calibration records. Fold 4 used 15 AD and 9 CN. The evaluation sets contain the remaining 8 of 32 participants. Both Brier columns and the observed AD fraction minus mean score use the original 32 nested predictions. The equal-class calculation gives 50% weight to each diagnosis. Lower Brier is better. The slope is the fitted development calibration coefficient, distinct from a calibration slope estimated in an independent population.

| Model | Slopes in fold order | Cutoffs in fold order | Observed − mean | Brier | Equal-class Brier |
|---|---|---|---:|---:|---:|
| A | 1.2031, 1.0844, 1.0598, 1.2130 | 0.6550, 0.6529, 0.6546, 0.5987 | 0.0033 | 0.2245 | 0.2719 |
| B | 1.1439, 0.9145, 1.2068, 0.9602 | 0.6366, 0.6452, 0.6284, 0.6046 | 0.0048 | 0.2283 | 0.2760 |
| C | 1.0825, 0.9594, 1.2264, 1.0272 | 0.6420, 0.6480, 0.6445, 0.6090 | 0.0079 | 0.2276 | 0.2743 |
| D | 1.0474, 1.0186, 1.0002, 1.0086 | 0.6542, 0.6555, 0.6566, 0.6161 | 0.0085 | 0.2278 | 0.2744 |
| N | 1.1814, 1.0087, 1.1436, 0.9657 | 0.6380, 0.6449, 0.6282, 0.5965 | 0.0059 | 0.2272 | 0.2744 |
| E | 0.6879, 0.8500, 0.6676, 0.7231 | 0.4886, 0.5377, 0.5689, 0.4232 | 0.0042 | 0.1860 | 0.2188 |
| F | 0.7532, 0.9392, 0.7678, 0.8213 | 0.4836, 0.5249, 0.5645, 0.4132 | 0.0058 | 0.1847 | 0.2164 |
| G | 0.9883, 1.2811, 0.8835, 1.0818 | 0.5231, 0.5539, 0.5683, 0.4417 | 0.0095 | 0.1802 | 0.2094 |
| H | 0.9570, 1.2436, 0.8331, 1.0475 | 0.5246, 0.5649, 0.5683, 0.4453 | 0.0078 | 0.1800 | 0.2098 |
| I | 1.0148, 1.2965, 0.9253, 1.0945 | 0.4715, 0.5649, 0.5524, 0.4182 | 0.0072 | 0.1675 | 0.1939 |
| J | 1.1150, 1.2761, 0.9028, 1.1840 | 0.4595, 0.5545, 0.5487, 0.4425 | 0.0174 | 0.1700 | 0.1936 |

## Illustration for a single, fixed scoring function

| AD calibration records | Ascending cutoff rank | Expected population sensitivity | Chance of at least 90% sensitivity |
|---:|---:|---:|---:|
| 15 | 2 | 87.50% | 45.10% |
| 16 | 2 | 88.24% | 48.53% |
| 21 | 3 | 86.36% | 35.16% |

These are mathematical examples under independent identically distributed positive cases, continuous scores and a fixed model. See the [order-statistic derivation](threshold-audit.md) and [Tong, Feng and Li](https://doi.org/10.1126/sciadv.aao1659) on controlling classification errors with an independent calibration sample. The project uses overlapping fits. These examples give no guarantee for these models. A new evaluation needs a separate calibration sample and an independently justified target.

See [P1](protocol.md), [P2](paired-training.md), [G1](age-training.md), [I1](structure-training.md) and the [audit implementation](../../cortex/study/threshold_audit.py). No original threshold, decision, selection or external gate changed.
