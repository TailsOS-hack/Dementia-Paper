# Training across three contributing groups

> **Provisional results · 31 December 2026.** A [subsequent check](release-findings.md) found the same image under conflicting diagnoses in the source release. This report retains the original development assignments. The [revised analysis](reconciled-evaluation.md) excludes disputed images.

**WHV-L1 · exploratory development results, 29 December 2026 UTC.** Training on every axial position increased the number of slices with a measurable response. It did not improve how well the model ranked AD cases above controls. The 3D model with estimated anatomy ranked cases more accurately than the full axial stack. A much simpler classifier using regional volumes came close. No candidate met the requirements for a strong performance claim. The [study protocol](protocol.md), independent test and [Cortex classifier](model-card.md) are unchanged.

## The primary comparison was unavailable

The [development plan](center-training.md) compared B (all 64 axial grid positions) with A (nine fixed positions). On each assessment we left one whole contributing group out of fitting and calibration. The other two groups provided calibration predictions for one another. The planned cutoff maximized specificity at 90% or higher sensitivity on the combined calibration cases. An image failure could never be a correct answer. We gave each contributing group equal weight in the planned average.

The three groups contained 150 records labeled with Alzheimer’s dementia (AD) and 131 labeled cognitively normal (CN). Two records with the same image were both quarantined. [Identity checks](center-intake.md) cannot establish the number of distinct people with certainty. [Twenty-three records lacked a usable volume](center-coverage.md). All 23 were in Santiago, including 17 AD cases. This alone made the cutoff impossible in two of the three training combinations. Even flagging every available AD case in those combinations would have fallen short. The all-group refit could score at most 133 of 150 AD cases (88.7%). A missing cutoff precludes the corresponding decision, while ranking can still be measured.

| Group left out | AD cases with scores / planned in calibration | Ceiling (%) | A balanced (%) | B balanced (%) | B minus A (points) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Besga | 112 / 129 | 86.8 | Unavailable | Unavailable | Unavailable |
| Bogotá | 111 / 128 | 86.7 | Unavailable | Unavailable | Unavailable |
| Santiago | 43 / 43 | 100.0 | 55.1 | 42.8 | −12.3 (−18.6 to −6.2) |

Balanced accuracy gives sensitivity and specificity equal weight. The last three columns describe the omitted group. Santiago alone cannot stand in for a three-group estimate. We did not lower the target, drop a group or choose a cutoff using its own outcomes. The previously specified alternative rules are reported separately.

## Ranking and secondary decision rules

AUROC uses available raw scores within the omitted group. It gives half credit for a tie. The age comparison retains all scored AD–CN pairs within three years of age. The raw rule calls AD at a logit of zero or higher. The balanced rule maximizes balanced accuracy on the two calibration groups. Both secondary rules keep every planned case and control in the denominators. A failed scan earns no credit. The last two columns are percentages. Each row averages the three group results equally.

| Method | AUROC | Age comparison | Raw zero (%) | Balanced rule (%) |
| --- | ---: | ---: | ---: | ---: |
| A · Nine axial positions | 0.738 (0.653 to 0.812) | 0.744 | 65.2 | 61.2 |
| B · All axial positions | 0.682 (0.598 to 0.761) | 0.684 | 56.5 | 54.1 |
| E · 3D with tissue fractions | 0.843 (0.770 to 0.904) | 0.822 | 69.6 | 70.9 |
| V · 3D with local features | 0.803 (0.731 to 0.867) | 0.784 | 70.3 | 67.4 |
| R · Tissue fractions alone | 0.839 (0.767 to 0.901) | 0.820 | 69.9 | 67.6 |
| J · Five directional measurements | 0.845 (0.774 to 0.906) | 0.821 | 70.5 | 67.0 |
| M · Coarse mask | 0.422 (0.335 to 0.517) | 0.425 | 42.1 | 45.4 |
| Q · Acquisition variables | 0.451 (0.363 to 0.540) | 0.469 | 47.4 | 47.6 |
| T · Age among eligible scans | 0.621 (0.529 to 0.713) | 0.527 | 51.0 | 49.4 |
| T_all · Age on all records | 0.613 (0.521 to 0.704) | 0.520 | 53.7 | 51.7 |

These comparisons include age-only and acquisition-only controls. The all-record age control can provide scores for people without usable imaging. The 3D versus axial comparison changes both architecture and inputs. It cannot isolate the effect of dimensionality. The paired 3D versus tissue-only comparison does not establish that the neural branch adds to the regional measurements.

| First minus second | AUROC difference | Raw zero (points) | Balanced rule (points) |
| --- | ---: | ---: | ---: |
| B minus A | −0.055 (−0.105 to −0.005) | −8.7 (−14.7 to −3.2) | −7.1 (−12.3 to −2.5) |
| E minus B | 0.160 (0.092 to 0.234) | 13.1 (5.7 to 20.5) | 16.8 (10.4 to 22.9) |
| E minus R | 0.003 (−0.002 to 0.012) | −0.4 (−1.4 to 0.5) | 3.3 (−0.9 to 6.9) |
| V minus E | −0.039 (−0.080 to −0.003) | 0.8 (−4.3 to 6.1) | −3.5 (−8.6 to 2.1) |
| V minus J | −0.042 (−0.085 to −0.004) | −0.2 (−3.1 to 3.0) | 0.4 (−5.5 to 6.1) |
| V minus R | −0.036 (−0.077 to 0.001) | 0.4 (−4.8 to 5.7) | −0.2 (−4.8 to 4.7) |
| V minus T | 0.182 (0.087 to 0.277) | 19.3 (11.9 to 26.8) | 18.0 (10.1 to 25.6) |
| V minus M | 0.382 (0.270 to 0.488) | 28.2 (18.7 to 37.8) | 22.0 (12.5 to 31.5) |
| V minus Q | 0.352 (0.258 to 0.448) | 23.0 (15.7 to 30.1) | 19.8 (12.5 to 26.8) |

The paired contrast is computed before rounding. Parentheses contain nominal 95% percentile intervals from 10,000 participant resamples stratified by contributing group and diagnosis. We reused the same draw across methods and averaged across groups within each draw. The intervals condition on these groups and trained models. They omit variation across new institutions, retraining and choices made during development. There is no multiplicity correction.

## Why the operating rule matters

For the refitted 3D model E, compare its raw ranking with its classifications on each omitted group. The sensitivity and specificity columns use the secondary balanced rule. The Brier score measures squared error on available calibrated scores, with lower values better. It depends on the case mix.

| Omitted group | E AUROC | E Brier | Sensitivity (%) | Specificity (%) | Balanced (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Besga | 0.840 (0.662 to 0.974) | 0.154 | 95.2 (85.7 to 100.0) | 36.4 (9.1 to 63.6) | 65.8 (51.9 to 81.8) |
| Bogotá | 0.796 (0.670 to 0.905) | 0.190 | 72.7 (54.5 to 90.9) | 75.6 (62.2 to 86.7) | 74.1 (62.8 to 84.3) |
| Santiago | 0.892 (0.839 to 0.937) | 0.160 | 65.4 (56.1 to 74.8) | 80.0 (70.7 to 88.0) | 72.7 (66.1 to 78.9) |
| Equal average | 0.843 (0.770 to 0.904) | 0.168 | 77.8 (69.9 to 85.0) | 64.0 (53.5 to 75.0) | 70.9 (64.3 to 77.5) |

In Santiago the 90% sensitivity rule learned on Besga and Bogotá flagged all 90 scored AD cases, but 17 AD cases were unavailable. It correctly cleared just 5 of the 75 planned controls and flagged 64. Six had no output. A high AUROC can coexist with many false alarms at a particular cutoff. These are retrospective discrepancies with source labels. No clinical decisions were made.

## Age, recorded sex and acquisition

Each eligible pair within three years of age contributed one comparison. People can contribute to multiple pairs. The last column shows how E ranked the same people across the three training initializations. These are neither independent observations nor additional assessments.

| E · group | AD with a match | CN with a match | Pairs | Tied scores | AUROC | Age comparison | Three seed AUROCs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Besga | 21 | 10 | 63 | 0 | 0.840 | 0.794 | 0.835, 0.840, 0.835 |
| Bogotá | 21 | 40 | 204 | 0 | 0.796 | 0.789 | 0.796, 0.795, 0.794 |
| Santiago | 89 | 69 | 1716 | 0 | 0.892 | 0.884 | 0.889, 0.891, 0.893 |

The separate 60–85 restriction retains the original fits, calibration and contributing groups. It changes the assessment sample. AUROC still requires two available scores.

| AUROC difference | All cases | Ages 60–85 only |
| --- | ---: | ---: |
| B minus A | −0.055 (−0.105 to −0.005) | −0.077 (−0.133 to −0.024) |
| E minus B | 0.160 (0.092 to 0.234) | 0.156 (0.075 to 0.242) |
| E minus R | 0.003 (−0.002 to 0.012) | 0.001 (−0.003 to 0.006) |
| V minus E | −0.039 (−0.080 to −0.003) | −0.039 (−0.091 to 0.008) |

The table below describes the same E model separately by each recorded characteristic. Each row uses only pairs within that source and level. Planned counts include failed images. Rows overlap across characteristics. We suppress a whole comparison when a level has fewer than five planned records from either clinical group. The Bogotá age comparison was suppressed. The Besga codes have no verified sex dictionary.

| E · source and characteristic | Planned records | AUROC on scored records |
| --- | ---: | ---: |
| Besga · under 75 | 12 | 0.914 |
| Besga · 75 and older | 20 | 0.762 |
| Besga · source code 1 | 15 | 0.840 |
| Besga · source code 2 | 17 | 0.788 |
| Bogotá · recorded sex F | 42 | 0.777 |
| Bogotá · recorded sex M | 25 | 0.833 |
| Santiago · under 75 | 93 | 0.867 |
| Santiago · 75 and older | 89 | 0.900 |
| Santiago · recorded sex F | 118 | 0.904 |
| Santiago · recorded sex M | 64 | 0.880 |
| Santiago · 1.5 T | 131 | 0.930 |
| Santiago · 3 T | 51 | 0.826 |
| Santiago · Philips | 77 | 0.874 |
| Santiago · Siemens | 105 | 0.898 |

The ordering of the two recorded sex groups differed between Bogotá and Santiago. The two field strengths in Santiago also gave different point estimates. Case mix, age and equipment can change together. The counts are small, some scans had no scores, and comparing ranks cannot establish equal error rates. These are descriptive checks. They do not identify a scanner effect or establish fairness.

## Reproducibility and limits

Two executions independently trained each of 84 neural models across seven combinations of groups, four architectures and three random seeds. All weight files matched byte for byte. All 3,024 epoch records per execution agreed. The maximum absolute difference between fitted tensor values was zero. The two sets of stored scores and calibration records agreed. We also included 42 control fits. The [independent analysis check](center-verification.md) covered all 281 planned records and the resampling calculations. This measures repeatability on the same computer.

The group names identify contributing sources. They do not establish independence between every institution or scanner. The comparison is retrospective. We knew the source labels and group sizes, used the same groups in several analyses and did not conduct an independent clinical evaluation. The refitted E model differs from the [installed P1 model](model-card.md). No threshold in this report is a recommendation for practice.

[Execution](center-execution.md) · [Sensitivity analyses](center-sensitivity.md) · [Source and permission checks](brainlat-development.md) · [Verification of possible duplicates](copy-results.md)

The study uses development data from [Besga and colleagues](https://doi.org/10.5281/zenodo.3935636) and the BrainLat component described by [Prado and colleagues](https://doi.org/10.1038/s41597-023-02806-8), via [Cerri and colleagues](https://doi.org/10.1038/s41597-026-07688-0). We retain the [collection conditions](https://creativecommons.org/licenses/by-nc-sa/4.0/) for noncommercial use. No images, individual records, trained weights or private storage paths are included.
