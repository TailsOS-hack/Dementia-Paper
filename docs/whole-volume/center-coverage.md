# WHV-L1 and L2 · coverage, numerical copies and image grids

> **Scope update · 31 December 2026.** This initial review covered the original development selection. A [later comparison across the larger release](release-findings.md) found the same image under conflicting diagnoses. Use the [revised exclusion rules](release-integrity.md) when interpreting these counts.

**Development data, 29 December 2026 UTC.** We measured availability before classifier assessment. The results below concern the [fixed development groups](brainlat-development.md). They are distinct from the earlier validation sample and the protected clinical tests. The two additional groups use PT010 BrainLat from the [specified FOMO260K release](brainlat-development.md). Credit [Prado et al.](https://doi.org/10.1038/s41597-023-02806-8) and [Cerri et al.](https://doi.org/10.1038/s41597-026-07688-0). We selected one T1 source per record, checked group coding and coordinates, and transformed eligible images into common inputs for noncommercial research. See the [clinical reference review](clinical-reference.md) for limitations.

## Which planned records could supply a whole-brain input?

| Source | AD accepted / planned | Controls accepted / planned | Usable scans | First-axis planes | Planes with tissue |
| --- | ---: | ---: | ---: | ---: | ---: |
| Besga training | 21 / 21 | 11 / 11 | 32 | 5,616 | 4,582 |
| Bogotá group | 22 / 22 | 45 / 45 | 67 | 30,512 | 19,817 |
| Santiago group | 90 / 107 | 69 / 75 | 159 | 39,424 | 23,916 |
| Combined | 133 / 150 | 125 / 131 | 258 | 75,552 | 48,315 |

Of the 281 records, 12 were excluded at [intake](center-intake.md) and 11 triggered the [scan-margin warning](boundary-study.md). That warning can reflect limited coverage or a labeling error. All 281 remain in the planned class denominators. Input availability was 91.8% overall, 88.7% for AD and 95.4% for controls.

### A sensitivity limit before prediction

The all-group calibration rule needs 135 correct calls among 150 records labeled AD. Only 133 supplied an MRI input. Even perfect classification of those records cannot satisfy the 90% rule in this sample. The limit follows from the failures alone. It applies to MRI approaches using these same checks. Actual sensitivity also depends on classification. This limit applies only to the stated sample.

| Group omitted from training and calibration | AD in calibration | Usable AD | Needed for 90% | Maximum possible |
| --- | ---: | ---: | ---: | ---: |
| Besga training | 129 | 112 | 117 | 86.8% |
| Bogotá group | 128 | 111 | 116 | 86.7% |
| Santiago group | 43 | 43 | 39 | 100.0% |
| None, all-group refit | 150 | 133 | 135 | 88.7% |

The maximum concerns the two groups that set the cutoff in each rotation. It does not describe accuracy on the group left out. Two of the three rotations cannot set a qualifying MRI cutoff. A missing cutoff makes the corresponding three-group primary contrast unavailable. The [training plan](center-training.md) treats a fixed raw score of zero, the alternative inner balanced cutoff and ranking among scored cases as separate secondary questions. Do not substitute any of these for the primary contrast.

## Geometric support and input integrity

The first stored array axis contains 27,237 planes without tissue labels and 48,315 with them. Every plane with a tissue label had positive support in the common volume. We checked the other two axes as well. The maximum relative tissue-volume discrepancy in the reduction was below 0.000001. Array axes in a processed release need not be the scanner acquisition axes. Geometric support does not establish score influence. The nine-position comparator still deliberately subsamples the resulting input. See [the three-axis analysis](center-planes.md).

The [copy screen](center-copies.md) considered 436 raw images and 94,830 pairs. Matching dimensions allowed numerical comparison of 6,883 pairs on the full arrays and 874 after trimming constant borders. The smaller set overlapped the first. Both passes detected the previously quarantined duplicate pair and no others.

All 33,153 pairs of the 258 eligible model inputs had comparable dimensions. Lower bounds on distance ruled out matches at the specified cutoff for signal and occupancy, with and without reflection. No new pair required an exact comparison. A different scan of the same person could evade these checks. Confirm participant separation independently before external evaluation.

## Sensitivity to the grid used for tissue measurement

We [compared](center-space.md) the first 1 mm segmentation and its nearest-neighbor projection to the native grid in 258 supported inputs. The 32 identical-grid records had identical measurements. The 79 axis-aligned and 179 oblique scans contributed one comparison each. These categories overlap with source and acquisition differences.

| Estimated volume | Mean absolute change, mL | 95th percentile, mL | Mean absolute relative change |
| --- | ---: | ---: | ---: |
| Intracranial | 0.2473 | 0.9490 | 0.018% |
| Cortex | 0.2963 | 0.9850 | 0.068% |
| White matter | 0.2667 | 0.8833 | 0.068% |
| Lateral ventricles | 0.0882 | 0.2895 | 0.305% |
| Hippocampi | 0.0462 | 0.1583 | 0.625% |
| Inferior horns | 0.0198 | 0.0707 | 1.094% |
| Amygdalae | 0.0325 | 0.1094 | 1.094% |
| CSF | 0.2582 | 0.9260 | 0.072% |
| Thalami | 0.0561 | 0.2297 | 0.455% |

Relative changes use the original-grid measurement in the denominator before averaging over people. The percentile describes the distribution of absolute differences among people. The same labeling error can persist on both grids. For a separate check against expert outlines, see [the five-volunteer comparison](anatomical-results.md).

## Verification

The local calculation checked all source records, tissue planes, failure stages, technical exclusions, native coordinates, pair counts and software signatures. A separate calculation reconstructed signed, absolute and relative summaries from the paired measurements, including empirical percentiles. No patient-level images, classifications or fitted weights accompany this report. The source images, study design and source diagnoses have not been independently adjudicated.
