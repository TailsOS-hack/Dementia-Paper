# Does concentrating a heatmap on selected anatomy help?

> **Provisional results · 31 December 2026.** A [subsequent check](release-findings.md) found the same image under conflicting diagnoses in the source release. This report retains the original development assignments. The [revised analysis](reconciled-evaluation.md) excludes disputed images.

**WHV-L1 · development analysis, 29 December 2026 UTC.** The network built to give extra weight to tissue around the hippocampi, amygdalae and inferior ventricular horns concentrated more of its positive map there. Removing that local term improved the model’s ranking on these groups. The maps do not show a disease location.

The [three-group models](center-results.md) were trained and calibrated without the group being assessed. E combines a 3D network with eight tissue fractions. V changes the training weights and regional measurements and uses separate global and locally weighted features. These are research refits. The [Cortex pilot model](model-card.md) has different weights. We used the same 281 development records, with 258 usable images and 23 retained failures.

## What if a fitted spatial term is removed?

| Model and term removed | Full AUROC | Reduced AUROC | Full minus reduced (95% interval) | Score shift |
| --- | ---: | ---: | ---: | ---: |
| E · all spatial | 0.8426 | 0.8432 | −0.0006 (−0.0017 to 0.0004) | 0.0172 |
| V · all spatial | 0.8033 | 0.8475 | −0.0442 (−0.0889 to −0.0052) | 0.1147 |
| V · extra local only | 0.8033 | 0.8471 | −0.0438 (−0.0884 to −0.0049) | 0.1135 |

We kept all other fitted contributions fixed, including the intercept. Full and reduced AUROCs use raw scores for pairs in the same group. Shift is the mean absolute change in the 0–1 calibrated score. Each group has equal weight. The full-minus-reduced difference for E was close to zero. For V, removing the additional local feature term improved ranking about as much as removing both spatial terms. This experiment differs from fitting a simpler model from scratch. It addresses what the existing term contributes in these groups.

## What did each map highlight?

| Omitted group | Target size (%) | E inside (%) | V inside (%) | E vs V rank | V outside foreground (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Besga | 1.71 | 1.10 | 28.18 | 0.686 | 55.1 |
| Bogotá | 1.84 | 1.29 | 18.82 | 0.899 | 73.4 |
| Santiago | 1.66 | 2.26 | 25.52 | 0.763 | 38.3 |

For both models the map target was the AD score, even for a control. We defined foreground as cells with tissue occupancy above 0.1. Target size gives the fraction of these cells containing any of the three selected labels. Inside gives the fraction of **foreground positive signal** in this target. Rank gives the mean within-scan Spearman correlation of signed values. Each supported scan contributes once to its own group.

The last column has a different denominator. It counts the fraction of **all positive signal** outside the foreground before display masking. Large values can result from the representation and interpolation. An unmasked background value does not prove reliance on the skull or another particular tissue. The [reference experiments](reference-results.md) address a different model and show why the display convention matters.

Both E and V had a displayable AD map on each usable scan. E had enough positive signal to select a tenth of the foreground on 258 scans. V had enough on **zero**. Thus none of the planned overlap measurements between E and V was available. A zero overlap coefficient would make a different claim.

## Did editing a highlighted block change the score?

We ranked 4 × 4 × 4 blocks by the average positive signal weighted by tissue occupancy. We took the highest ranked blocks covering approximately one tenth of tissue volume. The last block had to have positive weight. A block can contain cells of either sign, so a scan that fails the individual-cell rule can still pass this test.

We measured the drop in AD score after local smoothing and subtracted the average drop for four matched random sets of blocks. Positive values indicate a greater drop at highlighted locations. Effects below use a scale of 0 to 100. The first three columns after group are **numbers of eligible edits by scan**. The last column uses only paired scans. It cannot be calculated by subtracting the two preceding columns.

| Omitted group | E | V | Both | E, all eligible | V, all eligible | Paired V minus E (95% interval) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Besga | 32 | 19 | 19 | 7.92 | 1.83 | −4.87 (−7.76 to −2.09) |
| Bogotá | 67 | 9 | 9 | 5.02 | 0.88 | 0.07 (−0.44 to 0.52) |
| Santiago | 159 | 54 | 54 | 5.15 | 2.14 | −3.22 (−4.03 to −2.42) |

Both comparisons were available on just 82 of 258 usable images. These edits included estimated anatomy and masked intensity. With only intensity altered, E’s additional drop was slightly negative in every group, with magnitude below 0.011 points. Controls approximately matched dominant tissue and occupancy. The size of the change could still differ. These artificial edits held the original segmentation fixed and do not simulate a disease process.

## Two separate challenges

Models trained on Bogotá and Santiago scored all 96 altered versions of the 32 Besga training images. The alterations changed the intensity field, resolution or simulated motion. Averaging three absolute changes per person, V minus E was −0.0107 (−0.0149 to −0.0065) on the 0–1 scale. Smaller changes do not imply better classification. The primary cutoff was infeasible for this split.

All-group refits scored 11 of 15 historical MCI scans. The average all-axial minus nine-position score difference was −0.311. The signed map correlation between E and V averaged 0.839. No top-tenth overlap was available. The MCI records had no binary reference for accuracy or endpoint for prediction of progression.

## Verification and limits

[Separate checks](center-influence.md) verified all 516 model and scan combinations, 336 descriptive measures and 736 performance summaries. The 95% percentile intervals use 10,000 paired draws within group and diagnosis, preserving the original missing results. One Bogotá draw had no usable pair for the block comparison. Its interval uses 9,999 draws. These intervals omit variation in training, selection of new groups and repeated comparisons. No individual map, prediction, scan or weight is published.

[Original specification](center-sensitivity.md) · [Separate challenges](center-replay.md) · [Source-plane tests](weak-response-results.md) · [Matched-dose experiment on the pilot](map-intervention-results.md)

The development study uses [Besga and colleagues](https://doi.org/10.5281/zenodo.3935636) and [BrainLat](https://doi.org/10.1038/s41597-023-02806-8) via [FOMO260K](https://doi.org/10.1038/s41597-026-07688-0). Retain the [noncommercial collection terms](https://creativecommons.org/licenses/by-nc-sa/4.0/). See the [separate source record for the MCI sample](secondary-analyses.md).
