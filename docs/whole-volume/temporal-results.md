# Does a finer view of both hippocampal regions improve ranking?

> **Provisional results · 31 December 2026.** A [subsequent check](release-findings.md) found the same image under conflicting diagnoses in the source release. This report retains the original development assignments. The [revised analysis](reconciled-evaluation.md) excludes disputed images.

**WHV-L11 · exploratory development results, 29 December 2026 UTC.** Adding a second view of the estimated tissue around the hippocampi improved ranking relative to the specified whole-brain model V. The coarse view captured much of that gain. The paired comparison could not establish an advantage from the finer resolution itself. The finer version failed one of the conditions for another study. The [Cortex application model](model-card.md) remains unchanged.

## What we compared

We kept the [original three contributing groups](center-results.md). Every assessed group was absent from that model’s training and calibration. Of 281 planned records, 258 had a usable input. We retained all 23 failures. No independent test data were used. We [recorded the question](temporal-detail.md) before reviewing the classification results for the two new groups. The study reuses development data.

The local network saw two boxes per accepted scan, each measuring 48 × 64 × 48 mm. We placed each box on the estimated center of a hippocampus. Eight channels described the local tissue labels. Fine used 2 mm cells. Coarse combined 4 × 4 × 4 of those cells, then repeated the 8 mm average across each block. Both retained the same estimated tissue volumes. We trained the two branches separately with matched initial parameters, examples and transformations. For each combined model we averaged the local and V logits before calibration.

All 516 boxes fit in the image. In 14 boxes some estimated hippocampal tissue lay outside the box. This involved 98 of 1,882,883 labeled voxels. The full-volume input to V remained unchanged. This check measures coverage of an estimate and cannot verify a true anatomical boundary.

## Ranking and decisions

| Group omitted | V | V plus Fine | V plus Coarse | Fine minus Coarse (95% interval) |
| --- | ---: | ---: | ---: | ---: |
| Besga | 0.797 | 0.827 | 0.823 | 0.0043 (0.0000 to 0.0260) |
| Bogotá | 0.801 | 0.805 | 0.804 | 0.0010 (−0.0061 to 0.0081) |
| Santiago | 0.812 | 0.843 | 0.841 | 0.0024 (−0.0021 to 0.0074) |
| Equal average | 0.803 | 0.825 | 0.822 | 0.0026 (−0.0011 to 0.0091) |

The last column subtracts the AUROC with Coarse from that with Fine, keeping V in both. We averaged within-group AUROCs equally across sources. Against V alone, adding Fine changed mean AUROC by 0.0218 (0.0049 to 0.0439). Adding Coarse changed it by 0.0192 (0.0035 to 0.0399). These comparisons concern V. They cannot establish an advantage over the other whole-volume model E.

| Model | Ranking AUROC | Raw zero (%) | Balanced cutoff (%) | Brier loss |
| --- | ---: | ---: | ---: | ---: |
| Whole brain V | 0.803 (0.731 to 0.867) | 70.3 | 67.4 | 0.190 |
| V plus Fine | 0.825 (0.755 to 0.884) | 70.4 | 73.3 | 0.178 |
| V plus Coarse | 0.822 (0.752 to 0.882) | 69.2 | 71.9 | 0.180 |
| Fine only | 0.837 (0.765 to 0.897) | 71.9 | 75.5 | 0.164 |
| Coarse only | 0.829 (0.750 to 0.897) | 74.3 | 76.5 | 0.167 |

The last two rows isolate the local network for comparison only. AUROC uses available raw scores. Brier loss uses available calibrated outputs. Both percentages are balanced accuracy over planned records, counting failures against their class. The secondary cutoff maximizes balanced accuracy on the two calibration groups. As in L1, two training combinations could not achieve the primary calibration sensitivity of 90% because some records lacked a score. No three-group estimate of performance at that operating point is available.

## Does a change in placement affect the output?

We shifted both local fields together by 2 mm on one axis at a time, in both directions, leaving V fixed. For each record we took the largest absolute change across six shifts. The group-averaged result was 0.0417 logit units for Fine versus 0.0470 for Coarse. Their paired difference was −0.0053 (−0.0072 to −0.0034).

Smaller average movement did not guarantee fewer decisions crossing zero. The difference in the proportion with any such crossing was 1.13 (−0.78 to 3.08) percentage points. These synthetic shifts leave the segmentation fixed. They cannot measure robustness to motion, a different scanner or a new tissue estimate.

## Verification and limits

A second execution reproduced all 42 weight files, 1,512 epoch records, local outputs, combined scores and calibration settings. A separate calculation checked 21,672 network outputs, 1,032 signed local fields, 6,192 placements and 2,688 statistical summaries over both runs. The maps describe the local logit contribution apart from its intercept. They do not locate pathology.

The 95% percentile intervals use 10,000 paired draws within group and diagnosis. They condition on the observed groups and fitted predictors. They omit training variation across new samples, the choice of centers and the effect of repeated comparisons. The plan required positive lower limits against V alone and V plus Coarse. Only the first was positive. We retained the rule and did not promote the finer model.

[Design](temporal-detail.md) · [Execution and checks](temporal-execution.md) · [Reference assessment](clinical-reference.md) · [Original training study](center-results.md)

Data sources include [Besga and colleagues](https://doi.org/10.5281/zenodo.3935636) and [BrainLat](https://doi.org/10.1038/s41597-023-02806-8) via [FOMO260K](https://doi.org/10.1038/s41597-026-07688-0). Retain the [noncommercial collection terms](https://creativecommons.org/licenses/by-nc-sa/4.0/). No participant-level information, maps or weights are shared.
