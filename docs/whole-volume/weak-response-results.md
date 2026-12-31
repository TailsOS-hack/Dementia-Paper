# When a tissue-bearing slice has almost no influence on a score

> **Provisional results · 31 December 2026.** A [subsequent check](release-findings.md) found the same image under conflicting diagnoses in the source release. This report retains the original development assignments. The [revised analysis](reconciled-evaluation.md) excludes disputed images.

**WHV-L1S · Exploratory development evidence, 29 December 2026 UTC.** The three-center study fitted E without the center being evaluated. This is the architecture used in the research app, with different weights and calibration. The [question and measurement rules](weak-planes.md) followed the first count of low-activity slices. No test group, class comparison or new model selection enters this analysis.

## What passed through the model

The volume checks retained 258 of 281 scans. All 48,315 tissue-bearing planes in the first source dimension of those 258 scans entered the input. In the [intensity derivative](center-planes.md), the raw mean logit responded above the fixed floor on all 48,315 planes. After calibration, 48,303 remained above the floor. The other 12 had a positive sum of absolute derivatives at or below 10⁻¹². None was exactly zero. These 12 are still counted below the activity requirement.

The 12 selected planes contained a median of 11 estimated tissue voxels, about 0.015% of the area of the largest tissue section in their own scans. The model's calibration reduced the apparent effect of an already small response. Small area, weak dependence on intensity and the score transformation can all matter. The study cannot assign a separate causal effect to each.

## Changing a copy

For each of the 12 planes we changed the normalized MRI signal in both directions by 1/32 using the signs of its logit derivatives. Each had an above-floor comparison in the same scan, selected by area and proximity. There were five distinct comparison planes among the 12 matches. The experiment kept estimated tissue fixed.

| Measure | Below-floor planes | Matched planes, including reuse |
| --- | ---: | ---: |
| Comparisons | 12 | 12 |
| Identical working-precision calibrated scores in both directions | 12 | 12 |
| Identical working-precision logits in both directions | 12 | 12 |
| Median larger absolute change in double-precision score | 3.11 × 10⁻¹⁵ | 1.36 × 10⁻¹³ |
| Median larger absolute change in double-precision logit | 1.85 × 10⁻¹¹ | 1.85 × 10⁻⁹ |

All figures compare the altered copy with its own precision-specific baseline. Double precision revealed a nonzero effect in both groups. The largest absolute movement in the below-floor calibrated scores was less than 3 × 10⁻¹⁴. Even the differences in baseline numerical precision were larger than this effect in some cases. A detected derivative does not promise an observable change under a finite edit. No result supports treating each slice as equally informative.

## Checks and limits

An independent program rechecked the source counts and matched assignments, projected perturbations and replayed the 17 distinct planes using functional operators on the same frozen parameters. It verified 102 ensemble evaluations. The first receipt check stopped on differing multiplication orders when reconstructing the calibration factor. The corrected receipt check uses the exact production order, rejects an adjacent floating-point value and separately verifies the derivative using the other order. The tolerance, activity definition and original results did not change.

The 12 pairs share scans and controls. They do not represent independent participants. This targeted, post hoc numerical experiment contains no scanner noise model or new clinical data. No comparison warrants a change to an operating threshold.

See the [data and processing description](brainlat-development.md). This work includes transformed BrainLat inputs from PT010 in FOMO260K. Credit [Prado et al.](https://doi.org/10.1038/s41597-023-02806-8) and [Cerri et al.](https://doi.org/10.1038/s41597-026-07688-0).
