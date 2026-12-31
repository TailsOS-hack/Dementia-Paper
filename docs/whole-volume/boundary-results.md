# Missing coverage and the original scan margin check

> **Provisional results · 31 December 2026.** A [subsequent check](release-findings.md) found the same image under conflicting diagnoses in the source release. This report retains the original development assignments. The [revised analysis](reconciled-evaluation.md) excludes disputed images.

**WHV-L8 · Technical results, 29 December 2026 UTC.** The [exploratory study design](boundary-study.md) followed an initial count of scan exclusions. This analysis concerns the geometry of estimated tissue. It contains no disease prediction, new clinical group, reference diagnosis or direct measurement of anatomical coverage.

## Original fields

Of 281 planned development records, 12 stopped at intake. The other 269 supplied 1,614 faces for independent counting. The margin rule fired on 19 faces across 11 scans, all left or right. The largest flagged face in every rejected image was dominated by the fluid category. Repeating the segmentation on the unchanged rejected images reproduced the reasons for exclusion. Recomputing the face area with cross products or with the two in-plane spacings changed no decision.

The 258 accepted records included 133 of 150 planned AD and 125 of 131 planned controls. Even a perfect classifier of those available images could therefore correctly identify at most 88.7% and 95.4% respectively of the original class denominators. The corresponding limits after intake alone were 94.3% and 97.7%. The distinction matters when a study reports only on scans that reach a classifier.

## A known loss of estimated tissue

We tested the original label arrays of all 258 accepted images. Beginning with the intact array each time, we removed the smallest number of whole planes from a single face sufficient to remove the specified fraction of estimated intracranial tissue. We repeated this at each face. No altered scan went to a classifier.

| Requested minimum loss | Range of the six direction-specific median losses | Warnings across directions | Scans warned in all six directions |
| --- | ---: | ---: | ---: |
| 0.1% | 0.122–0.133% | 1,548 of 1,548 | 258 of 258 |
| 1% | 1.070–1.107% | 1,548 of 1,548 | 258 of 258 |
| 5% | 5.137–5.235% | 1,548 of 1,548 | 258 of 258 |

An [independent implementation](boundary-execution.md) verified all six faces on each of 269 original fields and all 4,644 cuts. Each participant supplied 18 related cuts. Counting them as separate participants would overstate the evidence.

The area check used the remaining labels without estimating them again. Tissue labels near the edge of an incomplete MRI can change when the software sees that image for the first time. Extra empty planes can move the array boundary away from the last image signal. These results do not establish the clinical sensitivity of the warning, the cause of the original margin contacts or the completeness of accepted scans.

The [development data description](brainlat-development.md) explains how this work uses transformed BrainLat data from PT010 of FOMO260K. Credit [Prado et al.](https://doi.org/10.1038/s41597-023-02806-8) and [Cerri et al.](https://doi.org/10.1038/s41597-026-07688-0).
