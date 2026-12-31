# WHV-L17 · The same scan can carry conflicting labels

**31 December 2026 UTC.** An identical T1 scan had conflicting group assignments. This affects an eligible input in the original development comparison. The difference could reflect an export, labeling or provenance problem. These checks cannot determine the cause, resolve the clinical labels, certify that other records come from distinct people or demonstrate separability of diagnoses. Earlier results involving the release remain provisional.

## What was verified

The [source check](release-comparison.md) covered 1,173 advertised T1 copies from 587 sessions of the pinned PT010 release. It visited all 171,991 possible pairs of sessions. Four disjoint pairs matched exactly. There was no detected overlap with the 2,532 earlier receipts. These earlier checks did not open independent clinical test scans.

Adding the 32 original pilot training images gave 619 images and 191,271 possible pairs. Two [separate implementations](release-review.md) agreed on the dimensions and the flagged pairs in both comparisons.

| View | Pairs with compatible dimensions | Flagged pairs |
|---|---:|---:|
| Full field | 10,839 | 9 |
| Constant margins removed | 1,242 | 8 |

The two rows overlap. They include the four exact pairs in both views. All five additional pairs involved nonidentical arrays outside both planned analysis samples. Their grids matched physically. No additional flag involved the pilot. A full-field correlation can cross the threshold when both images have an identical constant border, even if the two interiors fall below the threshold. The separate [integer calculation](release-margin.md) reproduced that pattern, including both decisions and the sufficient statistics. The threshold remained 0.999 in absolute correlation. We withheld both records in each flagged pair. The screen cannot establish identity.

## Consequences

The [initial strict check](release-comparison.md) failed because it found additional flags. The first additional review also stopped because it mistook a missing flag for an absent comparison. Both stops remain part of the record. The revised verification repeated the inventory, array, physical and membership checks. It confirmed the reason for the threshold crossing and excluded all 18 endpoints from further use.

The [quarantine](../../cortex/study/quarantine.py) and prior score receipt verified against both planned rosters. The [new development comparison](release-integrity.md) retains all 281 planned records in failure-aware denominators. The [separate competing-dementia test](competing-dementia.md) retains its 115 planned records as well. Affected images cannot enter the revised training, calibration, predictions or spatial explanations. We omit subgroup counts, image identifiers, files and individual measurements. The original weights and results remain unchanged. No claim of model improvement follows from this file review.

Before submission the data custodian needs to review the source conflict through an authorized private channel. The revised analyses remain exploratory and dependent on the earlier development work. See [use and attribution conditions](brainlat-development.md).
