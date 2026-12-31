# Frame storage and the packaged Cortex result

**WHV-E2 · engineering results, 29 December 2026 UTC.** The [protocol](orientation-challenge.md) and [implementation](orientation-execution.md) preceded this comparison. The first trials used one private Cortex 1.4 build and its original WHV-P1 E selection. The subsequent repetitions below kept that selection. No model selection, training or assessment on new participants.

## Replaying the previous research outputs

On all eleven previously inspected historical validation tensors, the packaged application reproduced the original three member logits, final score, decision and stored signed field and components. The maximum discrepancy between a separate scalar calculation from member logits and the reported score was 2.644e-8. No decision changed. This check starts from existing model tensors. Both earlier errors were reproduced.

## Changing the stored frames

Re-encoding 32 training images three ways each produced 96 trials. Each image appeared once along each original axis. The assignment crossed 24 proper axis rotations with four formats, once per combination across the study. A person contributed to three different formats. These are repeated technical tests on the same people. We did not score training accuracy.

| Partition | Trials | Stored planes | With tissue | Active | Display maps |
| --- | ---: | ---: | ---: | ---: | ---: |
| All | 96 | 19,952 | 14,335 | 14,335 | 288 |
| Axial | 32 | 5,616 | 4,582 | 4,582 | 96 |
| Coronal | 32 | 8,192 | 5,314 | 5,314 | 96 |
| Sagittal | 32 | 6,144 | 4,439 | 4,439 | 96 |
| Classic explicit | 24 | 4,992 | 3,613 | 3,613 | 72 |
| Classic implicit | 24 | 4,992 | 3,570 | 3,570 | 72 |
| Enhanced unsigned | 24 | 4,992 | 3,586 | 3,586 | 72 |
| Enhanced signed | 24 | 4,976 | 3,566 | 3,566 | 72 |

Read the three axis rows and four format rows as **separate partitions** of the same 96 trials. The source axes correspond to superior, anterior and right in the original isotropic arrays. A plane has tissue if the automatic segmentation marked any foreground. Active means the sum of absolute local derivatives with respect to normalized intensity exceeded 10⁻¹² with the anatomy, normalization and grid held fixed. This is a local sensitivity check. It does not quantify the effect of removing a plane or the accuracy of the anatomical estimates.

Every trial retained the recovered pixels, expected physical directions, tissue counts, target class, cutoff checks, and available map peaks and bytes. There were 96 original, 96 foreground and 96 tissue-reference displays out of 96 possible displays each. The comparison used the predicted class in the interface. A map without positive support must stay unavailable.

| Largest absolute discrepancy | Observed |
| --- | ---: |
| Ten-channel model input | 3.725e-9 |
| Member logit | 0 |
| Final score | 0 |
| Signed gradient-weighted field | 0 |
| Display field before rounding | 9.714e-17 |
| Independent score calculation | 6.419e-8 |
| Share of intensity sensitivity on a single plane | 4.874e-10 |
| Relative discrepancy in integrated mask volume | 1.366e-7 |

A separate program rechecked the release identity, selection, method digests, schedule and all 32 private receipts, including counts in every axis and encoding group and the maximum errors. Earlier tests of the full image worker reran segmentation on [two training acquisitions](dicom-evidence.md) with two encodings each.

## Repetition with Cortex 1.5

The new inspection step identified exact repetitions in the original **synthetic** test image. Comparing all nonuniform planes found five pairs of identical arrays across the three axes. The artificial pattern repeated every 57 units. We kept this input as a rejection check for each format and made a second pattern with period 149, longer than any axis. It contained no duplicate nonuniform planes. All four positive tests recovered the original data and produced the three expected displays. No participant image or acceptance rule was changed to pass the test.

With version 1.5, we repeated the eleven previous tensor checks and the 96 orientation trials. An independent comparison found identical numerical results for all 32 training records, the 11 replays and every aggregate above, including 14,335 active tissue planes and 288 map displays. Version-specific software receipts were checked separately. The repeated measurements do not increase the sample size.

## Repetition with Cortex 1.6

The 1.6 release added an experiment that blurs copies of the processed inputs. We repeated the 96 storage trials and 11 tensor checks. The independent comparison checked the new software identity and compared every numerical record against both earlier builds. All counts and error measures matched. This includes 19,952 stored planes, all 14,335 tissue planes with detectable response and 288 map displays. The trial does not rerun the blur experiments on these 96 inputs. See the [separate whole-worker comparison](dicom-evidence.md).

## Repetition with the Cortex 1.7 candidate

The [build 11 source](https://github.com/TailsOS-hack/Dementia-Paper/tree/4377c744939d312ac47fb1ec2e56e6ed9e6fced6) added a nominal thickness check and a grayscale page view of all original and reconstructed slices. We verified 34 packaged resources, the same 11 earlier output records and all 96 training-image encodings. A separate calculation checked each record against the previous builds. Across 19,952 stored planes, all 14,335 with tissue had a detectable response. All 288 overlays remained available. The maximum discrepancies for reported scores, logits and signed fields were zero. The independent scalar check from the logits differed from the reported score by at most 6.42 × 10⁻⁸ in the 96 trials. These results describe the engineering test under its original definition of a response. They cannot establish that each plane changed the decision.

## Limits

The larger test reused the original segmentation **after** exact recovery of its input. The images were 1 mm isotropic and rotations were signed axis permutations. This does not test arbitrary oblique reconstruction, a new segmentation, surface or browser behavior, incorrect scanner metadata or disease accuracy. Shared errors can pass a consistency check. The [model card](model-card.md) separates these results from the evidence on missed cases, false alarms, the influence of age and heatmap reliability. The independent clinical evaluation remains closed.
