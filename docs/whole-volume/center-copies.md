# WHV-L1D · checking for transformed copies

**Secondary integrity check, 29 December 2026 UTC.** Specified after the [exact intake audit](center-intake.md) and before the first new calculation below, any BrainLat fit or any cross-center outcome. An identical array under two different records motivated the check. See work on [MRI partition leakage](https://doi.org/10.1038/s41598-021-01681-w) and on [two exported collections](https://doi.org/10.1038/s41598-026-77108-1). The boundaries below are technical review triggers chosen for this study. They have no validated performance for identifying duplicate enrollment.

## Purpose and limits

Check whether a numerical copy could have survived changes of orientation, removal of constant padding, changes in units or rounding. Use only already authorized development images. No registration to other people, face comparison, linkage to identities, search of protected groups or inference about who a participant might be. Keep all image values, vectors, pair-level matches and scan identifiers in local protected memory or storage. A close match is a reason to investigate the released data, never proof that two people are the same.

1. Use the fixed 404 BrainLat AD and CN records, including the two already quarantined entries, and 32 Besga training records only. Recheck the original digests and canonical pixels. Compare arrays of equal dimensions in the same closest-canonical orientation. Separately trim only complete exterior planes of constant corner value and compare the resulting arrays of equal dimensions. Keep the original array for the first comparison. Do not register, scale in space or interpolate participants. Report how many pairs each pass can assess.
2. Center each image by subtracting its arithmetic mean and divide by its Euclidean norm. For a pair of unit vectors, the smaller squared distance to the other vector or its negative is twice one minus the absolute Pearson correlation. Review if this distance is at most 0.002 (absolute correlation at least 0.999). Require a repeat detection of the known quarantined pair as a positive control, regardless of its contribution to the later study.
3. For computational efficiency, sum normalized voxels over nonoverlapping 8 × 8 × 8 boxes, dividing each sum by the square root of the number of actual voxels in the box. Partial boxes have their own counts. Each resulting coefficient is a projection on one orthonormal unit vector. The sum of squared differences of these coefficients cannot exceed the squared distance of the original vectors, by Pythagoras. A large projected distance therefore rules out a qualifying pair. Retain a numerical buffer, and confirm every possible match on the full arrays in double precision. Compare counts with brute force on synthetic arrays, including partial edge blocks, added padding and rescaled copies.
4. Repeat among all successful L1 inputs, regardless of center, on the actual 64³ normalized signal and intracranial fractions independently. Flag either channel at the same criterion. Include a separate left–right reflection of one grid to screen for mirrored copies. Inspect no clinical call or held-out diagnosis. Record the numbers of available images, possible pairs, pairs compared and flagged pairs for each pass and jointly. Do not publish pair identifiers, signatures or group-specific details about isolated matches.

An unexpected match involving eligible model inputs requires review before reporting any L1 result. Freeze the affected analysis, document a correction and recompute every affected fit if an input error is confirmed. A negative screen does not rule out a different scan from the same person, geometrically altered images, a copied portion, transformations below the correlation threshold or overlap with a protected source. Independent evaluation still requires provider-supported participant separation. No new exclusions, corrections or label changes follow from a numerical flag alone.

## Run locally

Use the first mode after the archive audit. The second requires a verified preparation roster. Each invocation verifies its own source version and input digests. Use different folders for different releases. Only the private study root is valid.

```sh
umask 077
python -Werror::RuntimeWarning -m cortex.study.center_copies "$STUDY" raw
python -Werror::RuntimeWarning -m cortex.study.center_copies "$STUDY" model
```
