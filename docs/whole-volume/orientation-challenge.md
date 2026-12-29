# WHV-E2 · Does changing frame storage alter the result?

**Engineering protocol, 29 December 2026 UTC.** Specified after the [two-image worker checks](dicom-evidence.md) and the study of [source plane sensitivity](secondary-analyses.md), before running this challenge on development data. The aim is to test the decoder, coordinate transforms, volume integration, prediction and overlays of the existing Cortex 1.4 build. This exercise does not use a new participant, train a classifier or assess disease accuracy. Historical clinical test groups remain sealed.

## Two checks

1. Verify the packaged WHV-P1 E weights against the original independent receipt and sealed selection. Verify the version, inference source, all declared resources, calibration, cutoff, parameter counts and random seeds. Replay the **previously scored** eleven historical validation inputs from their protected tensors in the packaged Python runtime. Reproduce members, probabilities, calls, signed maps and member components on the original four CPU threads. Require exact equality. These are reused development records with known outcomes. No study results may change.
2. Re-encode all 32 original **training** volumes in memory. Use the fixed final E weights only for an engineering comparison to the same array in its original coordinates. Scores from these inputs are in-sample and will never be used to estimate classification accuracy. Reuse just the verified 1 mm segmentation, and only after requiring exact pixel equality of the decoded display grid with the original array. The independent earlier worker checks used fresh segmentations on two training inputs under uncompressed and lossless compression. This larger test does not repeat segmentation, the native window, surface extraction, browser rendering or additional parcel estimation.

Run with the app's own Python interpreter and imported Cortex modules. Build test instances in memory without patient attributes, clinical dates or original metadata. Never write a fixture, image, model or individual result to a public location. The pixel values are still protected. Read only the authorized pilot caches. Use no external service. Keep incomplete and completed run receipts private. Check the selection, release and method digests again at the end.

## Physical coverage

The canonical arrays have 1 mm isotropic spacing. Enumerate all 24 proper signed permutations of the three axes. Each matrix maps stored indices (slice, row, column) to the original array axes (superior, anterior, right). Require determinant +1. The reader sorts slices by position along the cross product of the DICOM direction vectors. It ignores the order of frames in the file for this purpose. Reversing file order does not add another physical orientation.

For each of three possible stored slice axes, enumerate permutations of the other two axes lexicographically and sign vectors lexicographically with negative first. Retain only proper rotations. Number the eight matrices from zero. For training index i and slice axis k from zero, use orientation (i + 3k) modulo 8 within that axis and input format (floor(i/8) + (i modulo 8) + k) modulo 4. This gives three different orientations on every training volume, 96 representations overall and each rotation once in every format. No choice depends on anatomy or a classifier prediction.

| Format | Storage | Frame sequence | Pixel representation |
| --- | --- | --- | --- |
| 0 | Classic MR in ZIP, explicit VR little endian | Shuffled | Unsigned 16 bit |
| 1 | Classic MR in ZIP, implicit VR little endian | Reversed | Unsigned 16 bit |
| 2 | Enhanced MR, explicit VR little endian | Reversed | Unsigned 16 bit |
| 3 | Enhanced MR, explicit VR little endian | Shuffled | Signed 16 bit, offset restored per frame |

Use the physical origin of the first stored plane plus a synthetic translation. Derive row and column cosines in left, posterior, superior coordinates independently of the reader. Reverse order or use a reproducible permutation even when instance numbers increase. Check all original pixel values and physical directions, all eight corners, labels pulled back to native space, each tissue-bearing plane and the integral of the projected brain mask. Verify the display, source and classifier frame mappings directly. Require an original 3D T1 input without contrast or inspection flags. The synthetic fixtures cannot establish full DICOM conformance.

## Numerical commitments

- The packed model and code must match the approved local selection and resource list. The reader must recover the native data in physical order, the original 1 mm image exactly and the correct displayed labels. A missing or extra plane, an incorrect direction or any discrepancy in the identity of the inputs stops the audit.
- Prespecify an absolute tolerance of 0.000001 on the common ten-channel representation, ensemble member logits, final score and signed 3D Grad-CAM field. Require the same threshold, predicted class and member omission counts. Compare the individual 16³ feature-grid dimensions and the aligned 64³ signed field. Verify both the threshold sensitivity summary and the calibrated score using a separate calculation.
- Compare the three possible 1 mm overlays in display coordinates. Count missing or unavailable alternatives. A positive-support failure must not create a map. The active overlay set and peaks must agree with those on the canonical volume. Require byte equality after clipping, scaling and display conversion. Record the largest unrounded map discrepancy.
- Recalculate directly how much the score changes locally with intensity at each source plane, with the labels, geometry and standardization held fixed. Use the canonical intensity gradient, independently calculated physical overlaps and all three native axes. Compare each reordered, normalized intensity profile to within 0.000001 per plane, with exact tissue pixel counts. An empty background plane cannot contribute. Profile sensitivity is distinct from the heatmap and cannot demonstrate disease location.
- Keep all attempts and denominators, and document any violated criterion before revising it or changing software. Agreement under axis reindexing cannot establish performance on a different scanner, a different slice thickness, oblique resampling, motion or a new person. Errors in both copies of a shared component can remain undetected. Preserve the existing tests of mixed series, malformed data and oblique geometry.
