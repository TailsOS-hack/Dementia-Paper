# WHV-L2 · how stable are the estimated structures?

**Planned technical extension, 29 December 2026 UTC.** Recorded before BrainLat image preparation, model fitting or evaluation. The exact [L1](center-training.md) release, cohorts, cutoff rules, technical failures and published [L1S](center-planes.md) and [L1D](center-copies.md) checks remain unchanged. This extension quantifies sensitivity to a representation choice in the pipeline. It does not establish anatomical accuracy.

## Two coordinate systems in Cortex

Cortex estimates tissue on a 1 mm grid in a common orientation. To build the 64³ model input it first returns those hard labels to the original MRI coordinates by nearest-neighbor sampling. It integrates the resulting voxel volumes. The optional cortical network in the viewer instead receives the 1 mm array. With unequal voxel sizes, an oblique acquisition or a displaced voxel grid, resampling can change the amount of labeled tissue. Sending the native labels back to the 1 mm grid can introduce another change.

Use the [observer](../../cortex/study/center_space.py) to retain the first 1 mm labels **before** returning them to the original space. Never make a second 1 mm estimate by interpolating the stored native labels. Save only successful cases from the designated preparation. For the 32 earlier training inputs the native grid already equals the 1 mm grid. Verify that identity and use the original verified labels. No new external case is eligible. Only the private label files, geometric transform and checksums needed to re-create this computation may enter the local working area. Do not add a separate copy of the MRI.

The observer does not affect the preparation result. It delegates all original calls, recording only outputs. A recording fault stops execution separately from an unsupported image. Compare each new set of labels on the original grid to the nearest-neighbor projection of the stored 1 mm labels. Require identical unsigned bytes, dimensions, spacing and coverage, plus digests matching the capture and the study receipt. Reconstruct the 1 mm image from the authorized source and require its original digest at any later use by the parcellation model.

## Technical comparison

On all supported images record all eight L1 tissue groups and total labeled volume in each coordinate system. Multiply voxel counts by voxel volume. Report within-image differences, signed and absolute, for the intracranial fractions as well as volumes. Include hippocampal and inferior horn results, zero denominators, the 95th percentile of the absolute change and the largest observed difference. Describe between-person variability separately. Split aligned and oblique inputs. Do not assume that axis alignment guarantees an unchanged sampling grid. The original Besga identity case must have zero difference. Group the results by center without demographic or diagnosis cross-tabulations.

This comparison requires no training or clinical labels. It also preserves the option to test richer anatomy on the original display grid. Specify that separate training and failure policy before estimating any such features on BrainLat. The 1 mm labels are automated estimates. They cannot replace the [comparison against manual outlines](anatomical-results.md), and any future parcel volumes must not be described as cortical thickness.

## Reproduction

For this extension invoke the wrapper below in place of the standalone L1S capture command. It calls that command's complete preparation function in the same process and retains its original files and checks. Do not run both preparations concurrently. Continue with the original L1D and training sequence.

```sh
umask 077
python -Werror::RuntimeWarning -m cortex.study.center_space "$STUDY" prepare
python -Werror::RuntimeWarning -m cortex.study.center_space "$STUDY" compare
```
