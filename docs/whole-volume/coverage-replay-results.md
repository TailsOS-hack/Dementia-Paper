# WHV-L12 · Empty borders can conceal missing brain tissue

**31 December 2026 UTC.** All 96 shortened inputs stopped at the scan margin check. The same 96 cuts surrounded by zeros passed preparation. The retained pixels and the loss of originally estimated tissue were the same. Adding a border restored the array dimensions. It could not restore the removed tissue.

This [planned engineering experiment](coverage-replay.md) used the 32 original Besga training inputs, with three cuts per scan. We removed at least 1% of the estimated intracranial voxels in each challenge. Mean loss was 1.133% and the range was 1.001% to 1.304%. We ran the segmentation again on every version. No altered input received a disease prediction.

| Version | Images | Prepared | Ordinary outer-face alert | Candidate alert after skipping constant planes |
|---|---:|---:|---:|---:|
| Intact | 32 | 32 | 0 | 0 |
| Shortened | 96 | 0 | 96 | 96 |
| Same pixels with zero padding | 96 | 96 | 0 | 96 |

Each of the six directions had the same pattern in 16 paired challenges. Each person supplied three pairs. For all 32 people the fraction reaching preparation increased by one when padded. The paired difference was 100 percentage points. All 10,000 participant bootstrap draws returned that same value because the observed responses were identical. This resampling procedure cannot estimate how often the result would differ in a new population.

## Why the check failed

The ordinary check measures estimated tissue at the outermost planes. The padded arrays had no estimated tissue touching those planes. At the actual altered face, the new segmentations contained a mean of 3,827 mm² of estimated intracranial tissue in the padded condition. The ordinary warning threshold is 180 mm². The mean foreground Dice against the **retained** reference was 0.9941 for both versions. Mean tissue-label agreement on the foreground union was 95.40% for each. A good overlap with retained anatomy can coexist with missing tissue.

The descriptive candidate skips exactly constant planes in the original intensity array, then checks the first three planes inward. Both the conventional and experimental checks can fail under other acquisitions or processing. The 32 intact inputs were training images that had already passed preparation. No independent reader established completeness. The edits were artificial, on one spatial grid and at one loss level. This check cannot estimate the frequency of missing anatomy in actual DICOM exports.

## Verification and use

The [recalculation](coverage-replay-execution.md) reproduced the source geometry, paired outcomes, 10,000 resamples and 979 summary entries. It checked stored evidence from two calculations of the altered mask borders. It did not repeat the full segmentation independently. The 32 intact replays reproduced the stored masks and ten-channel inputs.

The app still needs the complete original acquisition. Inspect the source planes with the heatmap hidden. Empty added planes can conceal cuts, even when every plane in the exported file is present. This experiment makes no change to the app's decision rule or model. See [Besga and colleagues](https://doi.org/10.5281/zenodo.3935636) for the underlying source.
