# Same decision, different locations

**WHV-X3 and X3B.** The [original experiment](centering.md) failed its numerical gate. The [recorded amendment](precision.md) retained every case and allowed interpretation only within an entire pre-existing split that passed all checks. All results here are exploratory.

## Which calculations matched

The 96 training logits from the original held-fold batches and their 32 double-precision calibrated scores reproduced exactly. For one training score at the exact decision threshold, the single-volume calculation went below the cutoff. The largest difference from a stored probability was 0.000000406 or less. Reapplying both calibration paths to the recorded logits gave the original decisions. Both paths applied to the single-volume logits gave the one disagreement. The independent NumPy calculation agreed with the single-volume decisions. This implicates the batch-dependent calculation of the member outputs at an exact tie. Calibration precision alone did not explain the disagreement.

**All training map comparisons are withheld.** The study retains the original training decisions. In particular, no infinitesimal offset was added to rescue the tie. The first X3B run completed numerical comparisons but its report writer rejected a NumPy integer. Converting that count to a native integer and repeating the full computation produced the saved record.

The 11 previously used validation cases reproduced the stored logits, single-volume scores and original signed maps exactly. For the independent double-precision implementation and validation inputs the maximum absolute errors were below 0.00000277 per logit, 0.000000330 per probability and 0.000000063 in a signed voxel. All decisions agreed. Within the double-precision calculation the alternative forms differed in logit by less than 3 × 10⁻¹⁵. This check starts at the processed tensor. Both implementations ran on the same machine.

## What changed without changing the classifier

The fixed AD target was used on each scan regardless of its call. The foreground comparison was the focal analysis. The original map supplied enough positive tissue for a top decile on 8 of 11 scans. Both centered maps did so on 11 of 11. The remaining three have no paired Dice value.

| Terminal representation compared with original | Mean rank correlation within foreground (11) | Mean Dice of strongest positive deciles (8) | Mean positive signal outside foreground (11) |
| --- | ---: | ---: | ---: |
| Original, unmasked | 1.000 | 1.000 | 53.3% |
| Training mean subtracted uniformly | 1.000 | 1.000 | 95.5% |
| Training mean subtracted over estimated foreground | 0.855 | 0.620 | 14.3% |

The foreground Dice interval was 0.598 to 0.643, with 10,000 participant bootstrap draws among eight eligible comparisons. For the signed foreground rank correlation it was 0.845 to 0.864. These are conditional descriptive intervals. The uniform change preserves ordering because it adds the same constant at every position. The three estimates outside foreground refer to positive mass **before** clipping the display to the mask. They are fractions of different positive totals, not a count of physical voxels.

The anatomical branch accounted for 98.2% of the mean relative absolute component mass before the two signed fields were added. Among 88 region-by-scan terms, 47 had opposite signs between the original integrated projection and the centered contribution to the logit. In 24 the contribution was positive while the integrated projection was negative. These are linked measurements on 11 people. Their sign differences do not indicate pathology in any named region.

A numerical match to the model’s output is necessary for an explanation. That check alone cannot identify a unique location or biological process. The original map in Cortex is unchanged. The [follow-up](reference-fields.md) tests the effect in other acquisitions.
