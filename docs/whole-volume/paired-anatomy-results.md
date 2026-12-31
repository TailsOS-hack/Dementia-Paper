# How closely did the hippocampal outlines agree?

**WHV-V3 · 31 December 2026 UTC · technical comparison.** Twenty volunteers aged 18 to 25 each had a T1 scan at 3 T and 7 T. We compared the two estimates separately with bilateral manual labels on a 7 T T2 image. No disease predictions were made. This is an assessment of anatomy in young adults. It cannot establish whether a heatmap shows diseased tissue.

## The same volunteers at two field strengths

| Input | Measured | Missing | Mean Dice (95% interval) | Bounds over all 20 |
| --- | ---: | ---: | ---: | ---: |
| 3 T | 16 | 4 | 0.676 (0.649 to 0.700) | 0.540 to 0.740 |
| 7 T | 20 | 0 | 0.743 (0.731 to 0.754) | 0.743 to 0.743 |
| 7 T minus 3 T | 16 | 4 | 0.067 (0.042 to 0.095) | 0.002 to 0.202 |

Among the 16 complete pairs, the mean increase in Dice was 0.067. The 7 T T1 acquisition shares a field strength with the manual reference image. This design cannot determine how much of the change is due to the field strength, sequence, resolution, registration or tracing protocol. The unmodified software is the only method in this table. A [separate experiment](volume-memory.md) examines the four unavailable estimates.

We credited overlap only on the correct side. Dice is twice the intersection divided by the sum of the two mask sizes. One indicates complete agreement and zero indicates no agreement. The difference is a mean within-person change using complete pairs. The available people may differ between the first two rows. We resampled people 10,000 times for two-sided percentile intervals, retaining the within-person pairs for the contrast.

The last column has a different purpose. We allowed every missing Dice value to range independently from zero to one. Those bounds include all 20 participants and imply no probability distribution. The contrast uses both measured and missing values from each field. These results depend on the selected tracing protocol, acquisition and coordinate transformation.

## What passed through the measurement process?

| Input | Planned | Estimated | Quality passed | Forward | Reverse | Both | Flagged | Mean gap (mm) | Largest gap (mm) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 T | 20 | 16 | 16 | 20 | 20 | 20 | 4 | 1.981 | 4.614 |
| 7 T | 20 | 20 | 20 | 20 | 20 | 20 | 0 | 0.681 | 1.068 |

All four unavailable results were 3 T inputs. Reopening each one with the same display transformation and stopping before the expensive network call reproduced the compact field-of-view rejection. All four nonempty boxes exceeded 19 million voxels. Two also exceeded the 320-voxel limit along an axis. This is a local processing limit. It does not establish that these acquisitions were incomplete. We did not replace inputs or remove them from the bounds.

Each maximum round-trip gap used the image center and points 40 mm to either side on each physical axis. The last two columns summarize those maxima across scans with both registrations. We flagged a missing reverse result or a maximum gap exceeding 3 mm. A small round-trip shift can coexist with an incorrect fit. We kept finite primary comparisons even if flagged. The separate quality check concerns the original preparation procedure.

## Overlap and volume

| Input | Covered | Inside | Left Dice | Right Dice | Relative gap | Absolute gap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 T | 0.848 (16) | 0.562 (16) | 0.692 (16) | 0.659 (16) | 0.512 (16) | 0.512 (16) |
| 7 T | 0.912 (20) | 0.627 (20) | 0.741 (20) | 0.744 (20) | 0.459 (20) | 0.459 (20) |
| 7 T minus 3 T | 0.065 (16) | 0.064 (16) | 0.050 (16) | 0.084 (16) | −0.048 (16) | −0.048 (16) |

The mean relative volume gap was 51.2% at 3 T and 45.9% at 7 T. Both estimates were larger on average than the reference. High coverage of a tracing can coexist with substantial area outside its boundary. A region name in Cortex is an approximate anatomical label.

Each cell is a mean with the contributing count in parentheses. Covered divides overlap by the traced volume. Inside divides overlap by the estimated volume. The relative gap subtracts the traced volume from the estimate and divides by the traced volume. The absolute gap averages the magnitude of this relative difference. The last row in each column uses a paired difference of that metric.

| Input | Unflagged | Quality passed | Inverse grid | Shift mean | Shift minimum | Shift maximum |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 T | 0.680 (14) | 0.676 (16) | 0.680 (16) | 0.608 (16) | 0.489 (16) | 0.688 (16) |
| 7 T | 0.743 (20) | 0.743 (20) | 0.748 (20) | 0.646 (20) | 0.541 (20) | 0.718 (20) |
| 7 T minus 3 T | 0.062 (14) | 0.067 (16) | 0.067 (16) | 0.038 (16) | 0.054 (16) | 0.025 (16) |

These are means of Dice with counts. Inverse grid uses the inverse of the forward fit to compare on the estimated grid. We also tested six translations of 2 mm along the physical axes. We averaged the mean, minimum and maximum across people after calculating each measure within person. We selected no translation to improve overlap. Different voxel sizes, image contrast, alignment and tracing conventions all affect this comparison. It cannot separate the effect of field strength alone.

## Reproduction and attribution

The [design](paired-anatomy.md) and [execution record](paired-anatomy-execution.md) describe the inputs, rigid registrations, reported overlap, paired summaries and missing-value rules. A second implementation checked all 40 scan records and 63 summaries. Both computations depend on the same segmentations and fitted transforms. The data remain separate from training and from the [earlier anatomical evaluation](anatomical-results.md).

Study data by Shuyu Li, Lei Chu, Baoqiang Ma, Xiaoxi Dong, Yirong He, Debin Zeng and Tongtong Che, [Figshare+ v1](https://doi.org/10.25452/figshare.plus.26075713.v1), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We derived tissue estimates, rigid alignments and aggregate comparisons from the original T1, T2 and label data. See the [source publication](https://doi.org/10.1038/s41597-025-04586-9).
