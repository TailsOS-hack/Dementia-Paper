# Positive Grad-CAM signal under one shared change of reference

**WHV-X6, exploratory development and transfer results.** The [plan](reference-retention.md) follows the initial [sign results](reference-bounds-results.md). We knew those results before defining this study. The principal measurement, on standard MR-ART acquisitions, remains pending.

The same reference across all people and positions reduced the average positive signal inside the original highlighted area to **29.0% of its original value** in a separate repeat-scan sample. The score and predicted class stayed fixed. This demonstrates dependence of the map on its internal representation. It says nothing about how a physical intervention would affect the prediction.

## What the ratio measures

For each eligible acquisition we selected the strongest positive tenth of positions in the original foreground for the predicted class. We kept those positions fixed as we moved the subtraction of each of eight training means between a common foreground distribution and the corresponding tissue distribution. The total amount subtracted per channel is unchanged. The underlying score function is identical. We measured the sum of the new positive values divided by the original sum there, before display scaling. A ratio of one means equal total positive signal in the area. A value above one is possible. This quantity measures neither visible area nor the fraction of the entire new map inside that area.

## Results with a frozen choice

We minimized the mean ratio on 11 historical validation acquisitions, all eligible, then recorded the choice before applying it to ON-Harmony. The latter contributed 147 eligible maps out of 165 acquisitions from 20 volunteers. The 18 unavailable maps reflect earlier processing failures. Each volunteer contributed one mean of eligible ratios. There were 49,961 and 640,264 selected grid positions, respectively. These are computational positions. Only participants enter the resampling.

| Choice | Historical validation | ON-Harmony |
| --- | ---: | ---: |
| Original comparison | 1.000 | 1.000 |
| Foreground for all channels | 5.025 | 0.769 (0.764 to 0.774) |
| Corresponding tissue for each | 0.358 | 0.289 (0.269 to 0.308) |
| Fixed from historical validation | 0.345 | 0.290 (0.270 to 0.309) |
| Minimum for this sample | 0.345 | 0.163 |
| Different choice allowed at each position | 0.072 | 0.104 |

The large foreground ratio in the development sample persisted in its median of 4.703. Ratios can be sensitive to small original denominators and depend on the original predicted direction. Comparisons between cohorts also change the participant mix. The last row is a lower benchmark, potentially impossible as a single heatmap.

On the repeat sample the fixed choice was 0.479 below foreground alone (paired difference −0.494 to −0.465) and **0.00084 above** tissue alone (+0.00081 to +0.00087). The optimized discovery choice did not improve on the simple tissue alternative here. Optimizing afresh on this sample reduced the ratio by a further 0.127. This last comparison used the same scans for optimization and measurement. Parentheses show descriptive 95% person bootstrap ranges for fixed comparisons, each based on 10,000 resamples. No sampling interval is implied for an optimum.

## Checks and reproducibility

- The [optimization check](../../cortex/study/retention_limits.py) recomputed a feasible upper value and a lower bound for the same common-reference problem using outward rounding. The numerical gaps were below 0.00000008 in historical validation and 0.00000016 in repeats. The guarantees concern the computed coefficients only.
- We reproduced X5 and verified the fixed choice using [fresh gradient calculations](../../cortex/study/reference_retention.py). Across these two groups the maximum numerical probability discrepancy for the fixed choice was below 0.000000000000001. All decisions matched. The largest discrepancy in ratios was below 0.00000000000001. Earlier preprocessing, model and gradient limitations remain.
- After the first result a [separate implementation](../../cortex/study/retention_audit.py) computed validation features, fields, supports and ratios in NumPy. An independent linear program used a variable at each selected position and eight aggregate constraints. The minimum differed by less than 0.00000006. The largest difference among all four ratios was below 0.00000024. The same input and weight files were used.
- See the [protected study commands](../../cortex/README.md) and run `python -m cortex.study.retention_audit "$PRIVATE"` after fixing the reference. The study does not modify Cortex, its prediction or any existing viewer map. It is restricted to the declared reference family and cannot establish a disease location.
