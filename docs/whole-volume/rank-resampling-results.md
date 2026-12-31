# Resampling the endpoints for missing rankings

> **Provisional results · 31 December 2026.** A [subsequent check](release-findings.md) found the same image under conflicting diagnoses in the source release. This report retains the original development assignments. The [revised analysis](reconciled-evaluation.md) excludes disputed images.

**WHV-L14 · retrospective sensitivity analysis, 29 December 2026 UTC.** We previously reported how missing records could change the ranking of two fitted models in the [observed groups](ambiguity-results.md). We then asked how much the endpoints of that range would change if the records themselves appeared at different frequencies. We knew the endpoints when we proposed this [follow-up](rank-resampling.md).

Under the least favorable assignment for the 3D model E against the full axial model B, the mean AUROC difference was still positive in the planned records. The 2.5th percentile of that endpoint across resamples was negative. The fixed-record result therefore needs a qualification about sampling. In the smaller population that passed intake, the entire central interval for the lower endpoint remained positive. Neither calculation makes a claim about another hospital.

## Which estimates vary?

For each comparison we used the same three groups, assessed without their own training or calibration data. The difference subtracts the second model from the first. We averaged the differences in within-group AUROC equally. Rows marked **All** retain 281 planned records. **Intake** retains 269 records after the first 12 exclusions. Both have the same 258 scored records. We computed observed ranking for pairs with both scores. The other two columns assign the worst and best possible orderings of missing comparisons for the model difference.

| Records · comparison | Observed pairs | Lower endpoint | Upper endpoint |
| --- | ---: | ---: | ---: |
| All · B-A | −0.0554 (−0.1054 to −0.0050) | −0.1203 (−0.1730 to −0.0658) | 0.0305 (−0.0278 to 0.0892) |
| All · E-B | 0.1601 (0.0923 to 0.2340) | 0.0599 (−0.0167 to 0.1405) | 0.2106 (0.1441 to 0.2835) |
| All · V-E | −0.0393 (−0.0802 to −0.0031) | −0.1087 (−0.1557 to −0.0658) | 0.0421 (−0.0077 to 0.0881) |
| All · V-R | −0.0358 (−0.0766 to 0.0006) | −0.1056 (−0.1530 to −0.0628) | 0.0452 (−0.0047 to 0.0908) |
| All · V-J | −0.0419 (−0.0850 to −0.0037) | −0.1113 (−0.1611 to −0.0668) | 0.0394 (−0.0115 to 0.0874) |
| Intake · B-A | −0.0554 (−0.1060 to −0.0051) | −0.0898 (−0.1430 to −0.0364) | −0.0099 (−0.0658 to 0.0449) |
| Intake · E-B | 0.1601 (0.0928 to 0.2333) | 0.1070 (0.0346 to 0.1853) | 0.1869 (0.1201 to 0.2602) |
| Intake · V-E | −0.0393 (−0.0809 to −0.0025) | −0.0760 (−0.1217 to −0.0356) | 0.0039 (−0.0428 to 0.0475) |
| Intake · V-R | −0.0358 (−0.0772 to 0.0011) | −0.0728 (−0.1187 to −0.0319) | 0.0071 (−0.0393 to 0.0509) |
| Intake · V-J | −0.0419 (−0.0853 to −0.0033) | −0.0787 (−0.1261 to −0.0367) | 0.0012 (−0.0473 to 0.0465) |

A uses nine axial positions. B uses all positions. E adds 3D processing and estimated anatomy. V includes local weighting and changes the regional and training rules. R uses eight fractions and J uses five directional measurements. In the [original study](center-results.md), the operating point for the primary classification comparison could not be estimated across groups. A ranking check cannot resolve that limitation.

Each cell contains the point estimate followed by the central 95% of 10,000 resamples for **that particular statistic**. Each draw selects records with replacement within source and diagnosis, carrying the results from both models and any failures together. We do not resample pairs independently. The endpoints are calculated again in each draw. An interval around the lower endpoint and an interval around the upper endpoint do not form a joint confidence statement for all completions.

## Could the missing scores change the direction?

| Records · comparison | Always lower | Range spans zero | Always higher |
| --- | ---: | ---: | ---: |
| All · B-A | 1,494 | 8,505 | 1 |
| All · E-B | 0 | 585 | 9,415 |
| All · V-E | 472 | 9,528 | 0 |
| All · V-R | 355 | 9,645 | 0 |
| All · V-J | 634 | 9,366 | 0 |
| Intake · B-A | 6,381 | 3,609 | 10 |
| Intake · E-B | 0 | 18 | 9,982 |
| Intake · V-E | 4,294 | 5,704 | 2 |
| Intake · V-R | 3,736 | 6,260 | 4 |
| Intake · V-J | 4,760 | 5,238 | 2 |

Each row counts 10,000 resamples. Always lower means the first model ranks worse for every possible placement of missing scores **in that draw**. Always higher means it ranks better for every placement. When the range contains zero it does not force a strict ordering. The endpoints are attainable under arbitrary placement, though every intermediate value need not be. No missing score was imputed. Counts describe this exercise. They do not give probabilities of a positive result in a new population.

## Checks and limits

The exact standard deviation of the lower endpoint for E minus B under empirical resampling of all planned records was 0.03958. The 10,000 draws gave 0.03965. The maximum absolute discrepancy between exact and sampled standard deviations across all 100 endpoints was 0.00081. An independent numerical calculation reproduced all 150 interval summaries, 100 conditional variances and 50 sign tables across groups and denominators. The same outputs resulted from both original training runs.

This analysis uses fixed fits and treats source records as distinct. It cannot correct uncertain identity, provide a meaningful counterfactual score for an invalid record, account for the choice of sites or quantify variation from retraining. It is exploratory with multiple related comparisons.

[Calculation and verification](rank-resampling.md) · [Coverage and failures](center-coverage.md) · [Clinical reference](clinical-reference.md)

Data sources include [Besga and colleagues](https://doi.org/10.5281/zenodo.3935636) and [BrainLat](https://doi.org/10.1038/s41597-023-02806-8) via [FOMO260K](https://doi.org/10.1038/s41597-026-07688-0). Retain the [noncommercial collection terms](https://creativecommons.org/licenses/by-nc-sa/4.0/). No participant-level ranks or imaging data are shared.
