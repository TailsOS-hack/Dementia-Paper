# Axial pooling and training effects

**WHV-S2.** Used the [specified four combinations](pooling.md). Each ensemble retained its own frozen training and calibration in the first analysis. The replay differed by at most 0.000000122 in logit and 0.000000059 in score. Both original decision vectors matched. Neither sample is a new clinical test.

## Balanced accuracy with original calibration

| Sample | Trained on 9, averaged 9 | Trained on 9, averaged 64 | Trained on 64, averaged 9 | Trained on 64, averaged 64 |
| --- | ---: | ---: | ---: | ---: |
| Nested development, 32 people | 63.6% | 54.3% | 50.0% | 52.2% |
| Reused validation, 11 people | 87.5% | 50.0% | 50.0% | 42.9% |

The nine positions accounted for 24.1% of foreground mass on average in the nested sample and 24.0% in validation. An average of 45.0 and 45.1 of 64 grid positions had positive occupancy. These are grid positions after resampling. All 160 or 176 source planes were available to preprocessing.

## Separate contributions to the contrast

The terms below sum to the original B minus A difference before rounding. Intervals use 10,000 paired participant resamples within class. Each contrast is in percentage points.

| Sample | Total | Pooling component | Training component, including calibration |
| --- | ---: | ---: | ---: |
| Nested | −11.47 (−29.65 to +6.71) | −3.57 (−13.74 to +5.63) | −7.90 (−20.45 to +3.68) |
| Reused validation | −44.64 (−66.07 to −19.64) | −22.32 (−33.04 to −9.82) | −22.32 (−33.04 to −9.82) |

In the nested sample, moving from 9 to 64 at inference changed balanced accuracy by −9.31 points for A and +2.16 for B. The interaction was +11.47 points (−6.93 to +29.87). The corresponding validation changes were −37.5 and −7.14. No comparison establishes that discarding tissue is preferable. Changing the pooling rule can move the decision threshold relative to the score distribution.

With the original calibration, B evaluated on nine planes called **every person a control in both samples**. Fitting a new calibration for that pooling scheme using only the corresponding training records switched it to **all AD in both samples**. Both rules achieve 50% balanced accuracy. Recalibration divided the nested total equally between pooling and training, about −5.74 points each. Area weighting under A’s original rule gave nested 68.0%, falling to 63.6% after matched recalibration. These probes cannot select a winner.

## Why one interval endpoint differs slightly from P1

The original validation comparison and this calculation used different prespecified resampling seeds. The original interval was −64.29 to −19.64. The paired decisions and point estimate are identical. In these data, B lost one correct decision among seven AD and three among four controls with no gains. In the exact empirical bootstrap distribution, let X and Y be independent binomials with parameters (7, 1/7) and (4, 3/4). Then the difference is −50(X/7 + Y/4) points. Enumerating all 40 possibilities places cumulative probability 0.024932 at −66.07, just below 0.025. The exact empirical percentiles are −64.29 and −19.64. Both simulation results are retained. The discreteness illustrates how little information the four controls provide.
