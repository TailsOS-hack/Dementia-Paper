# WHV-T1 · Frozen brain-age features did not improve classification here

These are exploratory [transfer experiments](transfer.md) on the same people as P1. No new AD labels were acquired. We evaluated one particular transfer recipe, with bounding-box normalization in place of the source study's standard-space preprocessing. The source task, preprocessing, sample size and regularization all limit what can be inferred about the representation itself.

## What the model predicted

All models scored all 32 nested participants and all 11 historical validation participants. E is the original tissue-assisted 3D reference. K and K0 use identical logistic training procedures on a frozen age-pretrained or randomly initialized 3D encoder, respectively. L combines K features with the eight regional fractions. No validation outcomes entered fitting, calibration or cutoff selection for this extension. The samples and earlier results had already been examined.

| Sample | Model | AD correct | CN correct | Balanced accuracy | AUROC | Average precision | Brier loss | Positive predictive value | Negative predictive value |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Nested | E | 20/21 | 6/11 | 74.89% | .771 | .838 | .186 | .800 | .857 |
| Nested | K | 18/21 | 0/11 | 42.86% | .316 | .554 | .229 | .621 | .000 |
| Nested | K0 | 19/21 | 3/11 | 58.87% | .619 | .750 | .214 | .704 | .600 |
| Nested | L | 19/21 | 1/11 | 49.78% | .593 | .722 | .235 | .655 | .333 |
| Reused | E | 6/7 | 3/4 | 80.36% | .750 | .755 | .154 | .857 | .750 |
| Reused | K | 7/7 | 0/4 | 50.00% | .786 | .860 | .231 | .636 | Undefined |
| Reused | K0 | 5/7 | 2/4 | 60.71% | .679 | .780 | .205 | .714 | .500 |
| Reused | L | 6/7 | 3/4 | 80.36% | .750 | .755 | .198 | .857 | .750 |

Predictive values depend on the sampled class proportions. In the nested comparison, each person's outer fold was also excluded from calibration. Pooled ranking statistics therefore mix predictions from four different fitted systems. The final refits used fixed cutoffs of .5349 (E), .6490 (K), .5429 (K0) and .6179 (L). The K scores on the 11 reused scans had mean .65047 and standard deviation .00082. The model ranked many pairs correctly yet called **every scan AD**. A rank metric alone conceals this failure.

| Difference in balanced accuracy, percentage points | Nested, 32 people | Reused, 11 people |
|---|---:|---:|
| K minus K0, focal | −16.02 [−32.03, −2.16] | −10.71 [−37.50, +21.43] |
| K minus E | −32.03 [−48.05, −16.02] | −30.36 [−50.00, −3.57] |
| L minus K | +6.93 [0, +18.40] | +30.36 [+3.57, +50.00] |
| L minus E | −25.11 [−41.13, −9.09] | 0 [0, 0] |

These are percentile intervals from 10,000 paired resamples of participants within diagnosis. They condition on the fitted models and ignore variation from refitting and the dependencies induced by overlapping training sets. A zero-width empirical interval reflects identical observed calls and cannot establish equivalence. Multiple exploratory comparisons and the limited sample preclude confirmatory inference. The focal contrast and single-class behavior already preclude advancing K under the stated rule. The app retains E as a research demonstration.

## Coverage, support and age

- Every estimated brain-bearing source plane reached the input, including 4,582 of 4,582 during development and 1,580 of 1,580 during historical validation. The original examinations had 7,552 acquired planes in total. Relative tissue mass error stayed below 0.000000002. A plane can be represented without influencing a decision equally.
- Each transfer field derives from only 5 × 6 × 5 locations. The largest discrepancy between the autograd field and its analytic form was below 2 × 10⁻¹⁶. The recomputed scores agreed within 4 × 10⁻¹⁶. All corresponding decisions matched. This verifies arithmetic only.
- K had enough positive AD support for a top decile on all 11 reused scans despite its single-class decisions. L had insufficient positive AD support on all 11, even though its decisions matched E. On average only 0.64% of its in-mask field exceeded the positive threshold, and 88.1% of its unmasked positive mass lay outside the estimated foreground. A field can also change with the reference used for the same score, as shown for [E](centering-results.md).
- Nested Spearman correlations of K with age were +.345 among 21 AD cases and +.333 among 11 controls. For E the corresponding coefficients were +.228 and +.553. These small descriptive samples cannot establish age independence.

The original 129 acquisition perturbations and two separate technical cohorts are retained for challenge testing. Their results cannot reverse the clean failure or be used to select another transfer network.

## Computational replication

A separate installation on the same Apple silicon machine used an exported copy of commit `19a7140e0a488c002152194d487e9b35104d2d9d`. All 108 files under the Cortex source tree matched the recorded Git objects. Starting from the same upstream data and segmentation outputs, both extraction runs produced byte-identical features and metadata on 43 of 43 examinations. The complete 33-fit manifest, fitted thresholds, individual score records and clean summary matched byte for byte. This tests computational repeatability on one machine. It adds no independent participants and does not assess the segmentation pipeline on another platform.
