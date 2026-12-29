# Fewer switches under simulation came with more false positives

**WHV-P6 · clinical development comparison.** The [motion training plan](motion-training.md) asked whether a specific penalty could steady the score while preserving diagnostic information. R reduced movement relative to Q on simulated alterations. On clean scans R classified three more of the 11 controls as AD and correctly classified the same number of people with AD. It fails the rule for prioritization even if a subsequent volunteer study finds smaller changes on real motion scans.

P learned from one original MRI per person. Q also saw four altered versions. R added a penalty on within-person changes in logit. The classifier uses five measurements of tissue from a 3D neural segmentation. All 64 added training images passed independent processing. Q and R used all five inputs per training person. No P6 fit used any assessment view. In each of four outer folds the assessed people contributed neither features, calibration data nor augmented images to their predictors. All 33 fits, scalings, predictions within the training procedure, calibrations and thresholds matched exactly in a second source checkout. On those 33 fits, a separate active-set optimization agreed within 0.00000008 per coefficient.

## Nested development comparison

Each of 32 people received one prediction per condition and model from a fit excluding their fold. The class counts were 21 AD and 11 controls. Every model retained full coverage and both predicted classes under every condition. The tables give percentages for class rates and balanced accuracy, followed by AUROC, average precision, Brier loss and sample score spread on the 0–1 scale. The overall rankings combine different outer models and cutoffs. Results are exploratory and reuse prior development data.

| Model | Condition | Sensitivity | Specificity | Balanced | AUROC | AP | Brier | Score SD |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| P | Clean | 95.2% | 54.5% | 74.9% | 0.784 | 0.854 | 0.178 | 0.219 |
| P | Field | 90.5% | 54.5% | 72.5% | 0.775 | 0.851 | 0.181 | 0.218 |
| P | Resolution | 95.2% | 36.4% | 65.8% | 0.784 | 0.857 | 0.183 | 0.205 |
| P | Motion | 95.2% | 18.2% | 56.7% | 0.727 | 0.838 | 0.200 | 0.183 |
| Q | Clean | 90.5% | 63.6% | 77.1% | 0.788 | 0.854 | 0.179 | 0.225 |
| Q | Field | 90.5% | 63.6% | 77.1% | 0.775 | 0.845 | 0.182 | 0.224 |
| Q | Resolution | 95.2% | 36.4% | 65.8% | 0.762 | 0.840 | 0.182 | 0.211 |
| Q | Motion | 95.2% | 18.2% | 56.7% | 0.723 | 0.833 | 0.201 | 0.186 |
| R | Clean | 90.5% | 36.4% | 63.4% | 0.753 | 0.842 | 0.178 | 0.230 |
| R | Field | 90.5% | 36.4% | 63.4% | 0.762 | 0.855 | 0.179 | 0.231 |
| R | Resolution | 90.5% | 36.4% | 63.4% | 0.753 | 0.833 | 0.181 | 0.219 |
| R | Motion | 90.5% | 18.2% | 54.3% | 0.753 | 0.855 | 0.192 | 0.191 |

| Model | Threshold | Mean absolute change | Signed change | Switch rate | Altered balanced accuracy |
| --- | ---: | ---: | ---: | ---: | ---: |
| P | 0.44067–0.58094 | 0.03598 | +0.02378 | 7.3% | 65.0% |
| Q | 0.46614–0.58866 | 0.03699 | +0.02895 | 10.4% | 66.5% |
| R | 0.42105–0.52091 | 0.02705 | +0.02079 | 2.1% | 60.4% |

R had the same sensitivity as Q on clean scans. Specificity fell from 63.6% to 36.4%. The clean AUROC fell by 0.035, exceeding the prespecified allowable loss of 0.02. Mean absolute change declined by 0.00994, while mean balanced accuracy on altered scans fell by 6.13 percentage points. All three models had 18.2% specificity under simulated motion. The motion condition used for this assessment differs from the two training simulations. Field includes noise, resolution denotes smoothing and motion combines Fourier bands from translated and original images.

| Contrast | Measure | Difference | Paired 95% interval |
| --- | --- | ---: | ---: |
| R minus Q | Clean balanced accuracy | -13.64 pp | -27.27 pp to +0.00 pp |
| R minus Q | Altered balanced accuracy | -6.13 pp | -12.19 pp to -1.52 pp |
| R minus Q | Absolute change | -0.00994 | -0.01694 to -0.00395 |
| R minus Q | Signed change | -0.00816 | -0.01467 to -0.00282 |
| R minus Q | Switch rate | -8.33 pp | -16.67 pp to -2.08 pp |
| Q minus P | Clean balanced accuracy | +2.16 pp | -7.14 pp to +13.64 pp |
| Q minus P | Altered balanced accuracy | +1.52 pp | +0.00 pp to +4.55 pp |
| Q minus P | Absolute change | +0.00101 | -0.00234 to +0.00453 |
| Q minus P | Signed change | +0.00517 | +0.00318 to +0.00756 |
| Q minus P | Switch rate | +3.12 pp | +0.00 pp to +8.33 pp |
| R minus P | Clean balanced accuracy | -11.47 pp | -25.11 pp to +0.00 pp |
| R minus P | Altered balanced accuracy | -4.62 pp | -9.38 pp to +0.00 pp |
| R minus P | Absolute change | -0.00893 | -0.01527 to -0.00319 |
| R minus P | Signed change | -0.00299 | -0.00802 to +0.00124 |
| R minus P | Switch rate | -5.21 pp | -11.46 pp to +0.00 pp |

## Separate historical validation sample

Eleven people contributed one original and three assessment views each. These final refits used all 32 training people. The historical validation sample was previously examined in other comparisons. R did not switch labels across views. Its original classifications included an additional true positive and an additional false positive relative to Q. Both differences matter despite equal total accuracy. Do not pool the two groups.

| Model | Condition | Sensitivity | Specificity | Balanced | AUROC | AP | Brier | Score SD |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| P | Clean | 85.7% | 75.0% | 80.4% | 0.714 | 0.741 | 0.159 | 0.251 |
| P | Field | 85.7% | 75.0% | 80.4% | 0.714 | 0.741 | 0.156 | 0.250 |
| P | Resolution | 85.7% | 50.0% | 67.9% | 0.714 | 0.741 | 0.162 | 0.221 |
| P | Motion | 85.7% | 50.0% | 67.9% | 0.714 | 0.741 | 0.194 | 0.170 |
| Q | Clean | 85.7% | 75.0% | 80.4% | 0.714 | 0.741 | 0.156 | 0.256 |
| Q | Field | 85.7% | 75.0% | 80.4% | 0.714 | 0.741 | 0.154 | 0.256 |
| Q | Resolution | 85.7% | 50.0% | 67.9% | 0.714 | 0.741 | 0.158 | 0.230 |
| Q | Motion | 100.0% | 50.0% | 75.0% | 0.714 | 0.741 | 0.192 | 0.172 |
| R | Clean | 100.0% | 50.0% | 75.0% | 0.714 | 0.741 | 0.156 | 0.243 |
| R | Field | 100.0% | 50.0% | 75.0% | 0.714 | 0.741 | 0.155 | 0.245 |
| R | Resolution | 100.0% | 50.0% | 75.0% | 0.750 | 0.755 | 0.157 | 0.228 |
| R | Motion | 100.0% | 50.0% | 75.0% | 0.750 | 0.755 | 0.182 | 0.179 |

| Model | Threshold | Mean absolute change | Signed change | Switch rate | Altered balanced accuracy |
| --- | ---: | ---: | ---: | ---: | ---: |
| P | 0.54890 | 0.04277 | +0.02514 | 6.1% | 72.0% |
| Q | 0.54622 | 0.03912 | +0.02812 | 9.1% | 74.4% |
| R | 0.48606 | 0.02904 | +0.01990 | 0.0% | 75.0% |

| Contrast | Measure | Difference | Paired 95% interval |
| --- | --- | ---: | ---: |
| R minus Q | Clean balanced accuracy | -5.36 pp | -30.36 pp to +16.07 pp |
| R minus Q | Altered balanced accuracy | +0.60 pp | -8.33 pp to +14.29 pp |
| R minus Q | Absolute change | -0.01008 | -0.01549 to -0.00411 |
| R minus Q | Signed change | -0.00822 | -0.01336 to -0.00302 |
| R minus Q | Switch rate | -9.09 pp | -21.21 pp to +0.00 pp |
| Q minus P | Clean balanced accuracy | +0.00 pp | +0.00 pp to +0.00 pp |
| Q minus P | Altered balanced accuracy | +2.38 pp | +0.00 pp to +7.14 pp |
| Q minus P | Absolute change | -0.00365 | -0.00750 to +0.00058 |
| Q minus P | Signed change | +0.00298 | +0.00116 to +0.00443 |
| Q minus P | Switch rate | +3.03 pp | +0.00 pp to +9.09 pp |
| R minus P | Clean balanced accuracy | -5.36 pp | -30.36 pp to +16.07 pp |
| R minus P | Altered balanced accuracy | +2.98 pp | -8.33 pp to +21.43 pp |
| R minus P | Absolute change | -0.01373 | -0.02067 to -0.00591 |
| R minus P | Signed change | -0.00524 | -0.01062 to +0.00043 |
| R minus P | Switch rate | -6.06 pp | -18.18 pp to +0.00 pp |

Altered summaries average within person over all three conditions, each with equal weight. A switch means a different classification than on the original scan at the same cutoff. The paired 95% percentile intervals use 10,000 resamples of people within diagnosis. Percentage-point changes are marked pp. These intervals condition on the original fitted models and observed people. They do not represent uncertainty from new sites, further training or selecting a different approach.

## Dissecting the regional score

The table shows mean signed contribution followed by mean absolute contribution in parentheses, in uncalibrated logit units on unaltered inputs. Each of 516 decompositions across both samples, four conditions and three models recovered the original raw logit with the intercept within 0.000000000000001. Signed averages can hide substantial person-to-person variation. The last column is the ratio of inferior horn to the sum of inferior horn and hippocampal volume.

| Sample | Model | Hippocampus | Amygdala | Cortex | Lateral ventricle | Horn ratio |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Nested | P | -0.0014 (0.0376) | +0.0224 (0.5119) | +0.0249 (0.5247) | -0.0538 (0.0956) | -0.1064 (0.5197) |
| Nested | Q | -0.0070 (0.0308) | +0.0235 (0.5354) | -0.0032 (0.3604) | -0.0607 (0.1079) | -0.0926 (0.6306) |
| Nested | R | +0.0129 (0.1042) | +0.0030 (0.2469) | -0.0020 (0.1338) | -0.0641 (0.1552) | -0.0821 (0.6959) |
| Reused | P | +0.0000 (0.0000) | +0.0073 (0.4574) | -0.0612 (0.6065) | +0.0000 (0.0000) | -0.0355 (0.4916) |
| Reused | Q | +0.0000 (0.0000) | +0.0075 (0.4698) | -0.0437 (0.4330) | +0.0000 (0.0000) | -0.0433 (0.5993) |
| Reused | R | +0.0009 (0.0388) | +0.0039 (0.2441) | -0.0164 (0.1629) | +0.0016 (0.0427) | -0.0482 (0.6678) |

The largest average absolute term for R was the ratio. This dependence may reflect automated segmentation behavior. It cannot establish the location or cause of disease. The [planned P6 comparison](motion-training.md) on the [separate motion acquisitions](motion.md) uses a scale-adjusted measure of change. Its participants cannot establish diagnostic accuracy. No P6 variant enters Cortex or alters the independent clinical evaluation.
