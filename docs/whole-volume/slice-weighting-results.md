# Does attention improve on weighting each axial position by tissue area?

**Exploratory development result.** The two weighting rules made identical decisions on the original scans in both samples. Each called all 21 Alzheimer’s cases and eight of 11 controls positive in nested development. The difference in balanced accuracy was zero in every resample. This cannot establish equivalence. The pooling weight assigned to a plane does not measure a causal effect.

The point estimate for either rule was 11.5 percentage points above the uniform average on 32 people. The resampling range includes a loss. With simulated motion both rules correctly classified one of the 11 controls and none of the four previously reviewed controls. All 43 scans and their three variants received scores in all four arms. The same people contribute to multiple comparisons, and only 32 entered any training or calibration.

## Clean and degraded images

The [P5 design](slice-weighting.md) compares two ways to give all occupied positions a positive weight. M uses the fraction of intracranial tissue mass in each plane. O learns a bounded redistribution with the same encoder, retaining at least a quarter of every area weight. All 64 positions are encoded. B is the earlier uniform average. E is the 3D reference with additional estimated tissue inputs. Each assessment keeps three seeds together.

Nested development excludes eight people from fitting and calibration in each fold. The same four folds cover 32 people. The final models learned from those 32 and supplied a descriptive check on 11 previously reviewed participants. All scores and cutoffs remain research quantities. AD and CN columns report correct counts over eligible participants. All balanced accuracies (BA) are percentages and count failures as incorrect.

### Nested development

| Model | AD | CN | BA | AUROC | AP | Brier | Altered BA | Mean shift magnitude | Switches |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All 64 positions (B) | 20/21 | 1/11 | 52.2 | 0.472 | 0.641 | 0.228 | 52.2 | 0.0025 | 2.1% |
| Tissue area (M) | 21/21 | 3/11 | 63.6 | 0.654 | 0.762 | 0.220 | 60.6 | 0.0077 | 2.1% |
| Bounded attention (O) | 21/21 | 3/11 | 63.6 | 0.649 | 0.759 | 0.220 | 60.6 | 0.0082 | 2.1% |
| 3D and tissue (E) | 20/21 | 6/11 | 74.9 | 0.771 | 0.838 | 0.186 | 71.9 | 0.0261 | 2.1% |

| Contrast | Original BA difference | Newly correct | Newly wrong | Altered BA difference |
| --- | ---: | ---: | ---: | ---: |
| O minus M | +0.0 [+0.0, +0.0] | 0 | 0 | +0.0 [+0.0, +0.0] |
| M minus B | +11.5 [-6.7, +29.7] | 4 | 1 | +8.4 [-3.7, +20.6] |
| O minus B | +11.5 [-6.7, +29.7] | 4 | 1 | +8.4 [-3.7, +20.6] |
| O minus E | -11.3 [-27.3, +2.4] | 1 | 3 | -11.3 [-24.9, +1.7] |

### Reused validation

| Model | AD | CN | BA | AUROC | AP | Brier | Altered BA | Mean shift magnitude | Switches |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All 64 positions (B) | 6/7 | 0/4 | 42.9 | 0.393 | 0.621 | 0.234 | 42.9 | 0.0015 | 0.0% |
| Tissue area (M) | 7/7 | 2/4 | 75.0 | 0.964 | 0.982 | 0.223 | 66.7 | 0.0039 | 6.1% |
| Bounded attention (O) | 7/7 | 2/4 | 75.0 | 0.964 | 0.982 | 0.222 | 66.7 | 0.0040 | 6.1% |
| 3D and tissue (E) | 6/7 | 3/4 | 80.4 | 0.750 | 0.755 | 0.154 | 79.2 | 0.0329 | 15.2% |

| Contrast | Original BA difference | Newly correct | Newly wrong | Altered BA difference |
| --- | ---: | ---: | ---: | ---: |
| O minus M | +0.0 [+0.0, +0.0] | 0 | 0 | +0.0 [+0.0, +0.0] |
| M minus B | +32.1 [+7.1, +58.9] | 3 | 0 | +23.8 [+7.1, +46.4] |
| O minus B | +32.1 [+7.1, +58.9] | 3 | 0 | +23.8 [+7.1, +46.4] |
| O minus E | -5.4 [-30.4, +16.1] | 1 | 1 | -12.5 [-16.7, -4.2] |

AUROC measures ordering and AP denotes average precision. Brier is mean squared error. The final three columns of each model table summarize three separately processed alterations per participant, covering smooth intensity variation, reduced resolution and simulated motion. We calculate the absolute score difference and changes in call relative to the original scan before averaging. A repeated or nearly constant call can appear stable. Contrast units are percentage points. Brackets give 2.5th and 97.5th percentiles of 10,000 paired participant resamples within diagnosis, conditional on the fitted models. Those intervals cannot account for repeated analysis of the same study population.

## What the learned weights changed

| Sample | Model | Occupied | Effective | On nine | Moved | Minimum ratio | Mean absolute score change | Changed calls |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Nested | M | 45.0 | 33.9 | 24.10% | 0.000% | 1.0000 | 0.0000000 | 0/32 |
| Nested | O | 45.0 | 33.3 | 24.14% | 2.095% | 0.5094 | 0.0037589 | 0/32 |
| Reused | M | 45.1 | 34.8 | 24.00% | 0.000% | 1.0000 | 0.0000000 | 0/11 |
| Reused | O | 45.1 | 34.7 | 24.02% | 0.994% | 0.8348 | 0.0005027 | 0/11 |

Occupied counts nonempty planes. Effective is the reciprocal of the sum of squared weights. On nine is the total weight on the nine fixed positions in A. Moved is total variation distance from area weighting. We average these measures over seeds and people. Minimum ratio is the smallest observed weight divided by the area weight on that same occupied plane. The final two columns replace the weights at inference by tissue area shares and keep the trained parameters, calibration and cutoff fixed. M already uses these weights. The intervention does not retrain O. None of these weights measures local disease.

## Reading the results

Under the two retrained pooling rules the foreground supplies support information absent from the uniform encoder. Changing this signal, the weighting and the learned features together prevents attributing any improvement to one change. The principal O minus M contrast isolates a learned redistribution in this design. Training with attention changed the aggregate area weights only modestly and produced no gain in the primary estimate. Substituting area weights at inference changed no decision.

The reused sample gave an apparently high AUROC of 0.964 with only four controls. The learned model correctly identified two controls at its fixed threshold. At the altered motion condition it called every scan positive. The nested discrimination estimate for attention was also lower than the area-only estimate. The principal contrast fails the rule for priority in fresh testing regardless of the outstanding motion transfer experiment. The original model E and its decision policy in Cortex remain unchanged.

## Reproduction and uncertainty

We trained and sealed the 66 additional fits, then repeated them on the same machine in a separate checkout. Both runs start from the verified prepared data. All 66 pairs of checkpoint files matched byte for byte, with equal training histories, fold scores and decision rules after removing elapsed times and accounting for dependent record digests. This is conditional reproducibility within one environment.

The maximum error in reconstructing an original logit by weighted plane logits was 7.27e-08. Single-volume replay of stored scores differed by at most 4.41e-07, with zero changed decisions. The stored scores and cutoffs take precedence. The new arms had no prior score on the 11 reused scans.

After the results were known, a [separate calculation](../../cortex/study/weight_review.py) reconstructed the class counts, ranking metrics, Brier losses, paired changes and the 16 balanced accuracy intervals from the 688 score entries. It counted wins and ties directly, counted predictions at each case score for average precision and represented resamples as participant counts. It also checked the projection from three saved logits to individual replay scores for the two new models. No new model choice entered these checks.

The [finite calculation](../../cortex/study/paired_finite.py) counts all ordered resamples within each diagnosis, including repeated draws of the same person. For each participant take the difference in correct calls for the original input or the sum across the three alterations. Form the distribution of these totals in each class by repeated integer convolution. Combine classes with equal weight after dividing by their size and number of conditions. Discrete percentiles take the first effect reaching the requested cumulative probability. The original intervals use linear interpolation over a finite random sample and remain the reported estimates. All intervals refer to the same fitted scores.

| Sample | Contrast | Input | 10,000 draws | Full distribution |
| --- | --- | --- | ---: | ---: |
| Nested | O minus M | clean | +0.00 to +0.00 | +0.00 to +0.00 |
| Nested | O minus M | altered | +0.00 to +0.00 | +0.00 to +0.00 |
| Nested | M minus B | clean | -6.71 to +29.65 | -6.71 to +29.65 |
| Nested | M minus B | altered | -3.68 to +20.56 | -3.68 to +20.56 |
| Nested | O minus B | clean | -6.71 to +29.65 | -6.71 to +29.65 |
| Nested | O minus B | altered | -3.68 to +20.56 | -3.68 to +20.56 |
| Nested | O minus E | clean | -27.27 to +2.38 | -27.06 to +2.38 |
| Nested | O minus E | altered | -24.89 to +1.73 | -24.89 to +1.73 |
| Reused | O minus M | clean | +0.00 to +0.00 | +0.00 to +0.00 |
| Reused | O minus M | altered | +0.00 to +0.00 | +0.00 to +0.00 |
| Reused | M minus B | clean | +7.14 to +58.93 | +7.14 to +58.93 |
| Reused | M minus B | altered | +7.14 to +46.43 | +7.14 to +46.43 |
| Reused | O minus B | clean | +7.14 to +58.93 | +7.14 to +58.93 |
| Reused | O minus B | altered | +7.14 to +46.43 | +7.14 to +46.43 |
| Reused | O minus E | clean | -30.36 to +16.07 | -30.36 to +14.29 |
| Reused | O minus E | altered | -16.67 to -4.17 | -16.67 to -4.17 |

Comparing unrounded endpoints, the largest difference was 1.79 percentage points. Counting the resampling distribution exactly removes simulation noise. It cannot overcome the small, reused sample or establish population coverage.

The separate volunteer comparison requires the [motion analysis](motion.md). Its participants have no reference diagnoses for a classification comparison. Keep its results distinct from simulated changes to these development images.
