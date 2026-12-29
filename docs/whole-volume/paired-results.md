# Paired training reduced average score movement but the effect varied by alteration

**Exploratory results for [WHV-P2](paired-training.md) and [WHV-I1](structure-training.md).** The comparison was motivated by results on these same people. No new clinical cohort, diagnosis or test participant entered it. The 32 training participants contributed one outer prediction apiece, with calibration and cutoff fitting confined to the other 24 in each fold. The 11 previously studied validation participants received the fixed final refits. Do not pool the groups. Only external clinical evaluation could establish whether a change improves performance in practice.

## What changed between models

- E is the original 3D spatial network plus eight tissue fractions. F used the same architecture and training schedule, with a paired input and a penalty for disagreement. Both used 36 epochs per fit and three seeds. The nested D versus E selection rule preferred E in each of the four outer training samples.
- I and J used five bounded anatomical terms with specified directions and the same paired objective as F. I added a learned spatial branch. J calculated its score from the five measurements alone. Both require a 3D segmentation network. Comparing I with J tests the additional spatial classifier. Comparing I with F changes multiple design choices.
- All 64 training variants and all 129 assessment variants passed preprocessing. Each variant used the full original field of view and a fresh segmentation. Every model scored all participants under all four conditions. All retained both predicted classes. One person with several acquisitions still supplies one unit of analysis.
- The [independent recalculation](development-tables.md) verified 48 condition tables and 50 paired estimates with their intervals across both studies, including repeated E and F entries. It checked class counts, coverage, predictive values, exact sensitivity and specificity intervals, AUROC, average precision, Brier loss, original thresholds, and participant and fold correspondence. Replaying E and F when evaluating I and J reproduced their summaries.

## Nested results in the 32 training participants

| Model | Sensitivity | Specificity | Balanced accuracy | AUROC | Brier loss | Cutoff range |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| E | 95.2% | 54.5% | 74.9% | 0.771 | 0.186 | 0.423–0.569 |
| F | 95.2% | 54.5% | 74.9% | 0.788 | 0.185 | 0.413–0.565 |
| I | 95.2% | 72.7% | 84.0% | 0.805 | 0.168 | 0.418–0.565 |
| J | 95.2% | 72.7% | 84.0% | 0.792 | 0.170 | 0.442–0.554 |

There were 21 AD and 11 control participants. The cutoff ranges describe the four outer folds. Ranking uses pooled held-out scores from different fits. Internal estimates remain uncertain given the small number of controls, shared training participants and design choices informed by earlier results.

| Model | Field and noise | Resolution loss | Simulated motion | Mean absolute change | Mean signed change | Class switches | Mean altered balanced accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| E | 0.00823 | 0.02552 | 0.04449 | 0.02608 | +0.01928 | 2.1% | 71.9% |
| F | 0.00645 | 0.01947 | 0.04840 | 0.02478 | +0.01913 | 2.1% | 71.9% |
| I | 0.00768 | 0.02674 | 0.05488 | 0.02976 | +0.02284 | 7.3% | 73.4% |
| J | 0.00810 | 0.02775 | 0.05554 | 0.03046 | +0.02298 | 7.3% | 73.4% |

The first three columns show mean absolute movement from the original score on a 0–1 scale. Each summary over alterations weights the three conditions equally within person. Positive signed changes mean higher scores in the AD direction. The simulated motion combines frequency bands from displaced and original images. It does not simulate a complete acquisition.

### F versus E

The primary F minus E difference in absolute movement was **−0.00131** (95% paired interval −0.00256 to −0.00015). The average improvement came from the first two conditions. Under simulated motion F moved more. Specificity fell to 36.4% and balanced accuracy to 65.8% for both models. Differences in balanced accuracy between F and E were zero for the original and altered data. Every paired decision agreed.

For the original images, the standard deviations of E and F scores were 0.208 and 0.206. Under simulated motion they fell to 0.178 and 0.176. The corresponding mean distances from 0.5 were 0.211 and 0.207 on original inputs and 0.214 and 0.216 with simulated motion. Segmentation changed too. Under simulated motion, mean intracranial fractions changed by −0.00942 for cerebrospinal fluid, +0.00811 for cortex and +0.00372 for white matter. These describe measurement changes in the same anatomy.

F met all six rules for a **new test** in the P2 plan. The absolute gain was small. A calibrated score can also become steadier through compression. The [measured-motion study](motion.md) asks a separate question about actual repeat scans. Neither test can establish diagnostic performance at another hospital.

### I versus J

I and J made the same decisions on all 32 originals and their 96 alterations. Their difference in clean balanced accuracy was zero in every resample. Agreement on a small sample cannot establish equivalence. I did not meet the criterion for prioritization over J. Its mean absolute score change was 0.00070 lower than J’s (interval 0.00010 to 0.00131 lower).

Both gained 9.09 percentage points in original balanced accuracy versus F (paired interval 0.00 to 22.73). That difference shrank to 1.52 points (−3.03 to 6.06) averaged over alterations and disappeared under simulated motion. Both were less stable than F. The additional absolute movement was 0.00499 (0.00120 to 0.00892) for I and 0.00569 (0.00156 to 0.00994) for J.

### A spatial map without a learned spatial classifier

In I the standard deviations across people of the calibrated spatial and summed measurement terms were 0.058 and 1.554 logit units. Removing only the spatial term after fitting changed scores by 0.0211 on average in absolute value (0.0162 to 0.0260). No original classification changed. The average sum of absolute score derivatives for normalized intensity was 0.0162 for I. J had zero direct intensity derivative with tissue channels held fixed. Either score can still depend strongly on image intensity through segmentation.

All 32 originals yielded a positive fixed AD field for both I and J. Positive support filled a tenth of eligible locations in 10 for I and none for J. A visible field can arise entirely from estimated tissue fractions. Neither map establishes a disease location. Two J classifications were sensitive to omission of an ensemble member. None changed for I.

## Previously examined validation group

On the 11 original scans all four models had 80.4% balanced accuracy and 0.750 AUROC. Final cutoffs were 0.53491 (E), 0.52494 (F), 0.51870 (I) and 0.51742 (J). Average absolute changes under alteration were 0.03295, 0.02915, 0.03192 and 0.03190, respectively. The F minus E difference was −0.00380 (−0.00606 to −0.00137). Mean altered balanced accuracies were 79.2%, 83.3%, 83.3% and 81.0%. Removing I’s spatial term moved scores by an average of 0.0246 without changing any original classification. I supported a positive tenth in all 11 original scans and J in none. The comparison did not select any method, cutoff, preprocessing or weight.

Intervals use 10,000 paired person-level percentile resamples stratified by diagnosis. They condition on the fitted models, data and sites. They do not include uncertainty from retraining or selection among exploratory comparisons. None of these results changes Cortex’s original research model E or authorizes clinical use.
