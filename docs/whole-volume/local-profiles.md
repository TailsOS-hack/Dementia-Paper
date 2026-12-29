# WHV-L3 · can local 3D patterns improve on regional measurements?

**Additional exploratory development work, 29 December 2026 UTC.** We designed this comparison after the original pilot, its simulation studies, the BrainLat intake audit and the T2 rehearsal on artificial data. L1 preprocessing was underway. No L1 or T2 participant prediction or L3 participant feature informed the design. This is an internal dated specification. It has no status as a registered clinical study. Keep the main analyses, clinical evaluation protocol and Cortex model fixed.

## Why a separate test?

A hippocampal volume cannot describe how surrounding tissue and fluid are distributed. There are precedents for studying [medial temporal intensity](https://doi.org/10.1118/1.3171686) and [hippocampal texture](https://doi.org/10.1002/hbm.23091). Patients can have [different patterns of atrophy](https://doi.org/10.1371/journal.pone.0142756), and [texture reliability](https://doi.org/10.1002/jmri.26904) can depend on the site and method. The coarse grid here cannot resolve hippocampal subfields or cortical thickness. We test a different set of descriptors based on regional averages of local tissue proportions and signal contrast. Only secondary methodological comparisons follow. Do not infer a tissue mechanism or an individual atrophy diagnosis.

Use the exact [L1 allocation](center-training.md), intake failures, fitted-model comparison groups, subject-level assignment and [two copy checks](center-copies.md). No new image collection or enrollment, subject linkage, external test, historical validation, pretraining, volunteer label, MCI diagnosis or registry outcome. The released center code is a grouping variable. It cannot guarantee separation by institution or device.

## Compute a profile for each volume

Use a single verified 64³ tensor with the original intensity integration S, intracranial mass O and eight tissue fields. All tissue-bearing source planes enter before summarization. Some individual cells can contain mass above one after the oblique quadrature. Retain these values. Use mass ratios, double precision and zero for division by an empty cell. Do not clip a mass field to one. Use no global registration, coordinates, head orientation, age, scanner or source identifier as an input feature.

- Start with the same five signed quantities as in [J](structure-training.md), evaluated from the integrated tissue masses. Check these against the original volume fractions. The last term uses the inferior horn mass divided by its sum with hippocampal mass. Retain J's floor of 0.000001 of the total intracranial mass.
- Use four weighting fields. They are the full intracranial mask, hippocampus plus amygdala, cerebral cortex and cerebral white matter. Normalize each field to unit sum within the scan. All four totals must be positive under the original technical screen. A mismatch stops the calculation for review.
- Apply separable, normalized, isotropic Gaussian filters G with standard deviations 1.5 and 4 **grid cells** and radius four standard deviations. Use zero exterior values. The physical scale depends on the participant-specific grid. For each scale use the local denominator G(O). Average each quantity below with each of the four weights. Keep both scales and all combinations.
- The 32 spatial features summarize G(U)/G(O) for four choices of U. These are fluid (lateral ventricles, inferior horns and the separate CSF field combined), cerebral cortex, cerebral white matter and hippocampus plus amygdala. The fluid field does not include every anatomical fluid space. Each field enters once with no double counting.
- For 24 signal features let I = S/O and m = G(S)/G(O). Use m, the local variance G(O I²)/G(O) − m² and the squared difference (I − m)². Roundoff below zero in the variance is checked and corrected to zero. The input signal has already been clipped and normalized under the original protocol. These are measurements on an integrated grid. Segmentation boundaries, partial volume and acquisition can affect them.

Weighted averages avoid direct use of absolute position. Verify invariance to all 48 array axis permutations and reflections on non-symmetric artificial data. Also test shifts within the field, a direct nonseparable calculation, a constant normalized signal, missing fields and invalid inputs. An array symmetry test does not establish invariance to arbitrary rotations, reslicing or resegmentation.

## Four supervised fits in each of the seven L1 training sets

| Method | Inputs | Loss |
|---|---|---|
| Grid | Five directional terms | Weighted logistic |
| Shape | Grid plus 32 spatial summaries | Weighted logistic |
| Signal | Shape plus 24 intensity summaries | Weighted logistic |
| Pair | Same as Signal | Logistic and within-center ranking |

All fits use the [L1 age-overlap weights](center-training.md) and a training-only standardization. Subtract each unweighted training mean and divide by its population SD with minimum 0.0001. Transform each standardized value z to 2 tanh(z/2). Constrain slopes for the first five terms to be nonnegative. Fit the other slopes and a common intercept without sign constraints. The quadratic penalty is half the sum of squared coefficients multiplied by 2.5 for the first five, 16 for spatial terms, 12 for signal terms and 0.01 for the intercept. Each feature block therefore uses half its dimension as multiplier. Report all fits, including the final training on all three groups. Never measure its accuracy on those same participants.

For the first three methods sum binary logistic loss with the fixed person weights. For Pair use one half of that sum and one quarter of a weighted sum of log(1 + exp(−d)) over opposite-class pairs from the same training center. Here d is the AD logit minus the control logit. For an age difference a in years use the product of person weights times 0.05 + 0.95 exp(−a²/50). Rescale those pair weights within each center to the original sum of person weights at that center. Give the intercept no contribution to d. This emphasizes comparisons at close ages and removes a constant center offset from the ranking term. It cannot remove other confounding or ensure an appropriate threshold at a new center. Pair rows do not increase the number of participants. Report the effective number of people under the marginal pair weights.

Use a convex optimization with projected first-order and objective-gap checks as for [T2](transformer-execution.md). Verify Grid against the independent L1 optimizer on its exact grid terms. Check that explicit weighting of pairs agrees with individual contributions. Repeat the complete feature calculation and 28 fits in a separate source checkout. Preserve immutable digests before any performance comparison. No outcome-based selection or refit.

## Comparisons and limits

Keep the unchanged L1 reciprocal calibration, operating rules, equal-center weights, class denominators, failed predictions and 10,000 shared person draws within center and class. A calibrated decision without a valid cutoff remains unavailable. Show all raw rankings separately. Compare the same participants across models. The principal question is the difference in average **within-center balanced accuracy for Pair minus J** at the original sensitivity-constrained policy. Also show Pair minus V, Pair minus Signal, Signal minus Shape, Shape minus Grid and Grid minus J. Check the original J, V, E and R results. Keep the BrainLat-only average, each contributing group, the secondary balanced and zero-logit thresholds, ages 60–85 and age-matched ranks within three years. Show coverage, calibration, label collapse, and the L1 reporting limits for sex and scanner. Never count seeds, pairs, folds or image planes as additional observations.

Using the final full-group fits only, assess technical reproducibility on [ON-Harmony](repeatability.md) and [MR-ART](motion.md). Use the [L1 sampling and denominators](center-sensitivity.md). Compare the four models and J and V on identical visits. Report raw changes normalized by between-person variation, absolute score change, decision switches, failures and within-person uncertainty under resampling of participants. A constant output is not evidence of robust classification. These volunteers have no diagnostic endpoint in this study.

A lead for a fresh study requires paired lower 95% limits above zero against both J and V, no decrease in coverage, both predicted classes in every center and no larger estimated normalized movement than J on either the six-scanner or higher-motion comparison. Treat missing comparisons as failure to prioritize. Keep the original and more stringent class-specific performance and precision goals. Multiple exploratory approaches, reused participants and a small number of centers prevent confirmatory claims or replacement of a clinical test.

## Can a map sum exactly to a decision?

For each center-excluded Pair prediction, check the decomposition of the **raw logit** excluding its intercept. Write a feature as a sum of local quantities g with nonnegative weights w summing to one. For the first four directional terms use local tissue fractions with the original signs weighted by O. For the fifth use the horn proportion weighted by the combined horn and hippocampal mass, with the same denominator convention. Let f be the feature, u its training mean, s the scaling SD, b the fitted coefficient and a = b × 2 tanh((f − u)/(2s))/(f − u), with limit b/s when f = u.

1. The local map contributes a w (g − u) at each cell. This distributes the subtraction using the feature's own weights.
2. A second map contributes a (w g − u q), where q is O normalized to unit sum. This distributes the same subtraction over all intracranial tissue.
3. Verify both sums plus the intercept against the original logit. Also report the three signed block totals and their mean absolute magnitudes. Measure how much the two signed maps and their highest positive tenths agree using the existing support rule. Preserve insufficient support and zero maps. This test concerns the attribution of one fitted score. Neither map estimates anatomy affected by disease. The bounded, nonlinear head's logit decomposition differs from Grad-CAM.

Keep all inputs, model files, intermediate measurements, maps and individual output private. Publish only reviewed aggregate software checks and summaries. No application change or new decision threshold follows.
