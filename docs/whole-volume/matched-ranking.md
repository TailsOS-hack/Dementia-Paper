# WHV-P4 · How much does the choice of matched controls matter?

**Exploratory extension, 29 December 2026 UTC.** This specification follows the age gradient in [A1](aging-results.md), the [tissue findings](centering-results.md) and the initial performance results. The [P3](paired-ranking.md) training is in progress. Age, recorded codes and the number of possible assignments have been inspected. No pair results were used for this design. Record the code and analysis before fitting the additional models or summarizing any predictions for the matched sets. This study cannot promote a model, change a cutoff or supply an independent diagnostic test.

## Question

When cases and controls are close in age and share a recorded gender code, how often does the whole-volume 3D ensemble E rank the AD case higher? Does it improve on a simple regularized classifier using the same eight tissue fractions? A similar age distribution in two full groups need not imply that every pair has comparable age. Restricting the comparisons changes the target. See the [discussion of matched diagnostic designs](https://doi.org/10.1016/j.acra.2013.03.004). Variation among equally good matchings motivates a range calculation, related to [Morucci and Rudin](https://arxiv.org/abs/2009.02776). Here the quantity is descriptive concordance, without an intervention or causal estimand.

## Design before seeing pair scores

1. Use only the original 32 training records. Retain the source's two numeric categories with no interpretation of their labels. Allow a pair when the two people have different diagnoses, the same recorded code and a difference of at most five whole years in recorded age. Review the stricter two-year and exact-age subsets separately. Do not search for a different limit, use the historical validation data or match across sources.
2. This gives 48 distinct comparisons of 20 AD participants and 10 controls. For each comparison fit E three times with the two people excluded, leaving 20 AD and 10 CN for fitting. Use P3's pair identifier, three seeds, four CPU threads, 36 epochs and original E scaling, loss, augmentation and architecture. No held-out anatomy contributes to scaling. This adds 144 supplementary fits. Require complete training records, byte-verified weights, exact CPU replay and direct reconstruction of each held-out logit from its spatial and regional terms.
3. Score each pair with the mean of the three final logits. Give one point when the case ranks higher, half a point for an exact tie and zero otherwise. Fit the six P3 controls on the same 30 people. After P3 is sealed, replay its A and B networks for the included pairs. Include E with the spatial or regional term individually omitted at inference, holding the fitted weights fixed. An omitted term differs from a separately trained ablation. Check that age and age with recorded code always tie for exact matches.
4. Principal description is E minus the independently fitted regional logistic comparator across all 48 pairs, in percentage points. Also give each arm, E minus its regional term alone, B minus A, E minus A and E minus B. A positive value means greater concordance. Comparisons receiving more weight because some people have more available matches are addressed in the disjoint analysis below. There are no clinical probability, sensitivity, specificity, equivalence or fairness claims.
5. Use 10,000 participant resamples within class, seed 57044. Sample from the full training roster and cross case and control multiplicities on eligible pairs. Divide by the actual number of eligible comparisons with multiplicity. Count draws containing no eligible pair and leave them out of the percentile calculation. Use identical resamples across arms and cutoffs on age difference. Report 2.5th and 97.5th percentiles conditional on the fitted models. Model overlap and refitting uncertainty remain outside this calculation.

## Distinct people and assignment uncertainty

For each age limit, consider one-to-one matchings with no repeat participant. Maximize the number of matched pairs first. Among those largest matchings also consider the subset minimizing total absolute age difference. Use every assignment in each set. Report the mean across assignments and the smallest and largest attainable mean concordance for each arm and paired contrast. Optimize each contrast **on the same matches for both arms**. Subtracting independently optimized arm limits can yield an impossible contrast. These ranges characterize matching discretion and are separate from sampling intervals. They never identify which pairs to choose for a favorable result.

| Age difference | All eligible pairs | Largest disjoint set | Number of largest sets | Closest among largest | Minimum total years |
| --- | ---: | ---: | ---: | ---: | ---: |
| Up to 5 years | 48 | 10 | 237,600 | 24 | 9 |
| Up to 2 years | 26 | 9 | 480 | 8 | 2 |
| Exact | 11 | 7 | 8 | 8 | 0 |

Counts above come from the design metadata alone. For each case in order, either omit the case or pair it to one still available control. Cache the result for each combination of remaining cases and occupied controls. Sum counts and totals over tied optima. Take separate minima and maxima of the accumulated doubled votes, then scale once at the end. Test against direct enumeration on small synthetic graphs. The number of assignments does not increase the number of people. In different assignments, omitted pairs use different models whose training sets overlap.

## Reproduction

Use the original protected P1 environment. Run `python -m cortex.study.matched_ranking train "$PRIVATE"`. After all 1,386 P3 fits, the full P3 replay and the 144 P4 fits, run `python -m cortex.study.matched_ranking report "$PRIVATE"`. Preserve the private records. Do not publish the graph, training rosters, pair membership, covariate values, row-level outputs or fitted weights. Review only aggregates for disclosure.
