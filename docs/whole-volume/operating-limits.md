# WHV-L4 · Could any cutoff meet both class targets?

**Exploratory check, 29 December 2026 UTC.** We specified this while preparing the three-center data, before fitting or scoring the new development groups. Earlier results showed that an acceptable ranking can coexist with a cutoff that predicts only one class. This diagnostic asks which failures a change of threshold could possibly correct on the recorded people. It never chooses, reports or applies a new threshold. No further fitting, exclusion, adjustment, endpoint change or access to a clinical test set is permitted by this analysis.

## Which comparisons count?

Use the same development groups, failures, exclusions and denominators from [L1](center-training.md), [T2](transformer-study.md) and [L3](local-profiles.md). Require their completed clinical reports and receipts. Do not use the final refits on the groups used for training. Exclude MCI, synthetic stress, historical validation and volunteer studies. Use one recorded out-of-group value per person and method. Include negative controls and the age-only rule over all recorded ages. Keep the primary locked result alongside this diagnostic. No measurement in this exercise changes a lead, the calibration rule or the app.

The focal comparison concerns the original deployed research ensemble E (P1). It has a single fitted scale and a single operating point. Apply the analysis across the two BrainLat centers simultaneously. Its own Besga training group is ineligible. Also report both centers separately. In the other experiments a different model and calibration exclude each group. Give separate results at each omitted group only. A common raw cutoff across these different functions would have no clear meaning.

## Three successive limits

1. For each group and diagnosis, divide the number with scores by the number of eligible records including failures. The lowest such fraction is the largest possible value of the worst class rate even with a perfect ordering of available cases. This is a coverage limit.
2. Holding all scores fixed, find the highest possible minimum of sensitivity and specificity across the groups, allowing all cutoffs on the same scale. For a shared rule this uses one cutoff for all groups. This is an empirical limit on the same people, **not** a prediction of accuracy, a proposed threshold or an estimate of generalization. A strictly increasing transform of a score preserves every comparison. Repeated or flat values can restrict the decisions. Keep ties together. Higher values favor AD. Rejection or absence of a score never counts as a correct classification.
3. Evaluate the original clinical-study cutoff, counting missing scores as errors. If no cutoff was established, preserve the missing decision. At an available operating point the shortfall from one in the worst class rate equals the sum of the shortfall in coverage, the gap between the coverage and ordering limits, and the gap from the ordering limit to the fixed result. These are arithmetic gaps. They cannot identify causes such as acquisition bias or overfitting.

Use the original **calibrated scores** for the decomposition. Repeat the limit calculation for raw logits. Check, and report separately, order reversals and distinct raw scores mapping to equal calibrated values. Never assume exact rank preservation after rounding. If calibration is unavailable there can still be a raw ranking. Tabulate whether any cutoff can reach the 85% class targets, and whether it could additionally meet the original exact 95% lower limit of 80% in each group and class. The latter is a count feasibility check only. A post hoc choice cannot validate an interval. The 90% sensitivity floor for the separate calibration procedure remains unchanged.

## Exact calculation

Consider a proposed minimum rate r. For each class with n people at a center, k = ceil(r n) correct classifications are needed. For the lower-limit check also require the smallest integer k for which the upper tail of a binomial with n trials and probability 4/5 at k is at most 1/40. If even perfect classification cannot attain this, report insufficient sample size. Use exact integer arithmetic and compare the required counts with the original beta-quantile interval implementation.

Available AD scores go in descending order. The kth score is an inclusive upper bound on the cutoff. Available control scores go in ascending order. The kth score is an exclusive lower bound. A shortage of scores in any class prevents success. Otherwise the **greatest lower bound must be strictly below the least upper bound** across all centers. Equality is insufficient because a score on the threshold is assigned to AD. A rate of zero is always feasible. Search only the finite union of fractions j/n for the original class sizes. Verify the exact result by direct enumeration of the ranked operating points, including both constant calls. Save rates, target feasibility, reasons and count checks only. Do not store an optimizing cutoff or per-person output.

For the original E comparison also compute the smaller of the two separate empirical limits. The difference between this quantity and the common limit describes the extra restriction of requiring a single threshold on these data. Distinguish lack of sample size, missing scores, overlap within one or more groups, and incompatibility across otherwise feasible groups. Never recommend a site-specific cutoff from the observed outcomes. See [Leeflang and colleagues](https://doi.org/10.1373/clinchem.2007.096032) on the optimism of choosing and assessing a cutoff in the same sample.

## Reproduction and limitations

Run the analysis only after the three clinical summaries, the paired L1 comparison of separate fits, and the T2 and L3 repeat checks. Use the same restricted root and environment. Verify the calculations against the denominators, classifications and model identities already recorded. Keep scores, fitted weights, source keys, linkage and all small cross-tabulations private. Only reviewed aggregate results can be shared.

The exercise describes finite samples selected for development. Cost of error, actual prevalence, scanner differences, clinical alternatives, independent held-out institutions and clinical impact require separate evaluation. Meeting a target mathematically in development cannot establish a useful rule in practice. Missing a target rules out a common threshold on these scores for this sample only.

## Software

The [calculation](../../cortex/study/operating_limits.py) compares the order-statistic solution to explicit counting. The [report](../../cortex/study/operating_report.py) verifies the group roster, score summaries, decisions and earlier reports. It separates the common-cutoff restriction for P1 from the within-center ordering loss. For a center with no available calibrated scores, that scale has zero coverage, its fixed decision is unavailable and the raw calculation remains separate.

```sh
umask 077
python -Werror::RuntimeWarning -m cortex.study.operating_report "$STUDY"
```
