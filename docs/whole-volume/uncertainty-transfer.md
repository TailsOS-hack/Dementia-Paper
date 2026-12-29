# WHV-L6 · Does uncertainty transfer between centers?

**Exploratory analysis specified 29 December 2026 UTC.** The three-group intake and processing were in progress. Previous pilot results and source composition were known. No three-group classifier had been fitted. This study uses only the existing [L1 development allocation](center-training.md) and scores outside the fitting groups. The independent test groups, all earlier results, the original decisions and the local app remain unchanged. No new diagnostic claim or application policy follows.

## Question

Suppose a researcher trains on one source and estimates the range of scores compatible with each source label on a second. How often does the true source label remain among the possible answers for people at a third center? How many people receive a unique correct answer, a unique incorrect one, both labels or neither? Always returning both labels would have perfect inclusion and no usefulness as a classifier.

Use a [class-conditional split conformal rule](https://doi.org/10.1561/2200000101). Its usual inclusion statement requires exchangeability within each class between calibration and assessment after fixing the network. Different centers can violate that assumption. The [imaging literature](https://doi.org/10.1007/978-3-031-44336-7_20) gives reasons to expect this check to fail. [Selective classification](https://openreview.net/forum?id=N0M_4BkQ05i) can also make performance disparities worse. We test transport of the rule and attach no coverage guarantee to a new hospital.

## Fixed assessments

1. Use all six ordered assignments of Besga training, COB and CLB to training, calibration and assessment. The three participant groups within a row must be disjoint. Preserve all 281 eligible records including failed inputs. Each participant supplies two assessment outcomes, one per ordering of the **other** two groups. No one contributes two independent observations. A contributing group cannot establish the true scanner site on its own.
2. Use the L1 single-group fits of V, E, B, A and J. V is primary. E is the whole-volume reference, B versus A changes axial coverage, and J is a directional tissue control. These fits use a single group for training. They are different from the two-group fits evaluated in L1 and from the P1 E ensemble in the app. No training or tuning here. Use the [L1 scoring path](center-execution.md) for mean logits and the saved control output. Use a single larger-is-more-AD score per person before any L1 calibration. Require the original and repeat training receipts. Keep any disagreement visible.
3. Use a nominal 10% omission allowance for the true label among technically scored participants, separately for each class. Show 5% and 20% as sensitivity analyses. Fix these rules before calculating results. Do not select an allowance, method, center or training direction based on the outcome. Never change a technical failure to an empty prediction set.

## Rule for a new score

For each candidate label separately, take the raw score as the margin for AD and its negative as the margin for CN. Within the designated calibration group take the n accepted margins **with that label**. At least five are required by the original intake check. Do not impute missing margins. For a new margin x count r calibration values less than or equal to x. Include the candidate label exactly when

```text
(1 + r) / (1 + n) > alpha
```

Use integer cross-products. Count ties with x in r. Equivalently, let k be floor(alpha × (n + 1)). If k is zero, the label must always be included. Record this as a limitation of calibration size. Otherwise omit the label only if x is strictly below the kth smallest calibration margin. Check the two methods against each other. Evaluate both candidate labels without reading the assessed participant's diagnosis. Their membership defines four outcomes. Compare with the reference only after assigning the set. No singleton is a clinical recommendation.

## What to report

For each group ordering, model, allowance and reference class, keep the planned and scored counts, calibration count, rank, failures and the four outcomes. Use class-specific denominators. Never silently remove a missing denominator.

- The main measure is the **lowest inclusion of the true label** among the 12 group-order and reference-class combinations for V at 10%. Also report every ordering and the equally weighted mean of these rates. A set containing both labels includes the true label. An empty set does not.
- Report the fraction receiving one label, the fraction with exactly one correct label and the fraction with one wrong label, each over all eligible people. Retain failures, empty sets and two-label sets as unresolved. Report errors among singletons separately with their own denominator. A high conditional accuracy can accompany very few answers.
- For each assessment group also compare the two orderings of the training and calibration roles person by person. Count identical correct singleton answers, identical wrong singleton answers, opposing singleton answers and unresolved outcomes on either or both paths. Use the whole class denominator. Compare correct and incorrect answers that persist across the two orderings. This is an agreement check. It cannot create a new classifier.
- Report exact two-sided 95% binomial intervals for individual class proportions where defined, conditional on fixed training and calibration, with the limitations of small samples. A combined minimum has no such interval. Do not pool records across orderings or overstate precision. Keep small demographic subdivisions private.

## A finite reference for errors moving together

A common calibration sample makes inclusion errors dependent across an assessment batch. See the [empirical coverage distribution](https://doi.org/10.1016/j.spl.2024.110350). Use a diagnostic reference for the observed count of omitted true labels in each of the 12 primary rows. Fix the model, class and accepted sample sizes n and m. If the two sources were exchangeable for these scores and there were no ties, the n calibration positions would be uniformly distributed among the n + m sorted margins.

For k greater than zero, at least h omissions require at most k − 1 calibration positions in the first k + h − 1 ranks. Calculate this probability by counting subsets with integers. Cross-check by summing the exact masses for all possible positions of the kth calibration item. For h = 0 return one. If k = 0 require h = 0. At a tied boundary the actual strict rule can omit fewer records, so the tie-free reference is conservative for the upper tail. Expected tie-free inclusion is 1 − k/(n + 1). This reference conditions on counts and a fixed trained model, while varying which examples calibrate it. It asks a different question from a conditional binomial interval.

Report the smallest of the 12 V upper tails at 10%, multiplied by 12 and capped at one, alongside the separate rows. Do not search other models or allowances for a smaller tail. No independence between these rows is assumed. These are diagnostics of one restrictive hypothetical assignment. They cannot establish clinical transport or identify a cause of shift.

## Verification

Use artificial examples for tied scores, reversed order, small samples forcing a label, technical failures, complete ambiguity, conflicting singletons and empty sets. Enumerate every split of small ordered samples. Check tied ranks and the dependence between repeated evaluations. Verify the model receipts, sample identity and recorded input failures before and after the private run. A second calculation must reproduce the counts independently. No score, assessment identity, calibration sequence or selected threshold is exported. The [prior decision limits](operating-limits.md) and independent evaluation criteria stay in force.
