# WHV-L1 · second calculation of clinical comparisons

This is a calculation check for the [three-group development analysis](center-training.md). The population, frozen predictions, thresholds and planned comparisons stay fixed. The analytic code and the check run on the same computer. Passing this check does not provide independent clinical validation or blinded review.

## Verification path

After the [clinical comparison](center-execution.md), run the following command with the same private study directory. Use the original checked software environment.

```sh
umask 077
python -Werror::RuntimeWarning -m cortex.study.center_audit "$STUDY"
```

[The verifier](../../cortex/study/center_audit.py) checks the original receipt and loads the excluded-group predictions. The application ensemble is replayed on the two BrainLat groups only. Rejected scans remain in the planned populations. No score, label or prediction from an independent clinical test enters this check.

1. Reconstruct eligible folds from group complements. A calibration source must be inside the training population while excluded from the model that generated its prediction. Check that every expected seed appears and each failed scan has only the all-record age control.
2. Check the calibration objective at the recorded slope and intercept. For any feasible change in coefficients, convexity bounds the logistic loss below by its tangent. Add the exact change in the quadratic penalty. Minimizing that lower bound with the slope constrained to at least 0.01 gives an upper bound on possible objective improvement. Require a bound at most 0.000001 in summed loss units. This checks numerical optimization. It does not show that a fitted probability is clinically calibrated.
3. Sweep distinct predicted values from high to low, counting all ties at once. Verify both the sensitivity-constrained cutoff and the alternative maximizing balanced accuracy. Count a rejected case in the disease denominator even if it could never receive a positive prediction. A missing cutoff stays missing.
4. Rebuild the labels, counts, coverage, balanced accuracy and other reported outcomes for the three rules. Validate exact class intervals by substituting each endpoint into its corresponding binomial tail. Compute average precision by counting how many cases appear at or above each case score, including ties.
5. Reproduce the same within-class multinomial participant draws. Use sparse integer products for concordance and pair counts, including age differences of at most three years. A tie contributes one half. Recompute fixed-group averages, paired differences, missing draws and linearly interpolated percentile endpoints. Repeat the calculations for ages 60–85 when both classes remain at every center.
6. Check suppression for each subgroup field, the assessable levels, seed-specific rankings, the standard deviation across three seeds via pairwise differences and the decision to prioritize a candidate. This protects against publishing only a favorable secondary rule or dropping a center that lacks a primary decision.

The report and verification record stay in the private study directory. Verification fails on a changed source signature or a discrepancy. Inspect changes before proceeding. Do not retune from the comparison.

## Scope and limits

The two paths share source data, stored fits, generated logits, bootstrap specification and scalar probability precision. Checking internal consistency cannot detect an incorrect source diagnosis or prove generalization to another clinic. The [clinical reference review](clinical-reference.md) describes those uncertainties. The independent evaluation requirements in the [protocol](protocol.md) still apply.

The [synthetic tests](../../tests/whole_volume/test_center_audit.py) cover tied scores, sparse age overlap, infeasible cutoffs, constant outputs, calibration at the slope boundary, altered fold assignments, changed reports and disclosure errors. They include all 4,096 combinations of six calibration records with three score levels or failure. No participant images are needed for these tests.
