# WHV-U2 · Does a particular decision depend on one or two calibration records?

**Exploratory extension for the frozen Cortex E model.** This question follows the [nested deletion results](threshold-results.md). The original training, threshold, calibration, inference and all prior analyses stay fixed. Determine the effect of omitting up to two records from the actual 32-record cutoff calculation, before examining the outcome of this experiment. It concerns one specific fitted model. It does not establish a patient's risk, reliability at a new site, or a confidence interval.

## Question and denominator

The 32 development participants supplied out-of-fold scores for the final cutoff. Hold these scores, the deployed three-member network and an input scan fixed. Recalculate the positive-slope calibration and 90% training sensitivity rule with each of the 32 possible single and 496 possible pair omissions. The omitted people still contributed to other models and the final weights. No prediction for a calibration participant is used to measure an effect. Test the eleven previously examined validation predictions separately from the [nested analysis](threshold-audit.md). They are a small, reused sample. No new diagnoses are used and no comparison of accuracy is planned.

The focal count is the number of the eleven whose class changes under any omission of at most two records. Report separately what changes for one omission, for a pair and for their union, in each direction. Include the repeated decision denominator, near-threshold or tied estimates, and failures. Do not count omissions as independent observations. Do not select a new model from these results.

## Exact bounds

Let the increasing raw logits for the n positive calibration records be z(1) through z(n). For n remaining positive records the highest threshold meeting the sensitivity constraint is at rank r(n) = floor(n/10) + 1. Equality counts as positive. A strictly increasing recalibration preserves the order. Negative calibration records can affect the displayed score, but do not determine the rank.

After removing a positive count a, the new cutoff in the original coordinates lies between z(r(n−a)) and z(r(n−a)+a), inclusive. Both endpoints are attained by removing the highest or lowest a, respectively. For a particular raw logit x, let u count positive calibration logits no larger than x. If exactly j of the a removed records are from those u, the recomputed decision is positive if and only if u−j ≥ r(n−a). Among omissions of d records the number for this configuration is

    choose(u, j) × choose(n−u, a−j) × choose(32−n, d−a).

Sum over feasible a and j. Check the total against choose(32, d), including cases with ties. In our split n = 21. Omitting one record can only raise the cutoff. Omitting two can lower it because r(19) drops to two. This lets us test both directions without post hoc choices about any actual scan. The argument concerns empirical reclassification only. For a different question about limiting population error under independent sampling, see [Tong, Feng and Li](https://doi.org/10.1126/sciadv.aao1659).

## Verification and use

Verify the original roster, outputs, ordering, fitted coefficients, cutoff, and model identities. Check every calculated change against direct enumeration and refitting the calibration on retained records. Treat any nonconvergence or discrepancy as a failed check. Check synthetic cases exactly on and beside both endpoints. Keep the calibration records, raw logits and fitted bounds private.

Allow only a descriptive, separate decision-sensitivity check in the local application if verified. Display the smallest tested deletion size that permits any change. Keep the unmodified score, operating rule, member sensitivity and attribution. Check equality on unrounded raw scores. Mark numerical proximity explicitly. Never show a negative result as a claim of safety. If the bound or model identity cannot be verified, omit the check. This experiment cannot justify clinical use.
