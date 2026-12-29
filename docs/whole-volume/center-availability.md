# WHV-L1Q · What can be learned when a scan cannot be scored?

**Exploratory sensitivity analysis, 29 December 2026 UTC.** Added during L1 preparation, after observing failed intake and coverage checks and their distribution across labels and groups. It was already clear that the sensitivity floor would be impossible in at least two rotations. L1 training and model assessments had not begun. This trigger was outcome-informed. It does not change the [original plan](center-training.md), software, exclusions, cutoffs or model priority. L1Q is separate from the [threshold feasibility calculation](operating-limits.md).

## Three reasons for no answer

1. A file-level problem can make it unsafe to process a record, including a possible repeated person. No comparison can resolve the identity of a person from an unreliable record. Retain the original study counts. Repeat the rank calculation in the subset passing intake so that possible duplicate records do not enter that sensitivity analysis.
2. The technical screen can reject a scan after loading. The boundary check compares labeled tissue area on the two faces of every acquisition dimension against 180 square millimeters. It cannot establish why a particular scan failed. Keep the original rejection, with no simulated anatomy or diagnosis.
3. Even a calibrated model can lack a cutoff that meets the minimum sensitivity in the full inner denominator. Report when the scoring coverage alone makes this impossible. An absent decision rule applies to the entire assessed group. Never count it as a negative test or calculate an accuracy for that policy. Keep the previously specified alternatives separate.

[STARD guidance on unresolved and missing results](https://doi.org/10.1136/bmjopen-2016-012799) motivates distinguishing the reasons. Requiring an answer as well as a correct label follows the conservative logic of [Schuetz and colleagues](https://doi.org/10.1136/bmj.e6717) for a different imaging task. Neither reference validates this MRI workflow.

## Denominators and comparisons

Use verified L1 development inputs and the two L1 repetitions only. Check every result for the original run against the sealed L1 report. Confirm the prior P1 research model on the two BrainLat groups only. Require both copy screens and all 281 planned records. Use the same labels, classes and exclusions. The separate MCI, historical validation, technical volunteers and external clinical groups are ineligible.

- For each center and recorded class, show counts at intake and after acquisition screening. Compute the highest possible fraction correct with all rejected records counted as failures. At each of the four training masks give the minimum number of correct AD results needed for 90% sensitivity, the maximum number with images, and the shortfall, if any. Check actual calibration availability separately for each method. Include the all-record age control as a check, never as a replacement.
- For each omitted group and L1 model, use the pre-sigmoid score. Compute AUROC among people with scores. The main sensitivity contrast is B minus A. Also report E minus B, V minus E, V minus R and V minus J. Report P1 and the all-record age control separately. Do not mix scores across centers. Average the three center estimates with equal weights. For P1 use only its two eligible groups.
- Use all planned records for the first set of bounds. Repeat using those that passed intake as the denominator, including every later failure. This second denominator differs from a complete-case analysis. It cannot rescue the original calibration target. Record which stage accounts for the unobserved pairs.

## What the bounds mean

For a group with P AD records and N controls, there are T = P × N cross-class pairs. Let O be the number where both scores exist. Let W be the number of observed AD scores higher than a control plus half the number of exact ties. The measured AUROC is W/O. If all absent scores could take arbitrary real values without changing existing scores, the smallest and largest possible full-record AUROCs are W/T and (W + T − O)/T. The interval has width 1 − O/T. This follows directly from the rank count. See also [Zeng, Adams and Bodenham](https://arxiv.org/abs/2403.15327) on rank statistics under arbitrary missingness. We do not use a hypothesis test.

Place every missing case above all observed scores and every missing control below them to attain the upper endpoint. Reverse these placements for the lower endpoint. For a difference in AUROC allow opposing placements for the two models. Thus subtract the other model’s upper endpoint from the first lower endpoint and vice versa. In a cross-center average place values separately within each group. Verify all endpoints by explicit ordering and direct comparison of observed scores. Use exact counts of doubled wins to keep ties exact. Check against independent rank calculations, exhaustive small examples and the original conditional estimates.

These are bounds for hypothetical completion of **fixed record-level scores**. They are neither confidence limits nor estimates of actual missing anatomy. The extreme orders could be implausible for correlated models. Real acquisition or retraining could change the observed scores. A duplicate, corrupted image or unresolved identity may have no meaningful underlying score. The calculation measures dependence of a claim on unobserved comparisons. It cannot estimate a population effect, certify a threshold or change which scans Cortex accepts.

Keep person-level evidence, small cross-tabulations, code-to-record links and detailed failure messages in protected storage. Report counts, bounds and checks only after aggregate review.
