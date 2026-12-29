# A failed numerical check and an exact test of the age-only order

**Post hoc verification for P3 and P4, 29 December 2026 UTC.** The [original verifier](ranking-verification.md) stopped on a difference in rank. We are preserving that failure. The original experiment files, the failed check and its identity-of-votes requirement are unchanged. The [separate calculation](../../cortex/study/age_rank_certificate.py) described here asks whether the age-only predictions in the original report have the mathematically correct ordering.

## What happened

A diagnostic comparison isolated one of 1,386 control fits. The original age-only calculation and the explicitly summed fit gave equal logits. The independent Newton calculation returned a difference of magnitude 2.22 × 10⁻¹⁶. This changed a tie into a strict ordering. This was a different fit from those with matrix multiplication warnings. The warning-producing fits used mask or background inputs. We found no further rank discrepancy in the diagnostic comparison.

A second diagnostic checked all 231 age-only rankings by integer arithmetic. All original age votes agreed, as did the explicitly summed fit. The independent Newton calculation disagreed once. We have retained the original scores, without replacing small gaps by ties. A tolerance around zero could conceal genuine ordering differences.

## Why the order is known

There is a single, training-centered age variable z and an intercept. Scale is positive, using one when training variation is absent. The binary logistic loss has a positive quadratic penalty on both coefficients. Thus it is strictly convex, and its minimum is unique. Write the slope as b and the intercept as c. At b = 0 and **any** c, the derivative with respect to b is

    sigmoid(c) × sum(z) − sum(z for AD) = −sum(z for AD).

The centered ages sum to zero. The last sum has the sign of the difference in mean age between training cases and controls. For any intercept the objective is strictly convex in b. Its minimizing slope is therefore positive when the mean case age is higher and negative when it is lower. If the means are identical the minimizing slope is exactly zero. This argument also holds with the penalty on the intercept.

Because the input uses whole years, compute the sign of the held-out logit difference using integers only. Let A and C denote the two training sets, with the two compared people excluded. The sign is that of

    (count(C) × sum(age in A) − count(A) × sum(age in C))
    × (held-out case age − held-out control age).

A zero product corresponds to a tie. With equal training means the common score before calibration is the intercept solving n × sigmoid(c) − count(A) + c/100 = 0. Check this root separately by bisection with 70 decimal digits of working precision. This intercept calculation checks the size of a numerical discrepancy. The integer calculation alone establishes the order. These identities are specific to this unweighted centered one-variable model with its penalty. They do not certify multivariate fits.

## Separate verification

- Require agreement of all 231 original and explicit age-only votes with their exact integer signs, including every tie. Reject a Newton rank difference unless the training means are exactly equal and the held-out ages differ. In that case check both Newton outputs against the separate intercept calculation and each other to below 10⁻¹⁰. These magnitude guards were chosen after seeing the discrepancy. They do not change a vote.
- Reproduce the single earlier discrepancy and report the age-only concordance with and without the raw Newton tie error. Apply the original bounds on all logit errors. For all five other controls, reuse the original strict verifier on each pair, retaining all matrix multiplication warnings. Stop on any additional inconsistency.
- Verify the training features against the original control inputs. Reuse the independent calculations of all model terms, votes, intervals, assignment counts and extremes. Verify the digests before and after. Retain the original reports unchanged. Store a separate aggregate receipt only on success.
- Test the integer expression on artificial grids, unequal class sizes, equal training means, identical held-out ages, an intercept-only solution and deliberate errors. Require rejection of even tiny changes in the original or explicit ordering. The [tests](../../tests/whole_volume/test_age_rank_certificate.py) use no study values.

After the original checks, use the same private environment and run

```sh
umask 077
python -Werror::RuntimeWarning -m cortex.study.age_rank_certificate "$STUDY"
```

The original strict check remains failed. Report both checks. This analysis covers ranking arithmetic on the original training participants. It cannot establish clinical performance, calibration or robustness at another center.
