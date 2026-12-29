# Independent verification for the age and transfer studies

**Verification plan, 29 December 2026 UTC.** This follows the original [G1](age-training.md) clinical comparisons and [T1](transfer.md) clean study, before scoring the Philadelphia or Hong Kong samples and before the three post-lock T1 challenges. We previously identified a [numerical tie](development-tables.md) in a G1 criterion. The verification adds no outcome, candidate or threshold. Preserve the original machine decision and also report any criterion affected by rounding.

## Procedure

The [arithmetic check](../../cortex/study/technical_recheck.py) imports the [clinical recalculation](../../cortex/study/clinical_check.py), NumPy and the standard library. It loads no estimator or image tensor. It checks existing results. It does not recompute the segmentations or infer independence from repeated calculations.

1. Finish both G1 age cohorts with the [CPU checks](cpu-runtime.md) and [anatomy capture](age-replay.md). Generate the original G1 summary and run the G1 verification.
2. After G1, perform the planned T1 age replay and the independent T1 stress processing. Check the original transfer report and then run the transfer verification. The second command requires the first receipt.

```sh
umask 077
python -Werror::RuntimeWarning -m cortex.study.technical_recheck "$STUDY" g1
python -Werror::RuntimeWarning -m cortex.study.technical_recheck "$STUDY" transfer
```

Retain the resulting recheck files in the two private results directories. Stop and investigate locally if validation fails. Do not release the affected findings until the discrepancy has been resolved.

## Recalculation

- Reconcile the secured score, sample and model receipts. Verify the actual first-tile checks and comparison cutoffs. Match the full 114 and 50 records against source inventories and age assignments. Preserve failures. Form the subset aged 40 and older in Philadelphia from those same records. Confirm the inclusion denominator of 53. This subset and the larger group are dependent.
- Reconstruct the original 10,000 paired resamples in batches of 139 by counting how often each observation enters. Count the samples with each tied value. Use twice the cumulative count, minus its group count and the sample size, for the centered doubled midrank. Verify the zero sum after weighting by multiplicities. Reconstruct rank correlations, score slopes per decade, changes in absolute correlation and mean score differences. Check the point estimates, endpoints, valid draw counts, score ranges, dispersions, fractions above the locked threshold and estimability where present. Undefined correlations stay undefined. Compare scalar estimates to absolute tolerance 10⁻¹⁰.
- For T1 verify the lock and the saved 1 mm field digests. Check that each replay follows the fixed sampling rule and matches the corresponding G1 scan, source, failure status and original E prediction. Check support and numerical errors. In the stress calculation require each of 129 changed records exactly once. Check the three perturbations against the P2 input index, confirm the clean and altered E comparisons, fold exclusions and transfer threshold selection. Reconstruct 688 model and condition positions including prior failures. No rejected scan acquires a score.
- Rebuild all primary research-priority criteria on the frozen data. Also use integer ratios for the accuracy criteria computed from counts of correct predictions and the respective class denominators. The averages across conditions use exact rational arithmetic. Neither calculation confers clinical approval.

## Rehearsal

The [unit tests](../../tests/whole_volume/test_technical_recheck.py) exercise ties, constant age, resampling degeneracies, altered intervals, duplicate inputs, changed maps and the decision at a floating-point tie. The [larger simulation](../../tests/whole_volume/technical_rehearsal.py) creates only temporary artificial files and has no argument accepting a real study directory. It tests both numerical pipelines with the planned counts and 10,000 resamples. It includes an artificial replay record, with no segmenter or training. The test also changes a saved entry and requires rejection.

```sh
python -Werror::RuntimeWarning -m unittest discover -s tests/whole_volume -p test_technical_recheck.py
PYTHONPATH=. python -Werror::RuntimeWarning tests/whole_volume/technical_rehearsal.py
```
