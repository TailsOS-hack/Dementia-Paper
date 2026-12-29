# Additional model studies · checking the comparisons

**Added 29 December 2026 UTC**, during the first L1 training run. At this point the first [L3 profile fits](local-execution.md) and repeats had finished, the [T2](transformer-execution.md) feature replay was under way and the [L5](grid-execution.md) software had been exercised on artificial examples. No new fitting or evaluation rule is introduced. This is a check on reported numbers, separate from the planned repeat training and the [L1 verification](center-verification.md).

## What the second calculation can check

The [implementation](../../cortex/study/extension_audit.py) reads sealed predictions and model assignments. It reconstructs membership for each of the seven training combinations and each of the four calibration sets from the recorded source groups. A participant assigned to a held-out group must remain outside all relevant fitting and cutoff calculations. A failed input must remain in the planned analysis and cannot silently receive a prediction.

For each calibration, independently count cases, controls and missing inputs. Check the feasible cutoff, the alternative balanced rule and their ties by working through blocks of equal scores. Check the upper bound on excess calibration loss used for L1. A missing primary comparison remains missing even if the model ranks the available scans well. A sensitivity analysis that selects only usable scans cannot repair the missing primary rule.

Compare the stored class counts, exact class intervals, ranking pairs, age-restricted pairs, Brier loss and paired intervals. Reconstruct the 10,000 class-stratified replicates at the level of a person using the specified seeds and [L1 calculation checks](../../cortex/study/center_audit.py). Compare the observed values, valid draw counts, 2.5th and 97.5th percentiles and flags for a constant result. Keep overall and two-center summaries separate. Recompute each study's advancement criteria from the corresponding measurements.

- **L3.** Compare the two representations of each local score with its omitted-group logit. Check the 61 contributions in three blocks and the intercept, summaries of agreement, empty maps and the denominators for each available comparison. This rechecks recorded sums without regenerating voxelwise maps.
- **L5.** Match the anatomical and display grids to the same participant and use the same cutoff. Reconstruct the signed and absolute score changes, both directions of decision change, their denominators and the comparisons of these quantities.
- **T2.** Recount the three source-plane totals and field expansions and verify the geometric and numerical checks. Confirm the subsets with all raw or all calibrated outputs. A subset missing either class at one source is unavailable.

All three checks require the first L1 model receipt and verified clinical report, and the respective fit repetitions and analysis reports. Confirm the shared inputs before running the following commands with the original research environment. Each action writes a separate private verification receipt in the results directory of the corresponding study.

```sh
umask 077
python -Werror::RuntimeWarning -m cortex.study.extension_audit "$STUDY" L3
python -Werror::RuntimeWarning -m cortex.study.extension_audit "$STUDY" L5
python -Werror::RuntimeWarning -m cortex.study.extension_audit "$STUDY" T2
```

For [artificial tests](../../tests/whole_volume/test_extension_audit.py) use the following commands at the repository root. They simulate unavailable predictions, score ties, age subsets, a calibration failure and a changed source assignment. Rehearsal counts depend on which invented subsets remain computable and need not match the later data.

```sh
python -B -m pytest -p no:cacheprovider -q tests/whole_volume/test_extension_audit.py
PYTHONPATH=. python -Werror::RuntimeWarning tests/whole_volume/test_extension_audit.py
```

The checks share the same software environment, observations and reference labels. They cannot establish independent recruitment, clinical validity, model transportability or patient benefit. Keep inputs, individual measurements, trained weights and detailed receipts private.
