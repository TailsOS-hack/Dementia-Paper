# Exact reuse of an intermediate anatomy estimate in two technical age comparisons

**Execution detail fixed on 29 December 2026 UTC, before the first Philadelphia or Hong Kong G1 assessment.** The [G1 question](age-training.md), [T1 challenge](transfer.md), input sources, model locks and analysis code are unchanged. Each age study reads the original image and the full 1 mm age-study input must agree exactly. Use a separate process per serial invocation.

## Shared calculation

G1 calculates the original CPU segmentation once per eligible technical image. The [replay wrapper](../../cortex/study/age_replay.py) stores the complete, uncompressed 1 mm label array privately. The key includes the input dtype convention, all three dimensions, 1 mm requirement and every byte in the scaled image. Integrity checks cover the model file, geometry, anatomy code, software versions, study code, audit, locks, G1 outputs, label arrays and receipts. No scores, images or fitted features are substituted across model families.

For the T1 age comparison read the original volume, verify its digest, recalculate the display frame and image and require the same input key. Reuse the exact saved segmentation only under these conditions. Order all segmentation inputs in each cohort by key. Recompute the first and every tenth thereafter on CPU, requiring byte-for-byte label equality, as well as the identical atlas dictionary and method. This rule samples without consulting age, predicted score, study outcomes or image quality. Always rerun a segmentation rejection and require the same failure. Preserve the original pre-segmentation failures separately.

For every valid field, rerun label projection into the original physical geometry, coverage and quality checks, feature construction and the original E comparator. Recheck prior acceptance, score to within 0.000001 and exact decision parity. Construct and score the transfer input separately. Check the number and identities of all replay receipts on restart. A cache mismatch stops the run. Withhold that analysis and investigate any discrepancy before replaying without reuse in a separate directory. An unexpected software failure cannot count as a rejected MRI.

## Scope

The raw audit covers 114 Philadelphia and 50 Hong Kong MRI records. Neither cohort supplies a binary clinical reference. The Basel age reference, all training images and all historical patient data are outside this reuse step. The T1 stress experiment still requires fresh segmentation on every one of the 129 changed volumes. No research application path uses this wrapper.

```sh
umask 077
python -m cortex.study.age_replay "$STUDY" capture temple hongkong
python -m cortex.study.norm_report "$STUDY" report
python -m cortex.study.age_replay "$STUDY" replay temple hongkong --weights "$ENCODER"
```

The saved fields are sensitive derivatives. Keep them off the repository with restricted permissions. A replay confirms consistency of the shared step. It cannot independently validate the anatomical labels or establish repeatability outside the audited software and host. The two age analyses share the same people and anatomical estimates.
