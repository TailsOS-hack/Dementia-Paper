# WHV-L16 · Checking transfer, missing scores and map agreement

This procedure preserves the [original study assignment](group-risk.md). During training, the [release conflict review](release-integrity.md) found an incompatible group assignment in a separate source comparison. The names E and V below refer to the L1 retrained models. Neither is the predictor in the current local application. The comparison below must remain distinct from the subsequent quarantine and refit.

## Before comparison

Finish both [fitting and history checks](group-training.md). Use the first and second installations for the corresponding fits. After both training records have been checked, use the same CPU environment for all comparisons. Do not select a run by its results.

```sh
python -m cortex.study.group_lock "$STUDY"
python -m cortex.study.group_lock "$STUDY" --repeat
python -m cortex.study.group_report "$STUDY"
python -m cortex.study.group_audit "$STUDY"
```

[Model verification](../../cortex/study/group_lock.py) reopens only the local frozen weights, verifies all seven training subsets, and checks scaling against the actual eligible images. The original fixed models must reproduce their three logits for every out-of-group prediction. For each omitted group, both models calibrate on the other two groups, scoring each with the model fit on its counterpart. The final all-group model instead uses scores from all three omitted-group comparisons for calibration. No such result estimates performance of that final model on a new population.

## The minimum is recomputed inside every sample

The [comparison](../../cortex/study/group_report.py) first checks the retained binary decisions at raw zero. For each bootstrap draw it calculates six rates for each model separately. A shift in the group with the lowest rate is allowed. The contrast subtracts the two minima. Taking the minimum of six differences would answer a different question.

[Separate checks](../../cortex/study/group_audit.py) count the sampled indices in a second implementation, recover raw scores and calibrated cutoffs, compare paired intervals and verify the signed 3D fields numerically. The transferred classifiers use 16³ final features. Interpolation gives a display on the 64³ grid. Neither the final features nor the display establishes correspondence with clinical pathology.

## Acquisition changes

Run the following only when the earlier L1 technical studies and corresponding independent checks are complete.

```sh
python -m cortex.study.group_technical "$STUDY" harmony
python -m cortex.study.group_technical "$STUDY" motion
python -m cortex.study.group_technical "$STUDY" combine
```

The [paired experiment](../../cortex/study/group_technical.py) uses the same three-group final fits on each acquisition, without updating the parameters. For each of E and V, the two slots of the paired evaluator hold the fixed and adaptive fit of that architecture. Retain all rejected and unmatched acquisitions in the study flow. The original source labels do not enter these technical tests.

The primary stability checks concern the across-scanner contrast and the two motion conditions. For across-scanner pairs, normalize by the between-person standard deviation of mean raw outputs on available first acquisitions. For motion use the standard acquisitions as reference.

**Correction, 31 December 2026 UTC, after the scanner calculation.** A previous version incorrectly said that repeat acquisitions at a single scanner never had a reference. The [original implementation](../../cortex/study/center_technical.py) and [separate calculation](../../cortex/study/center_replay_check.py) both use the first run at that scanner for each contributing person. The numerator still uses all usable pairs, including pairs of later runs. If a contributor lacks the first run, or there is no positive reference spread between contributors, the normalized result is unavailable. The earlier example had one missing first run. This secondary comparison remains outside the three-part stability requirement. No code that fits, scores or assesses models changed. The synthetic tests check both [recalculation of the weakest rates](../../tests/whole_volume/test_group_report.py) and [the separate technical denominators](../../tests/whole_volume/test_group_technical.py).

No result in this analysis selects a replacement for Cortex, permits use in care or removes the need to verify source diagnoses.
