# WHV-L1 · checking challenges and repeated measurements

A recalculation using the same private observations and sealed rules. Defined during the first L1 training run. See [planned tests](center-sensitivity.md), [original execution](center-review.md) and [input checks](center-coverage.md). No additional scoring, choice of cutoff, change of group, clinical interpretation or independent validation follows.

## Four different denominators

| Analysis | What one person contributes | What the checker compares |
|---|---|---|
| Synthetic degradation | One original Besga training scan and three attempts to change the input | Original prediction against the omitted-group logits. Image failures against source receipts. Ranking, class counts, accuracy and paired change against the recorded study |
| Mild cognitive impairment (MCI) | One descriptive assessment from the frozen three-group fits | Score distribution, threshold availability, paired differences and agreement for eligible maps. Reject unexpected fields, including a binary endpoint |
| ON-Harmony | Average across the person's usable pairs on six scanners or across runs on one scanner | Scanner, run, repeated-person grouping, failures, drift and spread |
| MR-ART | One paired difference for each supported movement condition | Membership, pairing to the same person's reference scan, missing acquisition versus failed image, drift and spread |

Stress comparisons preserve the original views together in each class-specific sample. Any missing view removes the person's mean change over all three views. The full decision denominator still includes that participant. No missing decision is treated as a negative. Both MCI source groups stay separate in private records. A missing threshold precludes the associated fraction of positive classifications. A score or map may still be available.

On the two volunteer samples, the [checker](../../cortex/study/center_replay_check.py) constructs the groups again from each sequence, using one average per person. The change in raw output can also be divided by the spread of reference values between people. A constant reference or an unsupported baseline can make that ratio undefined. Report the support and the absolute change alongside any ratio. The recorded repeats cannot establish AD status. A small change can reflect an unresponsive model.

## Execution

After the original L1 analysis of a particular sample, run the corresponding command. The first line sets file permissions for this shell. Use the original environment and private study directory.

```sh
umask 077
python -Werror::RuntimeWarning -m cortex.study.center_replay_check "$STUDY" stress
python -Werror::RuntimeWarning -m cortex.study.center_replay_check "$STUDY" mci
python -Werror::RuntimeWarning -m cortex.study.center_replay_check "$STUDY" harmony
python -Werror::RuntimeWarning -m cortex.study.center_replay_check "$STUDY" motion
```

Each invocation verifies source linkage and checks the summaries and paired resampling intervals against the recorded predictions. The result is a verification receipt next to the private analysis files. Shared data, saved model outputs, software and design decisions limit independence. There is no replay of acquisition or segmentation through this path. Do not release individual inputs, prediction records, working metadata or local logs.

The [artificial exercise](../../tests/whole_volume/test_center_replay.py) uses different missingness patterns, fixed decisions, changed visits, unavailable cutoffs, constant output and incomplete scoring. It tests 10,000 repeats of the resampling scheme with invented inputs. Separate fixtures represent the exact number of designated scans and volunteers when checking source linkage. Their numerical outcomes have no medical meaning.

```sh
PYTHONPATH=. python -Werror::RuntimeWarning tests/whole_volume/test_center_replay.py
python -B -m pytest -p no:cacheprovider -q tests/whole_volume/test_center_replay.py
```
