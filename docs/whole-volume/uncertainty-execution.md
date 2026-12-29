# Reproducing the L6 uncertainty assessment

Read the [research question and fixed rules](uncertainty-transfer.md) and the [L1 instructions](center-execution.md). This analysis is descriptive. It does not decide whether a new patient should receive an answer. It never installs a model or modifies a score.

## Inputs and outputs

Finish the two L1 runs and the original three-group report. Verify both model receipts, the two [copy checks](center-copies.md) and the repetition comparison. Use the original working directory and private study root. The first command verifies both L1 locks, model files and calibration records. It reads the saved logits produced for excluded people. The second calculation uses only the Python standard library and makes no inference calls.

```sh
umask 077
python -Werror::RuntimeWarning -m cortex.study.uncertainty_report "$STUDY"
python -Werror::RuntimeWarning -m cortex.study.uncertainty_audit "$STUDY"
```

- [Assessment](../../cortex/study/uncertainty_report.py) checks participant order, membership, group and class sizes, failures, repeat agreement and method identity. Only masks 1, 2 and 4 supply logits. There is no input from a fit that includes the calibration or assessment group. Neither the original 11 validation records nor any historical clinical test record is eligible.
- [Inclusion rule](../../cortex/study/uncertainty_sets.py) uses a sorted list of class margins, counts ties conservatively, cross-checks the integer rank cutoff and checks the exact upper tail by two counts of calibration positions. A technical failure remains separate from a score for which the set is empty. If nobody receives exactly one answer, conditional error is undefined. The twelve-row average is withheld when any of its constituent rates is undefined.
- [Independent calculation](../../cortex/study/uncertainty_audit.py) starts with the recorded logits. It reconstructs the three-member mean using explicit single-precision rounding. J has one double-precision output. It compares counts of strictly better scores instead of searching sorted arrays. For the primary tail diagnostic it uses the ratio of consecutive probabilities for the number of assessment items before the critical calibration rank. It normalizes the resulting weights by their exact sum. It also checks both ends of each defined class interval against the binomial distribution and matches assessment outcomes by row between orderings.
- Keep the two private JSON receipts under the uncertainty-transfer directory. Both runs must agree with their separate checks. A disagreement between training runs must be reported, even if all resulting counts agree. If aggregate results differ the second set of tables is retained. Do not replace the original result. No optimized cutoffs or individual prediction sets leave memory.

## Software checks

```sh
python -Werror::RuntimeWarning -m unittest discover -s tests/whole_volume -p 'test_uncertainty.py'
```

The [artificial tests](../../tests/whole_volume/test_uncertainty.py) exercise both possible training-repeat outcomes by supplying artificial logits where the verified checkpoints would be loaded. A simulated input with the planned class sizes produces 8,430 set assignments per run, including failures. These are 281 artificial records assessed twice for each of five methods and three allowances. The independent check reconstructs 180 class rows and 90 paired rows per run. It cannot establish clinical coverage.

In a separate preflight, for every sample size from 2 through 14 and every nonempty split size, enumerate all possible calibration subsets of ranks starting at zero. For each admissible critical rank from zero through the calibration size, compare the tail of observed omissions at every integer count from zero through the assessment size with the subset formula. Repeat with scores obtained by integer division of each rank by 2, by 3 and by the full sample size. Check equality with no ties and an upper bound with ties. The artificial preflight preceded the clinical comparison.
