# WHV-L1Q · Verifying the contribution of unscored records

This implements the [exploratory sensitivity analysis](center-availability.md). Read that specification first, including what was known when it was added. Use the same protected environment as for [L1](center-execution.md).

## Reproduce

After both L1 fit receipts, the original clinical summary and the fit comparison, run `python -Werror::RuntimeWarning -m cortex.study.availability_report STUDY_ROOT`. There is no training in this command. It verifies both copy checks, both L1 fits, participant membership, the original group assignments and the earlier P1 checkpoint. It replays P1 on the two designated BrainLat development groups. It does not apply P1 to its training group.

The protected file `center-availability/summary.json` gives three sets of measurements.

- **Stages.** The two classes retain separate failure counts. Pairs lost before imaging checks are removed first. The second count is the additional pairs lost during image processing.
- **Calibration.** For each subset used to calibrate the original classifiers, a separate calculation uses integer counts for the minimum nine-tenths target. It checks the number of available scores, the reason for a missing rule and the actual existence of a cutoff. A ceiling above 90% by itself cannot establish a usable rule.
- **Ranking.** Scores are compared only within the same source. For each missingness denominator, a direct count of wins and ties is checked against a rank-sum calculation. The low and high limits are checked by constructing scores in the required order without changing the observed ranks. Exact fractional arithmetic precedes output rounding. The three-group and two-group rows average sources equally. P1 has no three-group row. Both training repetitions are checked. An identical repeat is stored as a flag.

All measurements are conditional on the recorded labels and groups. Changing the denominator changes the question. Neither provisionally assigned extreme ranks nor possible thresholds are returned as individual results. A reference range obtained under assumed completions is separate from a sampling interval.

## Test with artificial records

From a fresh checkout run `python -m pytest tests/whole_volume/test_center_availability.py` and `PYTHONPATH=. python tests/whole_volume/availability_rehearsal.py`. The tests examine all 256 four-record patterns with values in three levels or missing. For patterns with at least one observed case and control, enumerate all completions on five levels, including the two extremes. Otherwise require rejection of the conditional estimate. Check every AD denominator from one through 281. Modified labels, enrollment, tie counts, calibration, availability and paired estimates must fail the checks.

The standalone exercise uses 281 artificial records with imposed failures. It substitutes the original fit loaders, upstream receipts and P1 reference. It computes L1 estimates with 10,000 resamples and compares the sensitivity results on two equal and two deliberately different tables of scores. It also replays each exercise against the existing file. These are reproducibility checks. Only actual MRI studies can inform performance.
