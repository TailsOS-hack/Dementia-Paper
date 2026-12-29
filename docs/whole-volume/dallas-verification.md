# Verification of follow-up, biomarker and anatomical measurements

**D1 verification procedure, 29 December 2026 UTC.** Specified while MRI inference was in progress, before joining any model output to follow-up or reference measurements. The [Dallas protocol](dallas.md) and original study programs stay unchanged. This check uses the same scans and source measurements. Agreement tests computation on those inputs. It cannot establish diagnostic accuracy, resolve selection effects or verify the biological meaning of an automated segmentation.

## Inputs and order

Use Python 3.12 with the study packages and openpyxl 3.1.5. Run the [original MRI-only analysis](../../cortex/study/dallas_score.py), require its final receipt for all 957 acquisitions, and then run the [original summary](../../cortex/study/dallas_report.py) on the checked private release. Run the [second implementation](../../cortex/study/dallas_recheck.py) in its own process.

```sh
umask 077
python -Werror::RuntimeWarning -m cortex.study.dallas_score "$STUDY" "$STUDY/dallas-scores"
python -Werror::RuntimeWarning -m cortex.study.dallas_report "$STUDY" "$STUDY/dallas-scores"
python -Werror::RuntimeWarning -m cortex.study.dallas_recheck "$STUDY"
```

Both reports and the verification receipt remain private. Only the last command writes the verification receipt. It checks the original report hash, the original software, the pinned workbook and roster hashes, and every sealed MRI record. Any failure withholds the affected result for investigation. A repeated check requires identical verification metadata.

## What the second implementation checks

- Reconstruct the mapping by acquisition digest, participant and visit. Reopen the three provider workbooks. Read the selected columns by position after checking each header. Check agreement with the original structural and PET links, MRI age, elapsed time, sex and education. Keep MRI observations with failed processing. Never use biomarker values to change MRI eligibility or predictions.
- Recompute eligibility, covariates and six planned comparisons. Use QR factorization and explicit leave-one-person-out fits. For each coefficient the sum of squared changes from the full estimate equals its HC3 variance. This follows from the change in coefficients on deleting row i, equal to minus the ith column of the least-squares left inverse times the residual divided by one minus leverage. Check both the standard errors and the stated Student intervals. See [HC3 and deletion](https://teachprep.svenotto.com/section06.html) and the [covariance estimator literature](https://doi.org/10.1016/0304-4076(85)90158-7). Recheck explained variance and partial ranks. Retain small, singular and constant comparisons without estimating a missing slope.
- Reconstruct follow-up sets by exact key intersection. Check denominators, retention, positive elapsed times, score changes and threshold crossings. Recalculate the change intervals using the counts of sampled participants in each bootstrap draw. For supplied exact rate limits check the endpoint probabilities against binomial tails.
- Check the five matched anatomical volume pairs in each wave, separately on both sides and after adding sides, retaining zeros. Distinguish [rank association and agreement](https://doi.org/10.1016/S0140-6736(86)90837-8). Recalculate [concordance](https://doi.org/10.2307/2532051), signed difference, limits of agreement, absolute relative error with a positive comparison volume, and side imbalance. For the baseline bilateral checks compute tied ranks from the counts of each resampled value in batches of 73. This reuses the specified draws to check the implementation. It does not provide another independent sample.
- Also check the original visit and entry summaries. Require counts to match exactly. For floating estimates use relative tolerance 10⁻⁹ or absolute tolerance 10⁻¹⁰, whichever is larger. Check the interval construction separately. A successful comparison cannot rule out a misunderstanding shared by both implementations.

## Synthetic checks

Run `python -Werror::RuntimeWarning -m unittest discover -s tests/whole_volume -p test_dallas_recheck.py` with openpyxl 3.1.5 present. The [artificial tests](../../tests/whole_volume/test_dallas_recheck.py) include shuffled record order, duplicate assignments, missing files, timing cutoffs, equivalent and altered results, ties, side reversal, unsupported regressions and an immutable receipt. To repeat the larger arithmetic exercise from the repository root, import `simulated`, `report` and `check` from that test module and apply the following lines.

```python
waves = simulated((464, 300, 193))
summary = report(waves, .535, 10000)
print(check.verify(waves, .535, summary))
```

The counts mimic the study. The generated ages, measurements and scores do not represent its participants.
