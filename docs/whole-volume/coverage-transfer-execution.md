# WHV-L19 · Running the scanner margin experiment

Use the [protocol](coverage-transfer.md) and verified [ON-Harmony](repeatability.md) materials. The research input and receipt directory must be outside the repository. Only the original acquisitions and separate masks can remain in private storage. The altered images never leave memory. These commands do not run an Alzheimer’s model.

```sh
python -B -Werror::RuntimeWarning -m cortex.study.coverage_transfer "$STUDY"
python -B -Werror::RuntimeWarning -m cortex.study.coverage_transfer_report "$STUDY"
python -B -Werror::RuntimeWarning -m cortex.study.coverage_transfer_check "$STUDY"
```

- [Image preparation](../../cortex/study/coverage_transfer.py) applies the prespecified first-run assignment, verifies the original ten channels and processes the three conditions. It generates noise in increasing index order along the altered axis followed by the other two axes in their original order. A restart verifies the completed conditions. It preserves every earlier failure.
- [Estimation](../../cortex/study/coverage_transfer_report.py) uses matched volunteers for the paired contrasts. It reports both acquisitions and distinct people. An unavailable endpoint is explicit. Every preparation that completed without a positive warning contributes to the residual count.
- [Independent measurements](../../cortex/study/coverage_transfer_check.py) reconstruct the sample, edits, intensity distributions, margin planes and tissue areas from the original scans and saved masks. The recheck reuses the original geometry preparation, applies it to the saved estimates and compares the original inputs. It does not run a second segmenter. It reconstructs participant resampling with integer multiplicities, recalculates the contrasts and interpolates the quantiles.

[Synthetic tests](../../tests/whole_volume/test_coverage_transfer.py) exercise oblique axes, physical scaling, threshold equality, noise, the minimal removal condition, missing labels, altered measurements and unequal observations per person.
