# WHV-L12 · replaying limited coverage

The [analysis specification](coverage-replay.md) applies. Only proceed with the original authorized P1 study directory, verified weights and image permissions, the pinned environment and the documented CPU segmentation model. Source inputs and output files remain private. The [runner](../../cortex/study/coverage_experiment.py) verifies the frozen study identity and selects the 32 training records. It has no disease inference step.

## Preparation

```sh
umask 077
python -B -Werror::RuntimeWarning -m cortex.study.coverage_experiment "$STUDY"
```

The program forms the 224 preparations sequentially, beginning with the unaltered image for each person. A [second implementation](../../cortex/study/coverage_control.py) rechecks direction, minimal depth, pixel identity, zero filling, masks and edge counts while both arrays are in memory. It uses a joint histogram for the two tissue fields. Only a digest of each changed volume and measurement receipts are saved. No copy of an MRI or mask is written. Counts, labels, input digests, source keys and plane positions can be sensitive. Do not export any of these files.

Repeat the same command after an interruption. A completed receipt is accepted only under the same protocol, source, environment, software and measurement checks. A changed clean result, unknown preparation error, invalid receipt or unresolved discrepancy requires investigation. The application does not perform these probes during normal use.

For synthetic checks without any study directory, use the repository's whole-volume test environment and run `python -m pytest -q tests/whole_volume/test_coverage_replay.py`. Cases include bilateral orientation, only one plane of estimated tissue, the exact contact threshold, constant borders, labels entering a padded margin and a changed receipt.

## Counting and rechecking preparations

Only after all 224 outcomes have been recorded, run both commands in the same study environment.

```sh
umask 077
python -B -Werror::RuntimeWarning -m cortex.study.coverage_summary "$STUDY"
python -B -Werror::RuntimeWarning -m cortex.study.coverage_recheck "$STUDY"
```

The [analysis program](../../cortex/study/coverage_summary.py) requires the complete file manifest, all clean equivalence checks and exactly one pair per person per axis. Each trial contributes its recorded outcome even when no tissue estimates exist. A missing tissue estimate leaves its overlap and border measurements unavailable. Each distribution has a separate denominator. Each paired trial counts once for each representation. Participant totals deduplicate the three axes.

The [independent recheck](../../cortex/study/coverage_recheck.py) reconstructs the original and changed pixels, reference-mask face contacts, paired outcomes, eligibility counts, retained label totals and measurement summaries. It locates the first variable plane from each direction again. Since repeat masks were discarded, it checks the new border rules against the two in-memory implementations’ recorded areas. It does not independently rerun segmentation. It draws 10,000 resamples of participants in batches and checks the empirical interval by interpolation on ordered integer counts. Keep the private summary and recheck with the other receipts. A missing or failed verification leaves the experiment incomplete.

Run `python -m pytest -q tests/whole_volume/test_coverage_summary.py` for artificial paired outcomes. Checks cover all four combinations of completion, missing masks, identical nominal losses, variable planes, corrupt histograms and records, signed differences and a seeded interval compared with exact binomial quantiles.
