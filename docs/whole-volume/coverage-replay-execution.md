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
