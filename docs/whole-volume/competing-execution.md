# Reproducing the competing dementia challenge

Use the [fixed specification](competing-dementia.md), [PT010 restrictions](brainlat-development.md) and a protected, noncommercial research environment. The P1 E lock, the original PT010 tables, the completed image audit and the L1 development records and results must already exist. Do not use this procedure for an individual, for screening or for fitting a new classifier.

## Verify the image list before retrieval

[The roster](../../cortex/study/competing_release.py) keeps FTD separate from both binary classes. It cross-checks the original names, public session keys, two T1 aliases, acquisition fields and source digests. It will stop on a change in any pinned table or the release inventory. The metadata step is offline. Only `fetch` obtains new images and must only be used with permission. Never put the study directory or logs under version control.

```sh
python -m cortex.study.competing_release "$STUDY" metadata
python -m cortex.study.competing_release "$STUDY" fetch
python -m cortex.study.competing_release "$STUDY" verify
python -m cortex.study.competing_release "$STUDY" screen
```

No enclosing archive is retained. Only cleaned T1 images that pass alias checks are saved, with verification records. Text removal by itself does not guarantee anonymity. The canonical image check can detect a duplicate across simple reorientations. It cannot establish that different images come from different people. The workflow stops before image processing on a match to an earlier scan. Investigate such a match separately. Do not change the original sample or assign the record a different diagnosis.

## Process and verify locally

```sh
python -m cortex.study.competing_prepare "$STUDY" --prepare
python -m cortex.study.competing_prepare "$STUDY"
python -m cortex.study.competing_score "$STUDY"
python -m cortex.study.competing_check "$STUDY"
```

- [Volume preparation](../../cortex/study/competing_prepare.py) runs the same image and tissue checks as the development study, retaining technical failures and the support counts for all three axes. The second call rechecks stored inputs.
- [Prediction](../../cortex/study/competing_score.py) uses the three original weights and score transformation. It compares the explanation and ordinary forward paths for each supported input. It checks the previous AD and control counts separately in both groups.
- [Analysis](../../cortex/study/competing_statistics.py) compares available pairs and distinguishes missing results, below-cutoff scores and flagged records. It computes a record bootstrap and a convolution of the two binomial mass functions.
- [Recalculation](../../cortex/study/competing_check.py) reconstructs membership from the original center trees, checks duplicates and inputs, opens the locked state dictionaries in weights-only mode and repeats inference. It compares calibration in two precisions, enumerates score comparisons and independently forms the bootstrap distribution with integer coefficients. It cannot independently confirm clinical labels.

Keep the receipts, group tables and checks private until aggregate disclosure review. An interruption before the final audit receipt does not establish a verified outcome. [Intake tests](../../tests/whole_volume/test_competing_release.py) and [calculation tests](../../tests/whole_volume/test_competing_dementia.py) are entirely synthetic.
