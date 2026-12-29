# Reproducing the D2 scan comparison

Use only authorized private storage, the approved pinned Dallas release and the locked P1 and Q1 predictors under the [D2 specification](reacquisition.md). Keep the D1 directory and every earlier study unchanged. The existing inventories, release metadata and exclusion receipts are required. The programs do not accept new user uploads.

## Source intake

[Acquisition code](../../cortex/study/reacquisition_fetch.py) resolves the two structural runs in exactly the same visit. Only the second acquisition, its public pointer and MR metadata require transfer. The program validates data origin and integrity, checks the paired identities, then tests for identical files or pixels within run 2 or between run 2 and earlier acquisitions. Stop on any change or unexpected match.

```sh
umask 077
python -B -Werror::RuntimeWarning -m cortex.study.reacquisition_fetch "$STUDY"
```

In this release all ten pairs passed the source checks. Each pair belonged to a different participant. The 20 images accounted for 3,200 original planes. These are file checks only. A plausible orientation and a unique image do not establish that a quality check or prediction will succeed.

## Preparation and comparison

Use the same CPU environment as D1. [Pair processing](../../cortex/study/reacquisition_score.py) reads images independently of D1 scores. This step checks the quality monitor against an explicit standardized regression. For each accepted input it compares the three logits and score with a separate functional calculation. After intensity-based rigid registration it recomputes rank and positive overlap using explicit tied ranks and ordered indices. The comparison retains missing outcomes, including a map with insufficient positive support. No maps or registered images are written during this procedure.

```sh
umask 077
python -B -Werror::RuntimeWarning -m cortex.study.reacquisition_score "$STUDY"
```

An interrupted computation can resume with the same source, version and settings. Each completed pair has one measurement record. A mismatch in the stored image or model checks blocks aggregation. Test artificial cases without study data using `python -m pytest -q tests/whole_volume/test_reacquisition.py`. These checks cover pairing, source collisions, flat and tied maps, missing comparisons, rigid alignment and a quality monitor abstention.

## Linked result checks

Complete all 957 D1 first-run attempts and the [D1 verification](dallas.md) before the two reporting commands. Keep the ten reacquisitions separate. The [reporter](../../cortex/study/reacquisition_results.py) checks every first-run result against D1, including exclusion reasons, scores, estimated volumes by side, tissue fractions and readouts. Any mismatch stops the comparison. Timing is excluded.

```sh
umask 077
python -B -Werror::RuntimeWarning -m cortex.study.reacquisition_results "$STUDY"
python -B -Werror::RuntimeWarning -m cortex.study.reacquisition_check "$STUDY"
```

The [independent check](../../cortex/study/reacquisition_check.py) constructs the possible visit paths from the roster. It verifies the release tree, pointers, sidecars, source bytes, canonical pixels and paired receipts. It reconstructs the fitted score from the three logits, recomputes positive overlap from intersection counts and checks which fields are measurable. It uses occurrence counts for the bootstrap, explicit interpolation for percentile limits and binomial tail inversion for exact intervals. The check requires identical keys, counts and missing indicators and a difference below 10⁻¹⁰ for aggregate floating-point values. Differences in score reconstruction from rounded network outputs must be below 10⁻⁶.

Run the synthetic tests above for unavailable pairs, weak and tied maps, per-outcome denominators, altered comparisons and threshold ties. The paired summaries describe ten selected people. They cannot be used as a health assessment or as a rule for choosing between acquisitions.
