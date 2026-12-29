# Reproducing the local profile comparison

Read [the fixed design](local-profiles.md), [approved development allocation](brainlat-development.md) and [L1 setup](center-execution.md). This exercise has no diagnostic use. It runs on a private study root with verified original files. Store every measurement and decision privately. Reproducing the data preparation also requires a compatible segmentation installation and source permissions. No checkpoint is distributed.

## Before evaluation

Verify both stages of the [copy screen](center-copies.md) and the L1 tensor roster. Preserve every unsuccessful record. The [profile extraction](../../cortex/study/local_profiles.py) requires no separate image alignment. The [fit](../../cortex/study/local_head.py) uses 5, 37 or 61 input summaries. The 61 entries are ordered by block and then filter width, quantity and anchor, with the five directional terms first. Computations use double precision. The L1 predictor J uses original segmented volumes. Grid uses the corresponding integrated masses, so tiny rounding differences are possible. Compare Grid with a new fit of the reference optimizer using its exact input values.

For the ranking term, build the list of within-group AD and control pairs only inside the training partition. Accumulate derivatives by person and check against a separate derivative from the explicit matrix of pairwise feature differences. Require agreement in loss and gradient below 0.00000001. Use [the tangent lower bound](transformer-execution.md) with the original penalty in every coordinate. Stop if the estimated objective gap reaches 0.00000001 or the largest projected gradient reaches 0.0001.

[Seal all 28 fits](../../cortex/study/local_training.py), checks of training membership, held-out raw values and calibration rules. Recompute all profiles and training in a second checkout from the same original tensors on the same machine. Compare every estimate. The repeated fitting action does not require another round of MRI segmentation. Keep the original receipt outside the training directory and verify its digest before subsequent comparisons.

## After sealing

The [clinical report](../../cortex/study/local_report.py) requires the original L1 analysis. Compute identical draws within center and class and require equality with J, V, E and R on the same complete and age-restricted populations. Recompute pair rankings and classification counts from the held-out scores. Recalculate every local contribution directly from the corresponding tensor. Check that either version of the map reproduces the excluded score including its intercept. Assess rank and positive support only within the original occupancy mask above 0.1. Use the [locked sign, tie and support rules](../../cortex/study/attribution.py). Zero and insufficient-support maps stay in the counts.

The [technical report](../../cortex/study/local_technical.py) waits for the original L1 comparisons. Each acquisition has one identity in the original order. Verify the previous analysis from its records. Reproduce the full V output and check that all six methods give the same availability for each visit. J and Grid use the integrated fractions on these technical images. For each contrast, the original paired evaluator receives the first method in its minuend slot and the second in its subtrahend slot. Verify that summaries for the same method agree in every pairing and the original V result is unchanged. Restore the actual method names in each output. Never choose a motion level or subset of sessions by performance.

## Local commands

Use two source checkouts from the same revision. Set `STUDY` to the absolute private root outside both checkouts. Confirm the printed digest independently. Preserve the locked results on a restart.

```sh
umask 077
python -Werror::RuntimeWarning -m cortex.study.local_training "$STUDY"
test ! -e "$STUDY/local-training-selection.sha256" &&
  install -m 400 "$STUDY/local-training/lock.sha256" "$STUDY/local-training-selection.sha256"

# In the separate source archive
python -Werror::RuntimeWarning -m cortex.study.local_training "$STUDY" --repeat

# In the original checkout after the corresponding L1 reports
python -Werror::RuntimeWarning -m cortex.study.local_report "$STUDY"
python -Werror::RuntimeWarning -m cortex.study.local_technical "$STUDY" harmony
python -Werror::RuntimeWarning -m cortex.study.local_technical "$STUDY" motion
python -Werror::RuntimeWarning -m cortex.study.local_technical "$STUDY" combine
```

Report failures and uncertainty alongside each metric. This comparison cannot demonstrate generalization to an independent population and cannot replace the clinical evaluation protocol.
