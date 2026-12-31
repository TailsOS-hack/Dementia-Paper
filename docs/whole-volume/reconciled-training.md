# WHV-L17 · Repeating the training after the integrity review

**Implementation record, 31 December 2026 UTC.** The [amendment](release-integrity.md) governs interpretation. The first numerical comparison found additional matches. This procedure specifies the refit before revised model training or scoring. It requires the completed [independent review](release-comparison.md) and the original [fixed](center-training.md) and [adaptive](group-training.md) development fits.

## Retain the intended population

Use all 281 planned development records at their original positions. Never convert a label or add a replacement. The [eligibility code](../../cortex/study/quarantine.py) marks newly disputed inputs as unavailable and removes their tensors and extracted measurements from the revised view. It leaves the original records intact. Old failures retain their status. The verification step reads and hashes the original inventory for provenance. It does not pass a disputed image to a model. The separate [competing dementia check](competing-execution.md) uses the same review. No competing or integrity-only image can join the training set.

## Repeat all fits

Train seven sets of models, one for every nonempty combination of the three contributing groups. For each set use three original seeds and 36 epochs. Run all 84 original neural fits (A, B, E, V), all 42 adaptive fits (E and V) and seven regional controls (J). Repeat the full schedule in a second installation. This doubles the computations without increasing the sample size. Make no changes to the optimizer, transformations, weights, exposure schedule or model selection rules. Derive the adaptive updates again from the new training predictions. The app and its pilot weights are separate.

Use the same accelerator type and library versions as the original experiments. Put the two interpreter paths in `PY_FIRST` and `PY_REPEAT`. Run in a protected research directory with permission to use the data. The [trainer](../../cortex/study/reconciled_train.py) accepts earlier checkpoints only with the same data, exclusions, settings and programs. A partial run may repeat its training command. A completed run needs verification only.

```sh
"$PY_FIRST" -m cortex.study.reconciled_train "$STUDY"
"$PY_FIRST" -m cortex.study.reconciled_history "$STUDY" first
"$PY_REPEAT" -m cortex.study.reconciled_train "$STUDY" --repeat
"$PY_FIRST" -m cortex.study.reconciled_history "$STUDY" compare
```

## Check for unintended changes

1. The [second calculation](../../cortex/study/reconciled_history.py) counts repeated canonical image digests and traces every affected archive back to its own inventory. It compares all eligible and ineligible positions with the original record. It reconstructs model membership by group, checks the scaling factors on the selected training data and refits each regional model.
2. The first adaptive epoch must match the corresponding fixed fit. Reconstruct every later adaptive update from the stored training predictions using the scalar calculation from [L16](group-training.md).
3. When the training membership of a model is unchanged, its full history and every learned tensor must agree with the original experiment. In particular a new exclusion in an omitted group must not alter the fitting process.
4. Compare the two new runs at every fit. Require equal model states, effective weights, participant lists, histories, adaptive records and regional parameters. Elapsed time and file serialization are incidental. A mismatch blocks the revised assessment pending investigation.

The [synthetic training tests](../../tests/whole_volume/test_reconciled_training.py) include arbitrary data in a blocked slot, perturbation of the recorded membership, mismatch of an adaptive trajectory, invalid paths and a change to saved weights.
