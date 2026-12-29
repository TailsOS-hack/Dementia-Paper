# WHV-L1 · checking the slice and 3D map calculations

These are additional implementation checks on the [plane study](center-planes.md) and the [explanation study](center-sensitivity.md), added during the first L1 neural training run. No thresholds, cohorts, contrasts, stored observations or training choices change. The second calculation runs on the same computer and is written as part of this project. It cannot substitute for outside replication. The separate [classification check](center-verification.md) is still required.

## What passes a check?

**An original plane has support** when its estimated tissue contributes to the model input. This is a geometric property. **An active plane** has summed absolute derivative of the calibrated AD score with respect to the normalized signal above 10⁻¹². This is a local mathematical test that holds the segmentation, normalization settings and grid fixed. A small gradient, for example near saturation, can occur even when a large change would affect classification. The original geometric checks and analytical comparisons still apply.

The [second calculation](../../cortex/study/center_trace_check.py) links each field to the held-out score and the recorded frame of reference, recovers the orientation from the two grids and checks conservation of derivative mass along the three axes. It reconstructs all 64 tables. These represent four models, four ways of choosing the axis and four samples including the pooled sample. A scan contributes once to a particular table. It checks the schedule for repeating the first-axis measurement with the earlier S1 code. It does not recalculate every voxel derivative on another software stack.

**Map agreement and prediction change** are separate measurements. The [map check](../../cortex/study/center_map_check.py) rebuilds the displayed score from the three locked outputs and tests the regional, global and local contributions against the stored raw output. It checks the logit decomposition, changes with a branch removed, presence of maps, mask fractions, derivatives, score discrepancies and available block edits. A directional contrast subtracts the average change in the randomized blocks from the change in highly ranked blocks. The absolute contrast subtracts the mean of the absolute changes. A zero signed mean can conceal large changes in both directions. The checker verifies identities and bounds using the retained values. It cannot recover individual control edits or the original spatial arrays from summary measurements.

The check rebuilds class-specific resampling weights, counts missing values and compares paired per-person changes before averaging. It checks 336 descriptive summaries and 736 performance summaries for whole and reduced models using 10,000 resamples. A group with a missing cutoff precludes a complete three-group estimate at that rule. Ranking and a calibrated score may still be available. Neither the fixed zero rule nor the alternative balanced rule supplies that missing answer. No heatmap identifies the cause of symptoms or confirms disease in a region.

## Reproduction

Use the original restricted directory after the [training seal](center-execution.md), plane analysis and map analysis. Each check writes a verification record beside its source summary. It stops on an inconsistent prior record. Preserve the study inputs and stage outputs.

```sh
umask 077
python -Werror::RuntimeWarning -m cortex.study.center_trace_check "$STUDY"
python -Werror::RuntimeWarning -m cortex.study.center_map_check "$STUDY"
```

A separate [artificial rehearsal](../../tests/whole_volume/test_center_influence.py) uses 303 simulated plane records and a different set of 281 invented map records. Run from the repository root in the research environment. The tests deliberately alter axes, unavailable decisions, component values, contribution checks, exclusion reasons and resampling intervals. The artificial counts do not describe a study cohort.

```sh
PYTHONPATH=. python -Werror::RuntimeWarning tests/whole_volume/test_center_influence.py
python -B -m pytest -p no:cacheprovider -q tests/whole_volume/test_center_influence.py
```

Keep sensitivity traces, maps, model files, case records, identifiers, checksums of individual data and local working directories private. Report failures alongside successful checks.
