# WHV-L18 · Score and inspect the paired models

Run these commands only after both [training runs and history checks](cortical-training.md) succeed. The [analysis plan](cortical-study.md) fixes the groups, estimands and uncertainty calculations. No subject outside the development roster enters this comparison.

```sh
"$FIRST_PYTHON" -Werror::RuntimeWarning -m cortex.study.cortical_lock "$STUDY"
"$SECOND_PYTHON" -Werror::RuntimeWarning -m cortex.study.cortical_lock "$STUDY" --repeat
"$FIRST_PYTHON" -Werror::RuntimeWarning -m cortex.study.cortical_report "$STUDY"
"$FIRST_PYTHON" -Werror::RuntimeWarning -m cortex.study.cortical_check "$STUDY"
```

The [score lock](../../cortex/study/cortical_lock.py) applies the entire spatial model at evaluation. It verifies the average of the added field to 0.0000001 and requires the explicit forward pass and pre-averaged computation to agree to 0.0001 logit units for each seed. The stored output is always from the explicit field. The two installations must reproduce these outputs and calibration records. All thresholds are fit inside the training sources. Infeasible rules remain unavailable.

The [paired comparison](../../cortex/study/cortical_report.py) computes the temporal effect for each source, then averages sources equally. The primary endpoint is the change in within-source AUROC. It also describes ranking in pairs within three years of age, Brier loss, raw-zero calls, failure-aware sensitivity, specificity, the weakest class rate across sources and the regional controls. Follow the [original definitions](center-training.md) including missingness. All intervals refer to these three sources and fitted networks.

The [recalculation](../../cortex/study/cortical_check.py) reopens the private arrays and weights, reproduces both sets of logits, checks each regional control using direct scalar arithmetic, verifies calibration, counts decisions and recomputes the paired bootstrap and point estimates. The neural forward pass shares the model implementation with scoring. These checks do not confer independent human or clinical validation. The [tests](../../tests/whole_volume/test_cortical_evaluation.py) include an unattainable threshold, an altered interval, failed records with fabricated scores, enrollment error and mismatched cortical measurements.

## Signed fields and reversals

```sh
"$FIRST_PYTHON" -Werror::RuntimeWarning -m cortex.study.cortical_fields "$STUDY"
"$SECOND_PYTHON" -Werror::RuntimeWarning -m cortex.study.cortical_field_check "$STUDY"
```

For every supported scan and both neural models, the [field analysis](../../cortex/study/cortical_fields.py) calculates signed Grad-CAM for the mean uncalibrated AD logit. It weights every channel of each final 16³ grid by the mean derivative over that channel. It adds the three seed contributions. The explanation has 4,096 spatial locations per map before interpolation. Neighboring locations can be strongly dependent. For display-grid support, interpolate to 64³ without corner alignment and divide positive mass in cells with any estimated intracranial occupancy by total positive mass. Missing positive mass is undefined. A signed cosine is also undefined if either map vanishes. Retain all negative contributions for this comparison.

For the reversal, flip the last physical axis of all model channels and the cortical field. Restore the map to the original orientation before measuring cosine on the 16³ grid. For ablation, replace the sixth standardized term by zero while keeping every other activation. Compare each decision at raw zero, the balanced threshold and the sensitivity-constrained threshold whenever defined. This is a calculation on derived fields. It cannot simulate a change to anatomy, a second acquisition or a new segmentation.

The [second implementation](../../cortex/study/cortical_field_check.py) reads the repeat weights and reconstructs the scores using the intercept, image features and each bounded regional term. It computes the derivative of the nonlinear readout in double precision. It checks every signed grid entry to 0.00000001 absolute plus 0.00003 relative error, independently interpolates the maps, then repeats the cosine, support and decision calculations. The [synthetic checks](../../tests/whole_volume/test_cortical_fields.py) compare the derivative with centered finite differences and exercise shifted fields, absent decisions and empty support.
