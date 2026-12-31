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
