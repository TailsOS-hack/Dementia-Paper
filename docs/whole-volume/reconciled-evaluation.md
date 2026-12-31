# WHV-L17 · Assessing the revised models

**Development analysis, 31 December 2026 UTC.** Read the [source conflict amendment](release-integrity.md) and [revised training procedure](reconciled-training.md) first. This analysis is a response to a known data problem. It cannot produce an independent evaluation of clinical use. These procedures were written before training the revised models.

## Compare like with like

The 281 planned positions, source membership and class assignments stay fixed. Preserve the original results as a separate, provisional analysis. Exclude every disputed scan from numerical model inputs. A disputed or technically rejected input gets no score, threshold candidate, paired ranking or map. It stays in the denominator of each failure-aware sensitivity and specificity. Missing decisions earn no credit. No competing dementia, MCI or evaluation case is added.

First use the [omitted-group procedure](../../cortex/study/reconciled_lock.py) on each complete set of new fits. Each input can be scored only by models trained on other groups. Set the calibration on reciprocal held-out predictions among the training groups. Keep [the original rules](center-training.md) for achieving at least 90% sensitivity, the balanced rule and the raw zero boundary. A missing cutoff in a single contributing group precludes the corresponding three-group estimate. Check that each raw logit, fitted calibration and cutoff agrees between the two installations.

The [assessment](../../cortex/study/reconciled_report.py) gives each contributing group one third of the weight. Compare B with A, E with B, V with E, E and V separately with J, and each adaptive fit with its fixed counterpart. Record the lowest sensitivity or specificity across all six group and class combinations at raw zero, selecting that minimum anew in each replicate. Retain the original failure-aware measures, available-score AUROC, age-matched pair ordering and Brier score. Each metric has its own denominator.

Draw 10,000 paired record resamples within each contributing group and class. Use PCG64 seed 170031, order Besga, Bogotá and Santiago, controls before AD. Report linear percentile bounds at 2.5% and 97.5% with valid draw counts. This quantifies variability conditional on the observed source groups and fits. Repeated training runs do not contribute extra observations. For the change from the original data to the revised data, compare the audited aggregate point estimates only. These estimates are dependent. There is no test treating the two populations as independent.

The [verification program](../../cortex/study/reconciled_audit.py) loads both sets of networks, recalculates the regional score using scalar arithmetic and checks every out-of-group component. It checks the calibration optimum, tied cutoffs, availability, confusion tables, rank probabilities and intervals by separate routines. It also computes changes from the per-group reports.

## Check the 3D explanations

For the two fixed and two adaptive spatial models, examine the signed derivative field for the AD score from the model that omitted the source. Use the [same local intervention](center-execution.md) as in development. Test the blocks with highest average positive map values covering about 10% of estimated brain mass. Compare them with an equally sized set selected for low activation and four randomized sets. Match the estimated dominant tissue category and occupied volume when possible. Never substitute an arbitrary region for an unavailable positive map.

The [map analysis](../../cortex/study/reconciled_fields.py) smooths the input with a Gaussian of width 1.5 grid cells (standard deviation). Replace either the intensity channel alone or all ten channels within selected blocks. Record the drop in score after each replacement. The main contrast for each edit is the drop in the highlighted region minus the mean drop over the four random controls. Also inspect the low-activation contrast, absolute change and total amount of input changed. A large change may reflect unequal edit sizes. Neither a high activation nor an edit effect establishes disease location.

Average the available effects within each group, then weight the three means equally. Use the same record resampling method with seed 170039. A source with no matched edits makes the corresponding overall estimate unavailable. The [repeat calculation](../../cortex/study/reconciled_field_check.py) uses the second installation's weights, derives a signed field by the chain rule, independently expands the block masks and replays every replacement. It checks the effects, input changes and uncertainty. The native activation lattice has 16 positions per axis. The displayed 64³ grid is interpolated.

## Check actual acquisition changes

Use [the technical comparison](../../cortex/study/reconciled_technical.py) after the earlier [adaptive evaluations](group-evaluation.md) are verified. For ON-Harmony and MR-ART preserve the volunteer set, acquisitions, failures, stimulus pairs, resampling and drift measures. Compare the newly trained full-source and original full-source E, V and both adaptive models in matched pairs. Compare adaptive and fixed fits again within the revised analysis. The two training runs must agree for each scan. Reapply the earlier research criteria for considering a follow-up experiment. Volunteer stability cannot establish diagnostic validity.

## Run offline

Only after the two revised training runs have passed the comparison, with the preceding clinical development reports verified, run the following in order. The final three commands require the corresponding technical reports. All outputs, per-record evidence and checkpoints stay in protected storage.

```sh
python -m cortex.study.reconciled_lock "$STUDY"
python -m cortex.study.reconciled_lock "$STUDY" --repeat
python -m cortex.study.reconciled_report "$STUDY"
python -m cortex.study.reconciled_audit "$STUDY"
python -m cortex.study.reconciled_fields "$STUDY"
python -m cortex.study.reconciled_field_check "$STUDY"
python -m cortex.study.reconciled_technical "$STUDY" harmony
python -m cortex.study.reconciled_technical "$STUDY" motion
python -m cortex.study.reconciled_technical "$STUDY" combine
```

Synthetic checks cover [clinical comparisons](../../tests/whole_volume/test_reconciled_evaluation.py), [map effects](../../tests/whole_volume/test_reconciled_fields.py) and [technical pairs](../../tests/whole_volume/test_reconciled_technical.py). No evaluation result can change the installed model.
