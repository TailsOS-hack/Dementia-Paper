# WHV-L1 · reproducible fitting and center comparisons

Read the [allocation](brainlat-development.md), [volume checks](brainlat-screen.md) and [training plan](center-training.md) first. A technical audit cannot clear a source for clinical evaluation. This study uses a secondary research release, historical training data and source-level labels.

## Inputs and read order

Use a new private study directory with the verified original P1 training inputs, locked P1 ensemble, historical technical-study receipts and the verified L1 release. Do not put any part of that directory under source control. Use the same [software environment](../../cortex/README.md) and original 1 mm anatomy estimator. Review the earlier, immutable method files in the branch history. The intake and audit commands in [image checks](brainlat-screen.md) run before these commands. The first 32 inputs are the **training subset only**. The remaining 249 come from the two qualifying centers. The program stops on roster or signature drift.

1. [center_sampling.py](../../cortex/study/center_sampling.py) represents the three sources as bits 1, 2, 4 in roster order. A training mask contains precisely the sources used for that fit. Every derived example uses that same assignment. Classes within centers are reweighted using only their own training records. Age contributes to the weights of V and J. The model never estimates or needs a person's age to process a new image.
2. [center_networks.py](../../cortex/study/center_networks.py) and [center_train.py](../../cortex/study/center_train.py) fit the seven masks for A, B, E and V. The two planar arms share a seeded augmentation stream. The two 3D arms share a separate stream. A 64³ tensor with four empty cells on each side is required. The eight tissue fields, their union and the intensity input transform together. For 3D training, average in fixed adjacent 2³ groups before augmentation. A CPU replay takes the full-resolution tensor and checks the final network. No interim performance determines when training stops.
3. [center_lock.py](../../cortex/study/center_lock.py) loads 84 neural checkpoints and recomputes 42 controls. It emits only excluded-person predictions. For a participant at center 1, masks 2 and 4 give inner predictions used elsewhere. Mask 6 gives the assessment prediction for this participant. Mask 6 calibrates on people from 2 scored by 4, and 4 scored by 2. Every person from 1 is absent from both steps. Training mask 7 has no accuracy estimate and contributes no prediction to its own calibration. Keep the receipt separately.
4. [center_statistics.py](../../cortex/study/center_statistics.py) resamples people within class and center. [center_report.py](../../cortex/study/center_report.py) rechecks the locked predictions and thresholds, then applies the historical P1 ensemble on the two BrainLat groups alone. The reported primary averages weight the three centers equally. Each class within a center has equal influence on balanced accuracy. Score-based outcomes condition on availability. Predictive values depend on the sampled case fraction.

## Example execution

Choose one device for both runs. On this Mac we used the MPS backend for the synthetic rehearsal. CPU evaluation and controlled resampling use a separate code path. A second source tree built from the same reviewed commit can use the same preprocessed data. Start its output directory empty. Neither the fitted weights nor the generated data products belong in a repository.

```sh
umask 077
python -Werror::RuntimeWarning -m cortex.study.center_train "$STUDY" --device mps
python -Werror::RuntimeWarning -m cortex.study.center_lock "$STUDY" seal
install -m 400 "$STUDY/center-training/lock.sha256" "$STUDY/center-training-selection.sha256"
python -Werror::RuntimeWarning -m cortex.study.center_report "$STUDY"
python -Werror::RuntimeWarning -m cortex.study.center_train "$STUDY" --device mps --repeat
python -Werror::RuntimeWarning -m cortex.study.center_lock "$STUDY" repeat
install -m 400 "$STUDY/center-training-repeat/lock.sha256" "$STUDY/center-training-repeat-selection.sha256"
python -Werror::RuntimeWarning -m cortex.study.center_lock "$STUDY" compare
```

Verify the receipts before allowing any downstream evaluation. Never overwrite an existing receipt. An independent custodian is needed for truly independent verification. Do not change the locked inputs, fit schedule, decision rules or code in a resumed run. Restart a new exploratory run if a change is needed. Compare separate file identities, parameter tensors, training histories, out-of-group logits, control fits, calibration and thresholds. Equal files on the same host cannot show reliability under a new acquisition protocol.

## Technical rehearsal

The development rehearsal used an isolated 36-person synthetic fixture including three failed scans, one epoch per fit and a temporary simulated roster. The entire seven-mask loop yielded 84 fits, 42 controls, three excluded-group outputs per participant and four calibration sets. A separate 281-person simulation used 10,000 within-class draws, missing scores and constant outputs. The fixture never shared a working directory, output or input with the real fits. It measures implementation behavior only.

One test exposed a runtime warning in an accelerated matrix product on small count tables. The ranking calculation now uses explicit products and sums. Synthetic tests reconstruct the weighted rankings by expanding repeated people individually, including age restrictions, ties, failures and bootstrap samples with no eligible pair. Warnings remain errors during testing. The historical P1 numerical audit is separate.
