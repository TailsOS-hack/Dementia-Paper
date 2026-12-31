# WHV-L16 · Reproducing the adaptive training runs

Read the [fixed design](group-risk.md) and [original preparation and fitting steps](center-execution.md). Use the same protected offline study directory and original software versions. The original L1 training configuration, input index, completion receipt and selection digest must match. A training run never requires clinical test images.

## How to reproduce the fit

Use the original installation for the first two commands and the second installation on the same machine for the last two. The original training run used the local Metal device. A different accelerator may have different numerical behavior. This procedure checks the original device type and does not silently change it.

```sh
python -m cortex.study.group_train "$STUDY"
python -m cortex.study.group_history "$STUDY" first
python -m cortex.study.group_train "$STUDY" --repeat
python -m cortex.study.group_history "$STUDY" compare
```

Run only one fitting process at a time. Completed fits are reusable after their metadata and digests are checked. The checkpoint includes training exposure and logits, so even that record must remain private. If the original full-volume fit and the adaptive fit have different first epochs, investigate before proceeding. Never erase an unsuccessful run to select a more favorable seed.

## Independent checks

The [weighting functions](../../cortex/study/group_risk.py) calculate the loss for each contributing source and class. The [training program](../../cortex/study/group_train.py) saves the pre-update logits in original training order. The new weights apply at the next epoch.

The [separate calculation](../../cortex/study/group_history.py) recovers cell membership and probability mass, repeats all permutations, checks the count of correct pre-update calls, reconstructs logistic loss with scalar functions, and compares both the double-precision weight summaries and the exact single-precision weights used in optimization. It checks fitted scaling against the included training people and compares every saved state tensor across installations. A reproducible training history does not validate the classifier.

The [synthetic checks](../../tests/whole_volume/test_group_risk.py) include extremely unequal losses, loss decay, shuffled rows, incomplete groups, modified training records and full forward and backward passes for both model variants. A change confined to excluded people must leave the weights, exposure, loss histories and fitted tensors unchanged.
