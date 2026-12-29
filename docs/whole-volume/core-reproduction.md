# Repeating the 363 core fits

The unit here is a fitted model on one prespecified split and seed. **Only 32 training participants** generated these fits. The same 11 historical validation participants are reused in separate analyses. Repeating the fits provides no new clinical observations. Neither additional transfer experiments nor subsequent comparisons among pairs of participants enter this count.

## Two reconstruction routes

- **[P1](protocol.md).** From source revision [7318220](https://github.com/TailsOS-hack/Dementia-Paper/tree/7318220f65bbc7cff2083bd29e4d3d19d3bf8916), repeated the original preparation, model training, selection, calibration and validation in a new environment on the same machine. Separately [checked the development files against the original release](release-reconstruction.md). The input rebuild used the authorized development subset only.
- **[P2](paired-training.md), [I1](structure-training.md) and [G1](age-training.md).** Refit the models from the previously prepared inputs in a separate source tree at [d14058a](https://github.com/TailsOS-hack/Dementia-Paper/tree/d14058af624ae1161cb3cedfd38cbc17745bdcaf). The fixed P1 tensors, paired training views and age reference stayed the same. This second exercise starts after preparation. Neither the acquired data nor the anatomical preprocessing was independently replicated for these fits.

Both runs used CPython 3.12.16, the [34 pinned packages](../../cortex/requirements-macos-py312.txt), an Apple M5 with 24 GiB of memory and the same backend for each arm. The four planar arms used MPS. The remaining models ran on CPU. All fits used seeds 101, 307 and 809 and 36 epochs per fit. The second source tree for the additional fits had no fitted P2, G1 or I1 models at initialization.

## What counts as a match?

Use the [protected reproduction commands](../../cortex/README.md). Check the [P1 receipt](../../cortex/study/reproduce.py) and then the [extended receipt](../../cortex/study/repeat_training.py) before the additional inventory. The original and replica locks must each match their own file hashes. Since training durations differ, the manifests can have different hashes. We account for time and the identifiers derived from it only after the original checks.

A [separate read-only inventory](../../cortex/study/fit_inventory.py) reconstructs the expected split and seed schedule using only the Python standard library. It requires a distinct file identity for every checkpoint across the two sets. It reads checkpoint bytes without loading the model, compares every pair directly, checks the manifest and record hashes, and compares all values in each training record except elapsed time. It checks the omitted and included training indices against the same fold assignment and requires all 36 numbered epochs and finite logits. This code supplements the individual experiment checks. It cannot authenticate who ran an experiment or establish independent replication by a different team.

```sh
python -m cortex.study.fit_inventory "$PRIVATE" "$P1_REPLICA" "$LATER_REPLICA"
```

`P1_REPLICA` and `LATER_REPLICA` denote the two distinct protected reproduction roots described above. The command prints counts only. Keep all data, individual outputs, training records and weights private.

## Results on 29 December 2026 UTC

| Study | Paired checkpoints | Epoch pairs | Fitting logits | Omitted logits | CPU fits | MPS fits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| P1 original | 90 | 3,240 | 2,304 | 576 | 30 | 60 |
| P2 nested and paired | 141 | 5,076 | 2,400 | 2,112 | 69 | 72 |
| I1 anatomical comparison | 66 | 2,376 | 1,344 | 768 | 66 | 0 |
| G1 age penalty | 66 | 2,376 | 1,344 | 768 | 66 | 0 |
| Total | 363 | 13,068 | 7,392 | 4,224 | 231 | 132 |

Columns count matching original and repeat entries once. Each fit saved 32 logits across the fitting and omitted portions of that split. These are repeated evaluations within the 32 training participants. A fit on all 32 has no omitted logit. The table excludes all predictions on the separate reused validation group.

- All 726 checkpoint files had distinct file identities. All 363 pairs had identical bytes, including the 66 G1 fits that completed the check. Every training history, set of logit values and stored membership assignment matched. The P1 control models, ensembles, candidate, and all 66 validation attribution archives matched. The P2, I1 and G1 calibration, prediction and normalized training records also agreed with the originals.
- The 34 installed package versions in the two environments matched exactly. Every Python file present under the archived Cortex sources matched its corresponding Git revision, 38 for P1 and 83 for the later fits. There was no selection between runs.
- Training repeatability requires the same computational setting. In a [separate single-image calculation](centering-results.md), the evaluation of one training point at its fitted threshold changed a decision. The [thread-count check](cutoff-band-results.md) also found small numerical differences under another setting. The successful reruns do not override either observation.
- Distinct participants, independently adjudicated reference labels, separate sites, independent software and hardware, and a prospective assessment of potential harm remain necessary for broader claims. No clinical release follows from a successful rerun.
