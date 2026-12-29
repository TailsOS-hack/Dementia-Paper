# WHV-L11 · reproducible resolution comparison

Consult the [experimental design](temporal-detail.md), [group assignments](center-training.md) and [checks of both label grids](center-space.md). This extension follows the original L1 fit and the additional protocols on this branch. The plan preceded the BrainLat classification reports. Implementation continued after their first calculation. The comparison is exploratory. These checks establish neither clinical eligibility nor permission to share images or derived measurements.

## Technical checks

- [temporal_cells.py](../../cortex/study/temporal_cells.py) forms two boxes from the verified 1 mm labels. They contain eight mutually exclusive fractions. Integer numerators range from 0 to 8 at 2 mm and 0 to 512 at 8 mm. Coarse inputs simply repeat each 8 mm fraction over its original block. This removes within-block detail without changing the amount of any compartment.
- [temporal_check.py](../../cortex/study/temporal_check.py) separately computes centroids from integer moments and the nearest even integer at a tie. It reconstructs the coordinates using direct indexing, then bins voxel counts at each resolution. Compare all cells, the number of clipped hippocampal voxels and padding. The offset convention places a reflected integer center half a fine voxel away from its counterpart on the unreflected side. Check it against the fixed box bounds.
- [temporal_input.py](../../cortex/study/temporal_input.py) first verifies the previous input, duplicate and anatomy records. Keep the original class denominators even if a scan cannot supply local fields. Store all arrays and receipts privately.
- [temporal_network.py](../../cortex/study/temporal_network.py) uses a common encoder for both fields and a single readout. It has 40,273 fitted parameters. The [trainer](../../cortex/study/temporal_train.py) uses fixed CPU random streams for order, offsets and channel dropout even when fitting on Metal. For each fit, record the starting parameter digest, stream digest, included rows, training history and final file digest.
- [temporal_lock.py](../../cortex/study/temporal_lock.py) uses only V members fitted without the given center when combining outputs. Every estimated cutoff also excludes the evaluation center. Keep both original V calibration and matching failure records. A local failure cannot be filled with V alone. Compare both complete sets of training files before performing the L11 evaluation.

## Private execution

Use the same authorized study location and versions as [the center comparison](center-execution.md). The example uses the Apple silicon GPU. A CPU rehearsal can use the CPU flag for both runs. Never change devices or replace files within a run. Extract once. The second training run uses the same checked inputs, a separate installation and a clean copy of the same source revision. Its calibration requires the second, separately fitted set of V models. Use an absolute path for STUDY.

```sh
umask 077
python -Werror::RuntimeWarning -m cortex.study.temporal_input "$STUDY"
python -Werror::RuntimeWarning -m cortex.study.temporal_train "$STUDY" --device mps
python -Werror::RuntimeWarning -m cortex.study.temporal_lock "$STUDY" seal
```

Verify the SHA-256 of the first lock file against its receipt. Store an independent copy of the receipt at the study root under `temporal-training-selection.sha256` without replacing an earlier copy. For the separate installation repeat the fitting and locking commands as follows.

```sh
python -Werror::RuntimeWarning -m cortex.study.temporal_train "$STUDY" --device mps --repeat
python -Werror::RuntimeWarning -m cortex.study.temporal_lock "$STUDY" repeat
```

Independently preserve `temporal-training-repeat-selection.sha256` in the same way. From the original checkout compare the two runs.

```sh
python -Werror::RuntimeWarning -m cortex.study.temporal_lock "$STUDY" compare
```

A synthetic rehearsal used no original subject data. The CPU tests include changes to side, cell, tissue support, participant identity, training logs, membership, calibration assignment and saved weights. On the local Mac, two epochs on invented tissue arrays reproduced the same Fine weights and history in two GPU runs. The two grids shared their initial parameters and random draws. These checks do not measure diagnostic accuracy.
