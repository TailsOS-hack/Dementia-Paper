# Cortex · whole-volume research

WHV-P1 is an independent local feasibility pilot under the [whole-volume amendment](../docs/whole-volume/protocol.md). It does not execute or relax the clinical Round 3 gates. The new experiment uses only the Besga historical development partition. The [ON-Harmony scanner substudy](../docs/whole-volume/repeatability.md) is a separate, unlabeled technical evaluation.

## Environment

Use an isolated Python 3.12 environment and install `cortex/requirements.txt`. From the repository root run `python -m unittest discover -s tests/whole_volume -v`. The synthetic checks need no study data or trained model. Never put raw images, personal records, access information, individual predictions, model files or execution logs in this checkout.

For segmentation, obtain the unmodified [QSMxT ONNX export](https://huggingface.co/qsmxt/qsm-onnx-weights/resolve/main/synthseg-2.0.onnx) of [SynthSeg](https://doi.org/10.1016/j.media.2023.102789) by Billot and colleagues and retain its Apache 2.0 notices. Place it in the ignored local `cortex/atlas/` folder. The expected SHA-256 is verified at runtime. The custom Python inference wrapper performs overlapping tiled CPU inference. The results are estimated anatomical labels. This repository update contains no third-party weights.

## Development experiment

The following workflow is for an authorized holder of the original Besga release and the frozen historical split only. `SOURCE` points to the private parent of the original Besga folder and historical slice index. The latter supplies identity, group and split only. No selected slice is used as a model input. `PRIVATE` is a secured local directory outside the checkout.

```sh
python -m cortex.study.prepare "$SOURCE" "$PRIVATE/development"
python -m cortex.study.cache "$PRIVATE/development" "$PRIVATE/tensors"
python -m cortex.study.fit "$PRIVATE/tensors" "$PRIVATE/run" --arms DE --device cpu
python -m cortex.study.fit "$PRIVATE/tensors" "$PRIVATE/run" --arms ABCN --device auto
python -m cortex.study.freeze "$PRIVATE/tensors" "$PRIVATE/run"
python -m cortex.study.evaluate "$PRIVATE/tensors" "$PRIVATE/run" "$PRIVATE/report"
```

The fit command can resume a completed fold after interruption. Do not edit an in-progress method or substitute a different release. Keep a fresh directory for reproductions. A locked run refuses further training. The lock records the code, data index, weights, calibration and selection. Separately preserve the lock digest before validation. The model alone is insufficient to reproduce a run.

## Implementation decisions

- Require one original 1 mm axial volume per Besga participant, consistent source groups and membership in the original 32/11 development split. Skip the historical test split before opening any volumes. Reject duplicate pixel content.
- Preserve the source geometry for prediction. On aligned axes, integrate intersecting voxel slabs by exact overlap. Oblique scans use eight volume-weighted subcells per original voxel. Verify all masked voxel bounds, total intracranial mass and brain-plane counts. A separate 1 mm canonical grid supplies labels and display. No diagnostic label is required for an upload.
- Normalize raw intensity with the scan's estimated ventricular fluid and white matter medians. Use a brain-centred 64 × 64 × 64 cube at 3.25 mm or coarser spacing when needed for a four-cell margin. This is lossy volume reduction. The native-depth control has no axial reduction and excludes padding from pooling.
- A and B share the same convolutional encoder and mean pooling. A uses zero-based indices 15 through 47 at intervals of four. C shares the encoder across all three orientations. D uses a 3D convolutional encoder. E additionally uses eight volume fractions normalized by estimated intracranial volume, standardized using training data only. Its spatial and regional readouts share the attribution graph.
- Each fit uses participant batches of four, balanced binary loss, AdamW, three-epoch warmup and cosine decay over 36 epochs. Fixed last-epoch selection avoids optimizing an epoch on the small validation set. Random shifts within the margin, mirroring, contrast, smooth bias, noise and mild smoothing are synchronized across each subject. Seeds 101, 307 and 809 each train four folds and one refit per arm. The default uses Apple GPU for planar models when supported and CPU for 3D models. Frozen inference uses CPU.
- Fit one monotone logistic transform to the mean of the three out-of-fold logits per person. The ridge prior is centred on slope one and intercept zero. Report fits reaching the 0.01 slope floor as evidence of weak ranking. Use the specificity-maximizing threshold meeting 90% development sensitivity. Report calibration and threshold selection on these same out-of-fold participants as optimistic. No independent calibration claim.
- Compare fold-specific penalized logistic models on age, age plus recorded gender code, eight anatomical fractions, coarse mask, background and acquisition proxies. The acquisition proxies include intensity summaries and scan dimensions, which can contain biological information. A single source cannot estimate site effects.
- Keep signed maps and separate components in private storage. The gradient target is the calibrated ensemble score. The fixed AD map and decision-class map have opposite signs for a CN prediction. Apply positive clipping only after signed combination. Two aligned 2× pools imply feature centres at 1.5 + 4i. No interpolation inserts new evidence between the nine sparse planes.

Clinical readiness, localization of disease and a personal probability of Alzheimer's dementia cannot be inferred from this experiment.
