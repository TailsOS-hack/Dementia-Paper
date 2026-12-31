# Cortex · whole-volume research

WHV-P1 is an independent local feasibility pilot under the [whole-volume amendment](../docs/whole-volume/protocol.md). It does not execute or relax the clinical Round 3 gates. The new experiment uses only the Besga historical development partition. The [ON-Harmony scanner substudy](../docs/whole-volume/repeatability.md) is a separate, unlabeled technical evaluation.

The current source adds a [section thickness check and a 0–100 model display](../docs/whole-volume/series-resolution.md), a [grayscale review of every slice](../docs/whole-volume/slice-review.md) and [preliminary series warnings](../docs/whole-volume/series-menu.md). A [conflict in additional evaluation data](../docs/whole-volume/release-integrity.md) leaves the original three-group results provisional. The fitted pilot remains a research model.

Start with the [Cortex 1.6 model card](../docs/whole-volume/model-card.md) for input requirements, fitted model, errors, heatmap limits and research-only use. The [packaged orientation comparison](../docs/whole-volume/orientation-results.md) tests the link between DICOM storage, anatomical coordinates and the displayed overlays.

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

## Local DICOM viewer

The Mac workspace and the browser interface use the same loopback server and web code. Full operation requires private local assets. No model or clinical example is in this branch. Use only authorized, already de-identified and defaced inputs on a trusted computer. This tool does not anonymize images. DICOM headers may be incomplete or incorrect. For scoring, confirm a complete original structural 3D T1 series acquired before any contrast injection. Cortex 1.6 keeps the [image, frame and series checks](../docs/whole-volume/series-review.md). Projections, inconsistent stack numbering, repeated nonconstant frames, uniform interior frames and unverified multi-file concatenations allow original-frame inspection only. Coherent volumes with possible injected contrast, mixed settings, derived images or other unsupported reconstructions allow MRI inspection without a classifier. Missing fields cannot establish suitability. See the [DICOM confidentiality profiles](https://dicom.nema.org/medical/dicom/current/output/chtml/part15/chapter_E.html).

1. Follow the Python setup above and prepare the verified segmentation asset. Add the [cortical model](https://github.com/tractometry/tractometry-data/releases/download/Synthseg_ONNX/synthseg2pc_only.onnx) to the ignored fine folder. Retain both sets of notices. The [public ICBM 152 reference](https://nist.mni.mcgill.ca/icbm-152-nonlinear-atlases-2009/) uses the Nilearn 2009a conversion with its copyright notice. The reference script accepts a single verified public array only.
2. Build the static client using the commands below. Run the local server on a randomly chosen port. It accepts standard DICOM Part 10 MR images in folders or ZIPs, and supported multi-frame inputs. It has no public bind option. One frame is preview only. The client selects one series and sends raw bytes to a short-lived local process. Allow sufficient memory. Use a trusted Mac and keep untrusted local processes away. The random port, same-origin checks and one-use result endpoint are not a substitute for an isolated clinical environment.
3. The viewer can show valid anatomy when the classification is unavailable. A research build checks a private weight digest in the local release record. It requires the original model lock. A map is suppressed if positive evidence is absent. The viewer never substitutes the nine-plane example for a full-volume prediction. The older educational scene can be converted only from the matching prior release using the legacy helper.

```sh
cd cortex/web-src
npm ci
./node_modules/.bin/esbuild app.js --bundle --format=esm --target=safari16,chrome107 --legal-comments=inline --minify --outfile=../web/app.js
cd ../..
python -m cortex.make_demo cortex/atlas/MNI152_T1.nii.gz cortex/demo/template.zip
python -m cortex.reference --anatomy-only
python -B cortex/server.py --browser
```

For a private build with the verified P1 E model, the authorized operator can generate the illustrated **public template** using `python -m cortex.reference` in a fresh working directory containing the matching code and assets. Preserve earlier reference files with the studies that used them. The illustrated template is an average of many brains. It never has a participant label or a displayed prediction. A build made with `--anatomy-only` omits this example of the [map experiment](../docs/whole-volume/map-intervention.md).

In Cortex 1.6, **Test this map** compares the active highlight with four approximate matches and a low-support sample. Inspect the selected blocks in all three planes and use **Show in 3D** to return to the cursor location. See [the measured limitations](../docs/whole-volume/map-intervention-results.md). Test a fresh loopback instance with the illustrated public template using `node tests/whole_volume/map_experiment.cjs "$PORT"` and Playwright. This exercises the template only, including a legacy payload and malformed comparisons. Do not expose the viewer or its port on a public network.

The viewer accepts standard uncompressed MR and RLE, with an additional decoder for constrained grayscale lossless JPEG (including selection value 1), JPEG-LS and single-tile reversible JPEG 2000. It rejects lossy markers, incompatible frame sizes, mixed echoes and unsupported coding options. Some valid DICOM files still require a fresh uncompressed export. No converter can recover information from a previous lossy encoding. The practice scan and all viewer demonstrations are educational. This is not a general PACS reader.

Use a **separate application environment** with the study packages and `python -m pip install -r cortex/macos/requirements-codec.txt`. For the independent synthetic JPEG round trips, add `python -m pip install -r tests/whole_volume/requirements-codec.txt` in a test environment and repeat test discovery. Check that the optional codec tests ran. The application includes only the decoder and its required libraries. The independent encoder is for tests. Keep all assay environments fixed.

The optional Apple silicon builder requires a relocatable Python 3.12 environment, Swift, macOS 14 or later and the private build inputs listed in the [builder](macos/build.py). Supply local destinations outside the checkout. It signs a local development build. It does not notarize or publish anything. With an authorized locked model, omit the anatomy-only flag when producing the public reference for the local build. Its illustrative heatmap is labeled separately and the template has no individual classification.

With a verified WHV-P1 E model, Cortex 1.2 and later versions provide up to three reference views for the same positive predicted-class Grad-CAM. Select **Explore 3D heatmap** on the public example or **Go to strongest support** after an eligible prediction. Under the 3D view, switch **Original**, **Whole brain** and **Tissue**. Switching references preserves location, opacity and the original model decision. It turns on the overlay, updates the 3D rendering, all four slice views, peak navigation and region shares. Each map has its own 99.5th-percentile color scale. The slice chart tracks a separate input derivative and stays fixed. Older examples can have just one map.

The original attribution uses the uncentered terminal features. Whole brain and Tissue allocate the same eight subtractions to different locations, as in [X4](../docs/whole-volume/reference-fields.md). The analytic implementation rechecks the original field, scores and class. Missing or failed alternatives do not replace the primary result. The panel compares matching sets of the top tenth of model cells with over 10% brain occupancy. A set requires enough positive support. In **Analysis**, expand **How stable is the highlight?** for [pointwise sign checks](../docs/whole-volume/reference-bounds.md) in that original top set. The choices can differ by location. The stricter check requires both signs to exceed 1% of the largest absolute original field value inside that comparison mask. Neither check validates a disease location. The separately reported background and regional shares use the broader display support before color scaling.

See [secondary studies](../docs/whole-volume/secondary-analyses.md) for the MCI, stress and attribution analyses. Keep each protected data source, derived array and participant-level result outside Git. Never distribute the application or its assets without a fresh rights and disclosure review.

## Post-lock analyses and local installation

Use an isolated private folder for every output. In addition to the primary workflow above, verify the original calibration calculations using an explicit sum-product implementation. Run the technical repeat and aging studies only when the complete, reviewed releases are available. The optional builder and parity audit are for the authorized local machine. Do not copy an application bundle to another computer without reviewing rights and security.

```sh
python -m cortex.study.numeric_audit "$PRIVATE/tensors" "$PRIVATE/run"
python -m cortex.study.shuffled "$PRIVATE/tensors" "$PRIVATE/run" "$PRIVATE/permutation"
python -m cortex.study.stress "$PRIVATE/tensors" "$PRIVATE/run" "$PRIVATE/report" "$PRIVATE/permutation" "$PRIVATE/stress"
python -m cortex.study.mechanism "$PRIVATE/tensors" "$PRIVATE/run" "$PRIVATE/report" "$PRIVATE/mechanism"
python -m cortex.study.mci prepare "$PRIVATE/tensors" "$PRIVATE/mci" "$SOURCE"
python -m cortex.study.mci score "$PRIVATE/tensors" "$PRIVATE/mci" "$PRIVATE/run"
python -m cortex.study.harmony_evaluate "$PRIVATE/tensors" "$PRIVATE/run" "$PRIVATE/harmony" "$PRIVATE/harmony-tensors" "$PRIVATE/repeats"
python -m cortex.study.aging_fetch "$PRIVATE/aging"
python -m cortex.study.aging "$PRIVATE/tensors" "$PRIVATE/run" "$PRIVATE/mci" "$PRIVATE/harmony" "$PRIVATE/aging" "$PRIVATE/aging-scores"
python -m cortex.study.power "$PRIVATE/simulations"
python -m cortex.study.install "$PRIVATE/tensors" "$PRIVATE/run"
python -m cortex.reference
python cortex/macos/build.py "$BUILD/Cortex.app" "$BUILD/scratch"
python -m cortex.study.parity "$BUILD/Cortex.app/Contents/Resources" "$PRIVATE/development" "$PRIVATE/tensors" "$PRIVATE/run" "$PRIVATE/app"
# From the separate independent encoder environment, also exercise lossless import.
python -m cortex.study.parity "$BUILD/Cortex.app/Contents/Resources" "$PRIVATE/development" "$PRIVATE/tensors" "$PRIVATE/run" "$PRIVATE/app" --compressed
```

On local builds from 1.2 onward with the frozen E model and both original training fixtures, add `--comparison` to each parity invocation to check the alternate maps, regional shares, peaks, overlap and sign bounds against independent automatic differentiation. For 1.6 add `--comparison --cutoff --experiment` to both original parity commands. This requires the original verified calibration data, tensors and weights. It also checks the readout after changing individual inputs on copies of each scan and verifies the model-to-display coordinates. Keep all generated records private. See the [viewer audit](../docs/whole-volume/dicom-evidence.md).

To reproduce [U2](../docs/whole-volume/cutoff-band-results.md) on the **original** research tree, run the following steps before building the app. The analysis uses the four CPU threads of P1 validation. Record any non-exact comparison, including the additional thread sensitivity report. The initial two-thread replay stopped at the exact comparison. It cannot be used to sign off the calculation.

```sh
python -m cortex.study.cutoff_band "$PRIVATE"
python -m cortex.study.cutoff_threads "$PRIVATE"
python -m cortex.study.install "$PRIVATE/tensors" "$PRIVATE/run" --with-cutoff
```

Cortex 1.3 can use this optional private descriptor to check whether a different class is possible after one or two records are removed from the calibration subset while holding the fitted network fixed. The installation command verifies the original model and audit. Rebuild locally and add `--cutoff` to both parity commands to compare the worker against independent enumeration. Without verified bounds, the viewer omits this additional check. Recompute the standard installation command without the option for a build without these data. Keep the fitted limits and private release file off GitHub.

Run `node tests/whole_volume/cutoff_ui.cjs PORT` with Playwright against a dedicated local test server. The test creates temporary synthetic predictions inside the browser using only the public template. It checks both directions, no change, the boundary warning and the absence of fitted limits.

The [two-site aging study](../docs/whole-volume/aging.md) tests distribution changes. The acquisition command pins release 1.0.13. Use a protected machine with sufficient disk space for the original data and working arrays. The manuscript and diagnostic evaluation require separate review. No technical sample can become a negative class merely because another cohort has few controls.

The viewer displays the minimum and maximum scores obtained when leaving out one seed at a time with the original calibration fixed. This small perturbation is a sensitivity check. It is neither a confidence interval nor a clinical risk estimate. A warning marks a thin positive map when less than one tenth of the foreground grid has positive support. There is no established relation between this display warning and accuracy.

The readout analysis is post hoc. It separates the locked E ensemble's two additive branches in logit space. The signed tissue terms are relative to training-fold measurements. The model's calibrated score is a sigmoid of their sum with the spatial branch and calibration intercept. Withholding one readout is an intervention on the trained model. It cannot estimate the performance of independently retrained systems. The viewer suppresses a numerical breakdown if its reconstructed score or threshold decision does not match. Background is hidden in the display, so the viewer also measures positive map mass on cells with zero segmented tissue before masking. This quantity differs from the 0.1 occupancy convention in the stress study.

## Reproduce the feasibility pilot

The [Apple silicon package list](requirements-macos-py312.txt) records the complete environment used for the local reproduction. Use CPython 3.12.16 and a fresh isolated environment. Install the pinned wheels, run the synthetic tests and verify the segmentation checksum before accessing data. Keep an untouched original run. Inspect each difference, including a different weight archive when raw arrays are equivalent. Never promote the rerun on the basis of these comparisons.

The first comparison replays inference from the original lock. The second starts from the original authorized acquisition files, with a fresh development cache, training output and lock. Set `REPLICA` to a new protected directory outside the checkout. Use the same hardware, seeds, package versions and frozen source. The Apple GPU uses the PyTorch MPS backend. On different hardware numerical differences can occur.

```sh
python -m cortex.study.evaluate "$PRIVATE/tensors" "$PRIVATE/run" "$PRIVATE/replay"
python -m cortex.study.reproduce "$PRIVATE" "$PRIVATE/replay" "$PRIVATE/audit" --replay
python -m cortex.study.prepare "$SOURCE" "$REPLICA/development"
python -m cortex.study.cache "$REPLICA/development" "$REPLICA/tensors"
python -m cortex.study.fit "$REPLICA/tensors" "$REPLICA/run" --arms DE --device cpu
python -m cortex.study.fit "$REPLICA/tensors" "$REPLICA/run" --arms ABCN --device mps
python -m cortex.study.freeze "$REPLICA/tensors" "$REPLICA/run"
python -m cortex.study.evaluate "$REPLICA/tensors" "$REPLICA/run" "$REPLICA/report"
python -m cortex.study.reproduce "$PRIVATE" "$REPLICA" "$PRIVATE/audit"
```

A successful command records the comparison, including any discrepancies. Check the receipt before claiming agreement. The comparison includes the source roster, input arrays, all 90 fits, out-of-fold scores, calibrations, classification calls, six controls, paired estimates and 66 sets of signed and component attributions. Fit times and the resulting lock hashes are allowed to differ. This is an engineering reproducibility check on the same participants. It adds no independent clinical evidence.

## Reading every frame and assessing new cohorts

The optional [source-plane sensitivity](../docs/whole-volume/source-planes.md) graph is linked to the Original view. It uses the transpose of the actual volume reduction and a direct derivative of the frozen ensemble score. It holds segmentation and normalization fixed. The graph measures sensitivity to small intensity changes. It cannot identify a disease location or quantify the importance of the tissue branch. The separate Grad-CAM layer is a signed ensemble map with positive clipping for display. Clear removes both panels.

Run the additional [MiND MCI analysis](../docs/whole-volume/mind.md) and [motion acquisition](../docs/whole-volume/motion.md) only in protected local storage. The former requires the completed development, historical MCI, ON-Harmony and two-site aging inventories and their original inputs. The overlap command checks authorized sources against the full selected Michigan subset. It compares exact file and canonical image content. It cannot guarantee that two datasets do not contain different scans of the same participant. These commands never qualify data for the independent clinical study.

```sh
python -m cortex.study.source_planes "$PRIVATE" "$PRIVATE/native-sensitivity"
python -m cortex.study.mind_fetch "$PRIVATE/mind"
python -m cortex.study.overlap "$PRIVATE" "$SOURCE" "$PRIVATE/overlap"
python -m cortex.study.mind "$PRIVATE" "$PRIVATE/mind-scores"
python -m cortex.study.motion_fetch "$PRIVATE/motion"
```

The public acquisition commands use original CC0 release metadata, versioned annex pointers and released checksums. Review the source terms, privacy posture and institutional requirements before use. If a release or checksum changes, stop and reconcile the source. Retain failures, missing sessions and small cells in the protected audit, and apply a separate disclosure review before sharing aggregates.

## Scanner and quality checks

For [technical results](../docs/whole-volume/technical-results.md), use the same private root as the verified pilot and every acquisition above. Prepare the original four-cohort duplicate screen and Michigan extension before this sequence. Keep the entire study directory outside the checkout. The quality model fits only to released image-quality grades. Keep its lock and outputs separate from dementia inference.

```sh
python -m cortex.study.harmony_evaluate "$PRIVATE/tensors" "$PRIVATE/run" "$PRIVATE/harmony" "$PRIVATE/harmony-tensors" "$PRIVATE/repeats"
python -m cortex.study.quality_fit "$PRIVATE"
python -m cortex.study.quality_holdout "$PRIVATE"
python -m cortex.study.quality_transfer "$PRIVATE"
python -m cortex.study.quality_evaluate "$PRIVATE"
python -m cortex.study.motion_score "$PRIVATE" "$PRIVATE/motion-scores"
python -m cortex.study.motion_report "$PRIVATE" "$PRIVATE/motion-scores" "$PRIVATE/motion-comparison"
```

For manual inspection, turn Heatmap off. Under Linked slices, choose Play all to follow the original sequence, pause when needed and use the Original slider for any frame. The playback stops at the end or on manual navigation. Check for blur, ghosting and incomplete coverage. Keep uncertain inputs out of clinical decision-making. The coverage check alone cannot detect all artifacts.

Complete the original Michigan analysis before the [post hoc coordinate sensitivity](../docs/whole-volume/michigan-coordinates.md). It preserves original failures and scores both permitted coordinate definitions in a separate folder.

```sh
python -m cortex.study.mind_coordinates "$PRIVATE" "$PRIVATE/mind-coordinates"
```

Run the [technical exclusion analysis](../docs/whole-volume/michigan-selection.md) only after both summaries exist. It verifies the original records and the two coordinate conventions, estimates how much missing scans could change the group comparison and leaves failures unscored.

```sh
python -m cortex.study.mind_selection "$PRIVATE"
```

## Paired retraining

The [post hoc training extension](../docs/whole-volume/paired-training.md) reuses the sealed P1 training runs. Reproduce P1 and retain its 90 source checkpoints, records, original development cache and training tensors. Keep every path protected. Run from the repository root. The two inner-fit calls and fitting-view preparation are independent. F requires completed fitting views. Use MPS for the original planar training setup on this Mac or choose CPU explicitly. Report any change in combination of hardware, environment and seeds.

```sh
python -m cortex.study.paired_fit "$PRIVATE" "$PRIVATE/p2" --arms ABCN --device mps
python -m cortex.study.paired_fit "$PRIVATE" "$PRIVATE/p2" --arms DE --device cpu
python -m cortex.study.paired_views "$PRIVATE" "$PRIVATE/p2" train
python -m cortex.study.paired_fit "$PRIVATE" "$PRIVATE/p2" --arms F --device cpu
python -m cortex.study.paired_seal "$PRIVATE" "$PRIVATE/p2"
```

Preserve a separate protected copy of the selection digest before the following commands. The second stage regenerates segmentation after three new degradations per scan. Retain every failure and never substitute the degraded images for new independent participants.

```sh
python -m cortex.study.paired_views "$PRIVATE" "$PRIVATE/p2" assessment
python -m cortex.study.paired_report "$PRIVATE" "$PRIVATE/p2"
```

For optional browser testing use Playwright with Chromium and a fresh local server instance serving only the built-in public reference. From the repository root, run `node tests/whole_volume/stack.cjs "$PORT"`. This checks all 189 frames and linked views. The test blocks analysis and off-origin requests. It never selects a local patient image. For a dedicated 1.2 test instance prepared with the three-map template and software WebGL, also run `node tests/whole_volume/reference_maps.cjs "$PORT"`. The script compares pixels and region shares in memory.

Check cutoff messages on synthetic values with `node tests/whole_volume/cutoff_ui.cjs "$PORT"`. On a dedicated test instance running 1.5 or later, run `node tests/whole_volume/inspection.cjs "$PORT"` for projections, incomplete series, timing conflicts, contrast and diffusion flags, copied pixels, uniform interior planes, derived frames and unsupported reconstructions. Use a fresh loopback server for each script. Set `CORTEX_TEST_PYTHON` to the absolute path of the test interpreter for the synthetic DICOM writer. The local Chromium binary can be selected with `CORTEX_TEST_CHROMIUM`. Neither script reads patient files. See [reader checks](../docs/whole-volume/dicom-evidence.md) and the separate [CoBrALab outline comparison](../docs/whole-volume/anatomical-results.md). An anatomical region label is an estimate and cannot establish clinical volume loss.

## Dallas technical study

Follow the [D1 protocol](../docs/whole-volume/dallas.md) and privacy controls. Use the same sealed model and checked overlap records including the quality transfer study. The pinned workbook reader runs in a separate CPython 3.12 environment with openpyxl 3.1.5. Set `TABLE_PYTHON` to this interpreter. The imaging environment is unchanged. Check the three probe objects, release terms and sidecars before the full intake. The aggregate study runs only after a complete exact-overlap screen, an MRI-only inference pass and verification of all scores.

```sh
umask 077
python -m cortex.study.dallas_fetch "$PRIVATE/dallas" --mode probe
python -m cortex.study.dallas_fetch "$PRIVATE/dallas" --mode all
"$TABLE_PYTHON" -m cortex.study.dallas_tables "$PRIVATE/dallas"
shasum -a 256 "$PRIVATE/dallas/linked.json" | cut -d" " -f1 > "$PRIVATE/dallas/linked.sha256"
python -m cortex.study.dallas_audit "$PRIVATE"
python -m cortex.study.dallas_score "$PRIVATE" "$PRIVATE/dallas-scores"
python -m cortex.study.dallas_report "$PRIVATE" "$PRIVATE/dallas-scores"
```

Keep the linked measures, scores and summary output in the private area. Small or overlapping groups can reveal information. Review aggregate results for disclosure before sharing. The first full acquisition uses only run 1 from each available wave and the specified provider tables, with no raw PET, second run or other MRI sequence. Repeat visits share a person.

## Anatomical age experiment

Read the [G1 specification](../docs/whole-volume/age-training.md) before preparing the reference in a separate private directory. These commands require the earlier source audits, including the Dallas inventory and its exact overlap check. Preserve the timepoint and demographic definitions from the releases.

```sh
python -m cortex.study.norm_fetch "$PRIVATE/norm" basel temple hongkong
python -m cortex.study.norm_audit "$PRIVATE"
```

The reference uses the single Basel roster. Run the independent [anatomical comparison](../docs/whole-volume/structure-training.md) using the same code with a separate study key. Each uses an independent 66-fit manifest. Retain an unchanged P2 seal and the selected archive before the extensions. Confirm study hashes in an independent record before assessment.

```sh
python -m cortex.study.norm_prepare "$PRIVATE"
cp -n "$PRIVATE/p2/lock.sha256" "$PRIVATE/p2-selection.sha256"
python -m cortex.study.norm_fit "$PRIVATE" --study g1
python -m cortex.study.norm_seal "$PRIVATE" --study g1
cp -n "$PRIVATE/g1/lock.sha256" "$PRIVATE/g1-selection.sha256"
python -m cortex.study.norm_fit "$PRIVATE" --study i1
python -m cortex.study.norm_seal "$PRIVATE" --study i1
cp -n "$PRIVATE/i1/lock.sha256" "$PRIVATE/i1-selection.sha256"
```

The extended clinical comparisons require P2's own completed assessment. Both replay its E and F decisions. For R3, generate the original R2 records with the additional private tissue channels retained, verify the primary analysis first and keep all three training seals. The technical transfer comparison never supplies calibration labels.

```sh
python -m cortex.study.norm_report "$PRIVATE" clinical
python -m cortex.study.norm_score "$PRIVATE" temple hongkong
python -m cortex.study.norm_report "$PRIVATE" report
python -m cortex.study.structure_report "$PRIVATE"
python -m cortex.study.motion_transfer "$PRIVATE"
```

An input channel, assessment failure, fold, model or source that has changed requires review. Never replace a published lock to make a new run match a prior claim. The model code uses the common E interface for all of these readouts. The local application retains the original P1 E selection and its required weight digest. The new checkpoints remain private study objects.

## Additional development checks

The [pooling study](../docs/whole-volume/pooling.md) needs the P2 seal, original axial checkpoints, inner checkpoints and P1 validation report. The [native MRI perturbation study](../docs/whole-volume/native-occlusion.md) needs the original P1 canonical MRI, segmentation, tensors, validation report and signed-map archives. Both write only to the private study directory.

```sh
python -m cortex.study.pooling "$PRIVATE"
python -m cortex.study.native_occlusion "$PRIVATE"
python -m cortex.study.native_verification "$PRIVATE"
```

The [additional X2 check](../docs/whole-volume/native-verification.md) requires the completed original analysis. It runs the complete processing path on unchanged originals, verifies the selected native voxels and edited image checksums, and checks paired uncertainty and intervention strength. Keep all caches and per-scan outputs private.

Keep every arm, control and failure. These exploratory analyses reuse development data. Do not change calibration in the app or qualify a diagnostic model from either result.

## Reader and attribution verification

- [Reader comparison](../docs/whole-volume/dicom-evidence.md) checks authorized DICOM and reference NIfTI pairs. It never loads a classifier. Keep all source material local.
- [WHV-X3](../docs/whole-volume/centering.md) requires the sealed P1 checkpoint, evaluation report and private signed validation maps. Run `python -m cortex.study.centering "$PRIVATE"` after P1. It checks E in a separate numerical implementation and analyzes the dependence of the signed field on the definition of the last-layer features. It does not replace the map in the application.
- [WHV-X3B](../docs/whole-volume/precision.md) records the original X3 stop and the numerical follow-up. Run `python -m cortex.study.precision "$PRIVATE"` with the same inputs. It replays the original batches, crosses the calibration paths and retains map summaries only for original groups that independently pass all tolerances and decision checks.

### Verify the additional fits

Use a clean, separately installed copy of the same source revision and a new private directory. Verify the signed-off P1 lock, derived tensor cache and the 64 P2 training-view records and their tensors. For a training-only reproduction these are the fixed inputs. Repeat the complete P2 fits, P2 seal and external receipt, then I1 and G1 training and their seals with the same protected Basel reference. Follow the same CPU and GPU assignments as the original. Never copy the fitted P2, I1 or G1 directories to initialize this exercise.

Run `python -m cortex.study.repeat_training "$PRIVATE" "$REPEAT" "$RECEIPT"` with distinct working directories and a new protected output file. To check P2 alone append `--studies p2`. The verifier checks each run in full, then looks for byte-identical weights and equality of epoch measurements, predictions, thresholds, calibration and method records. It removes wall duration from each comparison and resolves only the dependent record and parent hashes after their checks. Preserve a failure receipt. This test addresses repeatability on the same hardware and processed data, separate from the raw-image pipeline and new-site evaluation.

### Additional reliability analyses

Run with the unmodified artifacts and protected directories. The [terminal reference study](../docs/whole-volume/reference-fields.md) uses the frozen E ensemble, X3B report, R1 repeats and R2 archive. The [calibration sensitivity check](../docs/whole-volume/threshold-audit.md) needs the complete P2, I1 and G1 locks and their archived selection hashes. All outputs are private unless separately reviewed for aggregate disclosure.

```sh
python -m cortex.study.reference_fields "$PRIVATE" bridge
python -m cortex.study.reference_fields "$PRIVATE" harmony
python -m cortex.study.reference_fields "$PRIVATE" motion
python -m cortex.study.reference_fields "$PRIVATE" combine
python -m cortex.study.threshold_audit "$PRIVATE"
```

The bridge uses only the validation split that passed X3B. No withheld training map comparison is recovered. On repeat scans, summaries average within people before resampling. Keep any failed reconstructions in the audit history. A new comparison does not change the enrolled cases or analysis in prior reports.

### Frozen whole-volume transfer experiment

See [WHV-T1](../docs/whole-volume/transfer.md) for the study population, head fits and evaluation rules. The source is [Han Peng's 2020 MIT-licensed UKBiobank_deep_pretrain release](https://github.com/ha-ha-ha-han/UKBiobank_deep_pretrain/tree/4e56dc1522ac89caadc5c6fc779799ee58c23adc). Preserve the [upstream notice](study/NOTICE-SFCN.txt) and cite [Peng et al.](https://doi.org/10.1016/j.media.2020.101871). The authors describe the pretraining data and network. This project introduces a whole-foreground transform, a memory-bounded feature path, separate logistic heads, and a supervised post hoc AD comparison. No source task predictions, third-party data or weights are supplied.

Use the private P1 and P2 inputs and secured clinical caches. Obtain the pinned brain-age state directly from the authors and put `run_20190719_00_epoch_best_mae.p` in a separate protected folder denoted by `$ENCODER`. SHA-256 must equal `f9197c92486a8dba7fd87bb9f2ecc4f42f7c9628b9150d1b95c8a5ac10721ad3`. Set aside ample memory and run on CPU. The restricted loader accepts the specified tensors only.

```sh
python -m cortex.study.transfer_cache "$PRIVATE" train "$ENCODER"
python -m cortex.study.transfer_fit "$PRIVATE"
```

Check and independently archive the printed digest in `$PRIVATE/transfer-selection.sha256` before the validation stage. The separate receipt, original model locks, code and tensor checks must agree. Individual readouts, features and weights stay in restricted storage.

```sh
python -m cortex.study.transfer_cache "$PRIVATE" val "$ENCODER"
python -m cortex.study.transfer_eval "$PRIVATE"
```

After the original P2 assessment and G1 age study have their own locked records, use the following sequence to regenerate the altered inputs, verify previous eligibility and analyze the independent technical samples. A mismatch with the earlier processing or classifier is a stop condition.

```sh
python -m cortex.study.transfer_challenge "$PRIVATE" stress "$ENCODER"
python -m cortex.study.transfer_challenge "$PRIVATE" temple "$ENCODER"
python -m cortex.study.transfer_challenge "$PRIVATE" hongkong "$ENCODER"
python -m cortex.study.transfer_report "$PRIVATE"
```

These comparisons do not add any labeled dementia participants, allow unrestricted reuse of data or models, change the original evaluation or substitute a new classifier in Cortex.

### Development tables, paired ranking and sign stability

The [paired ranking analysis](../docs/whole-volume/paired-ranking.md) requires the locked historical training cache. Use the same training device in both commands. The [development audit](../docs/whole-volume/development-tables.md) requires P2, G1 and I1 clinical development results and the unaltered transfer report. The [reference bounds](../docs/whole-volume/reference-bounds.md) require their corresponding X4 results first.

```sh
python -m cortex.study.paired_ranking train "$PRIVATE" --device mps
python -m cortex.study.paired_ranking report "$PRIVATE" --device mps
python -m cortex.study.development_tables "$PRIVATE"
python -m cortex.study.reference_bounds "$PRIVATE" bridge
python -m cortex.study.reference_bounds "$PRIVATE" harmony
python -m cortex.study.reference_bounds "$PRIVATE" motion
python -m cortex.study.reference_bounds "$PRIVATE" combine
```

The sign bounds compare equivalent internal references while holding the classifier fixed. A change in sign at one position need not coincide with a change elsewhere. Never interpret the lower envelope itself as a single feasible heatmap. Keep the full tables, folds, fields and source records private.

### A common reference for the original highlighted area

The [retained signal analysis](../docs/whole-volume/reference-retention.md) uses the completed X5 report for each sample. Leave every input and code file in earlier reports unchanged. The original training people remain excluded.

```sh
python -m cortex.study.reference_retention "$PRIVATE" bridge
shasum -a 256 "$PRIVATE/reference-retention/bridge.json"
```

Archive the development result and verify its SHA-256. Keep the 64 hexadecimal characters alone in a separate protected receipt at `$PRIVATE/retention-reference.sha256` before any transfer run. The inputs to this choice are the 11 reused validation scans. Never replace it with a reference chosen on motion or repeat data.

```sh
python -m cortex.study.reference_retention "$PRIVATE" harmony
python -m cortex.study.reference_retention "$PRIVATE" motion
python -m cortex.study.reference_retention "$PRIVATE" combine
```

The main transfer estimate is the mean of the fixed ratios in the standard motion-study acquisitions. The minimum found by optimizing within the same sample answers a separate question. It includes a numerical interval for the minimum on the computed coefficients. This is independent of the sampling interval for the fixed estimate. Keep the reference values, scans and individual results private.

### Prospective design check with invented records

Run `python -m cortex.study.rehearsal` to check how very different site sizes, failures and timing windows affect a fictional paired comparison. See the [rehearsal](../docs/whole-volume/rehearsal.md) for assumptions. The exercise takes no data arguments and does not change any external study control.

## Reproducing development inputs from the original public release

The [source reconstruction](../docs/whole-volume/release-reconstruction.md) is an alternative to the historical manifest step. Obtain any required institutional permission first. With protected local copies of the two original [Besga archives](https://doi.org/10.5281/zenodo.3935636), install the same pinned segmenter and start from a fresh private location. No old slice images, private rosters or study checkpoints are needed for this route.

```sh
python -m cortex.study.besga_release "$SOURCE/Clinical_data.zip" "$SOURCE/T1_preprocessed.zip" --prepare "$NEW/development"
python -m cortex.study.besga_release "$SOURCE/Clinical_data.zip" "$SOURCE/T1_preprocessed.zip" --verify "$NEW/development"
python -m cortex.study.cache "$NEW/development" "$NEW/tensors"
```

Continue from the fit commands above, using the new private directory as `PRIVATE`. No clinical label enters the geometry transform. The independent reconstruction is intentionally restricted to the previous 32 training and 11 validation participants. Keep all inputs, caches, IDs, logs and output hashes in authorized storage. The script never extracts registered derivatives or historical test volumes.

## Complete-volume weighting experiment

[WHV-P5](../docs/whole-volume/slice-weighting.md) trains two additional axial pooling rules on the 32 original participants. Its inputs depend on the earlier P1 and P2 locks. It never replaces E. Use an isolated private study copy. On the original Mac, the MPS backend supports the two-dimensional encoders. Use `--device cpu` elsewhere and report the change of environment.

```sh
python -m cortex.study.slice_weight train "$PRIVATE" --device mps
python -m cortex.study.slice_weight seal "$PRIVATE"
```

Verify the printed SHA-256 against `slice-weighting/lock.json`. Preserve the digest separately as `$PRIVATE/slice-weighting-selection.sha256` before running the comparisons. Retain the original study reports. After completing the P2 assessment, run the first command below. After R2 and the separate motion comparison, run the second.

```sh
python -m cortex.study.weight_eval "$PRIVATE"
python -m cortex.study.weight_motion "$PRIVATE"
```

The local clinical file uses the original nested cutoffs and the separate historical validation results. The motion file uses the same protected inputs as the volunteer study. In a separate, verified workspace with a matching P2 reconstruction, repeat the training and lock steps, preserving the second receipt. Compare protected records without copying any checkpoints into the source tree.

```sh
python -m cortex.study.weight_repeat "$PRIVATE" "$REPEAT" "$CHECKS/slice-weighting.json"
```

This comparison requires exactly the same training method and checkpoint bytes. It normalizes only recorded time and the resulting history-dependent receipt fields. Keep individual predictions and all intermediate files private.

After reproducing P5 and preserving its verified comparison at `$PRIVATE/reproduction-checks/slice-weighting.json`, the additional post hoc audit checks all decision tables and the balanced accuracy resampling calculations. It requires the observed complete two-class tables and stops on any missing score. It never replaces the original procedure for handling failures.

```sh
python -Werror::RuntimeWarning -m cortex.study.weight_review "$PRIVATE"
```

For this small-sample calculation, the [finite distribution](study/paired_finite.py) counts ordered samples within each class by accumulating the possible sums of paired differences. Each person contributes one difference for the original scan or one integer sum over the three alterations. Class totals are divided by the number of participants and conditions before averaging the two classes. The check uses discrete inverse distribution quantiles. The original results use interpolation over 10,000 random draws. Their endpoints can differ. Both condition on the fitted models.

## Comparing regional anatomy to expert outlines

Use the [WHV-V2 method and source acknowledgments](../docs/whole-volume/anatomical-agreement.md) for the separate noncommercial anatomical study. Verify permission for [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) research. Use a protected location outside the checkout with restricted access. No input, mask or other person-level information may be redistributed as part of this workflow.

Acquire the unmodified [T1 archive](https://cobralab.net/files/brains_t1.tar.bz2) under `$PRIVATE/atlas5` and the fifteen label files at the [pinned source revision](https://github.com/CoBrALab/atlases/tree/5b8f86e14e917739c6eb6a7ac84274badbb55e1e). Preserve the relative directories `hippocampus-subfields/labels`, `amygdala/labels` and `5-atlas-subcortical/labels_manual` under that same folder. In each directory acquire only `brain1_labels.mnc` through `brain5_labels.mnc`. See [expected inputs and combined digest](study/atlas_sources.py). Keep the original compressed archive in place. The extraction step rejects unknown or missing members.

Run the following from the checkout using an isolated copy of the study environment. The independent file check additionally uses h5py 3.14.0. Keep the pinned ITK 5 backend. The study needs the anatomical weights above and no dementia classifier.

```sh
python -m pip install h5py==3.14.0
python -m cortex.study.atlas_sources "$PRIVATE/atlas5"
python -m cortex.study.atlas_volume check "$PRIVATE"
python -m cortex.study.atlas_volume inference "$PRIVATE"
python -m cortex.study.atlas_volume report "$PRIVATE"
```

The first two steps verify the release, reconstruct physical coordinates and check every voxel against the raw storage representation before segmenting anything. The third uses only T1 intensities to estimate structures. The last compares complete structures in physical space. Mask files, receipts, per-person results and counts originate under `$PRIVATE/anatomical-agreement`. Review aggregate results before sharing. V2 is a separate research script. The DICOM application does not accept these MINC inputs.

## Motion-tolerant training experiment

The [P6 protocol](../docs/whole-volume/motion-training.md) compares three deterministic anatomical readouts. Use the same protected development cache, P2 training variants, fold assignments and pinned versions. The input generator can resume interrupted work. Every retained input requires a fresh segmentation for that variant. Never edit a failure to force completion.

```sh
python -m cortex.study.motion_augment "$PRIVATE"
python -m cortex.study.motion_fit "$PRIVATE" fit
```

Verify the printed digest against `motion-training/lock.json`. Preserve a separate read-only record of that digest in `$PRIVATE/motion-training-selection.sha256`. From another verified checkout with a separate matching environment, point to the same protected inputs and run the following. This repeats all 33 model fits and writes only the private comparison receipt. The original model record must remain unchanged.

```sh
python -m cortex.study.motion_fit "$PRIVATE" repeat
```

After checking the receipt and completing the original P2 comparisons, run the clinical development analysis. The last command additionally requires both unchanged R2 and R3 studies. It verifies the full motion archive, the same participants and the earlier coverage counts. Do not treat stability on volunteers as accuracy.

```sh
python -m cortex.study.motion_clinical "$PRIVATE"
python -m cortex.study.motion_penalty "$PRIVATE"
```

Keep the entire `motion-training` folder in restricted storage. Never load any of these coefficients into the DICOM viewer. The source and synthetic exercises do not confer permission for clinical use.

## Research-only 3D transformer comparison

See the [prespecified T2 study](../docs/whole-volume/transformer-study.md) and [BrainIAC research license](https://github.com/AIM-KannLab/BrainIAC/blob/ba60f45bed832ee0e5683c678caeaeefe2072f0d/LICENSE). Use only in an isolated noncommercial academic setting. Neither the weights nor derived fits are included here. Keep every model, derivative, local receipt and source image outside the checkout in access-controlled storage. No clinical workflows or commercial uses.

Acquire only `BrainIAC.ckpt` for evaluation from the [authors’ checkpoint distribution](https://github.com/AIM-KannLab/BrainIAC/tree/ba60f45bed832ee0e5683c678caeaeefe2072f0d#model-checkpoints). Leave downstream weights unused. Set `ENCODER_FILE` to that file. The checked member contained 362,119,240 bytes and had SHA-256 `f22bdbcae26823a9d9e8aee883c6f24386ba4617339c12269848b6666cc62693`. This identifies the file we received. It does not establish independent authenticity. Do not run an unreviewed checkpoint loader.

For this reference check only, add MONAI 1.3.2 and einops 0.8.1 to a separate instance of the pinned environment with CPU PyTorch 2.8.0. Run the verifier as its own process without parallel readers.

```sh
umask 077
python -m pip install --no-deps monai==1.3.2 einops==0.8.1
python -W error::RuntimeWarning -m cortex.study.transformer_weights "$PRIVATE" "$ENCODER_FILE"
```

The [verification program](study/transformer_weights.py) checks file identity and archive layout. It temporarily clears optional deserialization registrations, screens globals and uses PyTorch's restricted weights-only reader. It requires exactly the expected named tensors, dimensions, type and finite entries, with a separate deterministic random control. In this environment, [the functional encoder](study/transformer_encoder.py) must exactly reproduce all intermediate patch representations and final outputs of the reference on a generated tensor. The comparison uses evaluation mode, two CPU threads, fixed model seed 9703 and synthetic input seed 9851. Failures interrupt the experiment. No participant data enter this check. The comparison does not validate diagnostic use or endorse general loading of arbitrary files.
