# WHV-V1 · Cross-format reader checks

**Technical check, 29 December 2026 UTC.** Three published structural T1 acquisitions, four DICOM representations and their supplied NIfTI references. No rendering, segmentation, diagnostic inference, demographic inference or clinical accuracy testing on these examples. The reader check is separate from the 2,532 research acquisitions. Exclude all of these sources from future independent clinical evaluation.

## Inputs and procedure

- [Siemens Prisma example](https://github.com/dfsp-spirit/sub-01/tree/165428dea0eae88536063894af68686bea686c1c), CC0. Use the 192-file original T1 and corresponding anatomical T1w NIfTI. See the [release description](https://doi.org/10.5281/zenodo.22697454).
- [GE validation acquisition](https://github.com/neurolabusc/dcm_qa_ge/tree/3628eab494debc8b1ad7778b7c038e19db28e131), BSD 2-Clause. Use the 130-file axial 3D T1 and its supplied NIfTI conversion.
- [Philips validation acquisition](https://github.com/neurolabusc/dcm_qa_philips_enh/tree/6991786c61bdce9f458dff1a61b1d822660e1b02), BSD 2-Clause. Use the sagittal 3D T1 as both classic and enhanced MR objects. Compare each representation with its own supplied reference. A protocol name does not establish participation in any clinical cohort.

Use only authorized technical material in protected storage. Follow the applicable consent and de-identification rules. No source images or headers are included. Check each object's byte count and Git object identity at the pinned revision. Preserve a private digest manifest. For this check only, unwrap any outer gzip packaging before import. Present classic instances in reverse file order in a ZIP. Pass the enhanced file directly. Use the existing Cortex native-frame reader with its normal checks. Never repair a failed series to force agreement.

Use [DICOM plane orientation and pixel spacing](https://dicom.nema.org/medical/dicom/current/output/chtml/part03/sect_C.7.6.2.html) to express the relative axes in millimetres. Reorder axes and reverse directions to match RAS conventions using [NiBabel](https://nipy.org/nibabel/image_orientation.html). Perform no spatial registration or interpolation. The reader omits scanner origin. Compare physical displacements of all eight voxel-center corners relative to the first canonical voxel. Compare every array value directly. Also allow one global positive affine intensity transformation matching the two extrema, then test the maximum absolute residual divided by the reference range. Require the same array shape, a maximum relative corner error of 0.1 mm and normalized maximum residual at most 0.00001. These engineering tolerances do not establish clinical validity.

## Results

| Input | Frames | Voxels | Maximum relative corner error (mm) | Direct intensity match | Maximum residual / range after scaling |
|---|---:|---:|---:|---|---:|
| Siemens classic | 192 | 12,582,912 | 0.000295 | Exact | 0 |
| GE classic | 130 | 8,519,680 | 0.000920 | Exact | 0 |
| Philips classic | 170 | 11,141,120 | 0.001342 | Different scale | 0.000000134 |
| Philips enhanced | 170 | 11,141,120 | 0.000151 | Different scale | 0.000000134 |

All four representations passed. For Philips, Cortex decoded identical stacks and relative transforms for both exports. Both references used the [Philips precise scaling convention](https://github.com/rordenlab/dcm2niix/blob/master/Philips/README.md), while Cortex applies the public DICOM display-value rescale. Before accounting for this difference 7,251,988 values differed per export. The fitted multiplier was 56.689586, with zero offset. A separate check using the rounded sidecar terms gave a multiplier of 1 / (2.36166 × 0.00746929) = 56.689589, and normalized residual below 0.000000088. Percentile conversion to the segmentation input differed by one byte level at 7,308 voxels per export. This check does not establish the same segmentation or prediction under the two conventions. It cannot certify other DICOM files, scanner models, origins, compressed transfers or quantitative intensity measurements.

## Reproduction

In the project environment run `python -m cortex.study.dicom_parity DICOM_INPUT MATCHING_T1_NIFTI` for an authorized corresponding pair. Use the repeated-representation checks separately. The CLI returns quantitative checks only. Confirm the reference unit, dimensions, sequence and series separately. Use controlled synthetic data to test flips, missing and altered voxels, transposed axes, changed field of view, inconsistent coordinate directions, inappropriate units and uniform arrays. See [the tests](../../tests/whole_volume/test_dicom_parity.py). The earlier [viewer replay](progress.md) used separate local development fixtures to verify actual model and map parity.

## Cortex 1.2 · Same score, three reference views

The application adds two positive predicted-class maps computed with alternative allocations of the regional centering terms. The [analytic calculation](../../cortex/map_comparison.py) verifies the frozen E score and original gradient field before displaying any alternatives. It implements the foreground and tissue references in [X4](reference-fields.md) and the pointwise bounds in [X5](reference-bounds.md). The original field, operating point, input trace, model weights and class remain fixed. The default is Original.

**Private worker test.** Rebuild DICOM from the same two authorized training-only arrays as the original parity check, one with 160 and one with 176 slices. Reverse both in-plane axes and shuffle file order. Use uncompressed little-endian encoding and then an independent lossless encoder, JPEG lossless SV1 for one and JPEG 2000 for the other. Apply the [parity audit](../../cortex/study/parity.py) with `--comparison` to both. Recompute terminal Grad-CAM fields with automatic differentiation in independent study code. Verify alignment, display bytes, unscaled regional shares, peaks, top-tenth overlap and sign checks.

All four runs passed. The original score, signed field and per-plane sensitivity shares matched the baseline. No displayed byte differed on any of the three maps. Maximum score discrepancy across the independent reference calculations was below 0.000000084. Regional shares agreed to within 0.000000000000005. The two audit summaries were identical across encodings. These representations test software behavior on two people. They cannot establish scanner interoperability in general or clinical performance.

**Public example.** The [browser regression](../../tests/whole_volume/reference_maps.cjs) checks changes to the 3D cutaway, each of four linked image panels and region shares, with the cursor and intensity fixed. Switching back restored the original pixels. The desktop WebKit check verified all three controls and clearing the case. The [playback check](../../tests/whole_volume/stack.cjs) visited all 189 original frames in order without a synchronization error. A separate synthetic interface fixture checked the score and class display. The population template itself has no displayed classification.

## Cortex 1.3 · sensitivity to the calibration sample

The [cutoff audit](cutoff-band-results.md) adds an optional local test of the effect of changing the calibration group. It does not change the classifier, displayed score or map. The original four training-only imports passed again with the new packaged worker. The worker result agreed with direct enumeration of all 528 recalibration omissions on each input. Scores, signed fields and source-frame sensitivity shares matched exactly. All three heatmap displays had zero byte differences relative to their respective reference implementations.

The [browser test](../../tests/whole_volume/cutoff_ui.cjs) used fictional values for one omission, a pair, no class change, numerical proximity and absent limits. The test checked four widths, unchanged scores under a change of map, and no external requests. The independent native WebKit check verified the public template, four linked views, all three maps, the last frame and clearing.

One earlier [map regression](../../tests/whole_volume/reference_maps.cjs) in headless Chromium found a different initial and restored 3D screenshot, while the slice, region and cursor comparisons passed. A diagnostic replay with five captures per state gave identical pixels within each setting and on restoration. Its initial and restored captures agreed with the previous restored view. The revised test waits for GPU work to finish and demands two matching captures at each step as well as exact restoration. It passed without changing the renderer. This is consistent with a capture timing issue. The initial discrepancy has no proven cause. These checks cannot establish a reliable display on all devices or diagnose disease.

## Cortex 1.4 · series suitability and frame access

The [series review](series-review.md) screens for contrast timing, image purpose, unsupported geometry and incomplete concatenations before matching a template or running the model. The three raw vendor fixtures passed again. All prior comparison metrics matched for the four representations. None triggered a new inspection restriction. No fixture underwent disease inference.

Synthetic tests preserved a fully documented split volume presented in reverse file order under both implicit and explicit little-endian encoding. Cases with inconsistent part identity, counts, offsets or terminal frames allowed review of original frames only. Tests included contrast information on the final frame, inconsistent usage, an unsupported reconstruction and projection declarations. A manufactured 64-frame input with agent information bypassed both networks. No text from the simulated agent or participant fields appeared in the scene.

The [browser check](../../tests/whole_volume/inspection.cjs) exercised four synthetic cases at 1,440, 974, 414 and 320 pixels wide. All available original frames played in order. In the two projection or incomplete series scenarios only the original panel was available. The two geometry-preserving scenarios also allowed synchronized planes and MRI rendering. None displayed a prediction, anatomical labels, a map or the previous frame analysis. Clearing and reloading the practice template restored its illustrative controls with no classification. These examples test implementation. They cannot establish success or error rates in an unfamiliar archive.

For the same two authorized training inputs, the 1.4 packaged worker reproduced both complete 1.3 audit reports. We checked the two stacks uncompressed and again with independent lossless encodings. All four score, signed-field and frame-sensitivity comparisons had zero discrepancy. All three displayed maps agreed byte for byte with their respective references. Input reconstruction error was below 0.00000000000001. The regional and spatial readout reproduced the score to within 0.000000045. Both ensemble omission and calibration omission checks passed. This checks four representations of two inputs. It cannot measure accuracy on a new population.

The native WebKit check exercised the public template with four synchronized views, WebGL, labels, three map references, stability information, the final frame and clearing. The browser check visited all 189 frames in sequence, including pause, resume and manual seeking. The separate [outline agreement analysis](anatomical-results.md) quantifies differences between estimated region boundaries and expert references. It used no disease classification.
