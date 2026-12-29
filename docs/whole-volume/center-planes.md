# WHV-L1S · original source-plane coverage across contributing centers

**Additional technical check fixed 29 December 2026 UTC.** Recorded after release screening and after the [S1 pilot](source-planes.md), before BrainLat anatomy processing, training or any classification results. The [L1 design](center-training.md) and software, scheduled comparisons, intake dispositions, cutoffs and study participants are unchanged. This analysis cannot select a new model.

## Preserve the original coordinate system

For the [L1 preprocessing](brainlat-screen.md) invocation, retain the hard tissue labels at the original image dimensions and the exact input-to-physical affine for every supported input. Use [center_capture.py](../../cortex/study/center_capture.py) for this invocation. It records a copy after the ordinary description has passed all checks. The underlying preparation and emitted record are unchanged. Never collect anatomy from an ineligible scan through this path. Record consistency with the independently created label digest, dimensions, spacing, number of tissue-bearing frames and common model grid. Recheck method and file digests at replay. Labels and spatial metadata are sensitive derivatives. Store them only in the approved local study directory.

## Different questions about coverage

1. The original geometric test checks that every foreground voxel contributes to the common 64³ input. It works on all three axes and verifies tissue volume conservation. A 3D NIfTI axis identifies a plane of the released image. Acquisition order or original DICOM storage order might differ. The eight subcells used for an oblique voxel approximate its physical support. Display interpolation is separate.
2. After sealing L1, use only each person's center-excluded A, B, E and V ensemble. Use the exact [S1 calculation](../../cortex/sensitivity.py) on the calibrated, fixed AD output. Transport the derivative of normalized intensity back to the original stored stack with the transpose of its actual integration operator. Hold segmentation, clipping and normalization fixed. Require the ordinary probability and class decision to agree whenever both exist. For each image check the forward and transposed inner products within the S1 tolerance. Preserve every failure. Report uncalibrated or unsupported records separately.
3. Count original tissue-bearing frames with absolute derivative sum above 10⁻¹², zero traces and median number of strongest frames that together account for at least 90% of derivative mass. Also report the common-grid logit calculation from the [L1 layer checks](center-review.md). Repeat the native check along both other stored axes. A sparse axial model can reach every sagittal plane. Report orientation and distinguish a count on the released stack from a count on the physically superior–inferior axis. Never interpret the threshold as clinical importance.
4. Summarize within each contributing group and overall. Count people, failed records, accepted scans, tissue-bearing frames and active frames separately. Do not treat frames as independent subjects. No participant-specific traces, maps or anatomical derivatives enter the public evidence.

The [three-axis implementation](../../cortex/study/center_planes.py) reuses an oblique source voxel's eight model coordinates across networks and sums absolute values only after adding the contributions at the voxel. For each center and integration method, compare the first accepted image and every tenth accepted image with S1 on the stored stack. Check activity counts, the number reaching 90% and total mass. Report each axis under the anatomical direction most nearly aligned to it, using the one-to-one orientation assignment. Grouping by direction does not reformat or interpolate images. A disagreement stops the run for investigation.

Use the same private study root and software configuration for capture and scoring. Capture replaces the standalone call to the preparation command, before model fitting. The derivative step requires an independently recorded L1 model receipt.

```sh
umask 077
python -Werror::RuntimeWarning -m cortex.study.center_capture "$STUDY"
python -Werror::RuntimeWarning -m cortex.study.center_planes "$STUDY"
```
