# Cortex · section thickness and model scores

**Research viewer change, 31 December 2026 UTC.** This applies to the development source after Cortex 1.6. The installed version must be checked separately. The model is for research only.

## Why thin grid spacing was insufficient

A synthetic 64-plane structural MR series with 1 mm between plane centers and a nominal thickness of 5 mm reached the anatomy step in 1.6. This test stopped before segmentation. No clinical scan, prediction or observed error rate was involved.

DICOM distinguishes [section thickness from the distance between centers](https://dicom.nema.org/medical/dicom/current/output/chtml/part03/sect_C.7.6.2.html). Overlapping sections can give a fine sampling grid with little independent detail through the plane. [Pixel Measures](https://dicom.nema.org/medical/dicom/current/output/chtml/part03/sect_C.7.6.16.2.html) can describe frame geometry in multiframe images. A valid DICOM object can be outside the research model's scope.

## What the reader does

- Derive the physical grid from measured locations and orientations. Retain existing failures for missing positions, gaps, conflicting spacing and irregular geometry. Never fill a missing slice.
- Check every object, shared group and frame for nominal thickness (0018,0050). Allow one inherited value per frame when no more specific value is present. All values must agree across locations and across frames within a relative tolerance of 0.00001 or an absolute tolerance of 0.0001 mm. Require positive, finite values at most 2 mm. The 2 mm ceiling is a conservative project choice aligned with the spacing ceiling. DICOM itself does not impose it.
- Show a readable series with **Inspection only** if the thickness is absent, conflicting or excessive. Retain the original planes and slicing tools when geometry permits. Withhold tissue estimates, prediction, 3D Grad-CAM and map experiments. The obsolete resampled import path refuses such series.
- Show verified thickness separately from grid spacing. An operator must still confirm a complete original pre-contrast 3D T1 acquisition. Incorrect tags, interpolated data and missing anatomy can evade checks. A single picture cannot supply the missing views.

## Interpreting a research score

The viewer now reports model points on a 0–100 scale. Multiply both the locked model output and its original threshold by 100 for display. The decision uses the full-precision values. Keep actual fractions, such as spatial overlap, in percent. A higher score favors the Alzheimer's source group. A lower score favors controls. Neither result measures the chance a person has or will develop dementia.

The pilot model weights and fitted threshold are unchanged. The [development-set conflict](release-integrity.md) affects interpretation of additional evaluations. Their original counts are provisional. The viewer explains this limitation and omits those counts while they are under review. No result supports clinical deployment.

## Reproduce

Use [the reader tests](../../tests/whole_volume/test_nominal_thickness.py) together with the DICOM, series scope and lossless tests. They cover one-frame-per-file data, enhanced MR, shared and frame-level measures, implicit encoding, the 2 mm boundary, missing data and a change confined to the last plane. The image arrays are invented.

With a fresh dedicated loopback server, run [inspection.cjs](../../tests/whole_volume/inspection.cjs) and [cutoff_ui.cjs](../../tests/whole_volume/cutoff_ui.cjs) separately with the port as the first argument. The first checks playback, transitions and unavailable controls. The second uses fictional scores and a public reference. The [paired resolution study](portable-resolution.md) concerns NIfTI headers separately. It cannot verify DICOM tags.
