# Review the whole acquisition in Cortex

**Cortex 1.7 candidate, 31 December 2026 UTC.** The local research build adds a paged overview of the current series. It leaves the frozen three-network ensemble, preprocessing after intake, threshold, attribution methods and [map experiment](map-intervention.md) unchanged. Read the [intake criteria](series-resolution.md) before using the viewer.

## A visual check before interpreting a score

1. Choose a complete, authorized, de-identified 3D structural T1 series. Check the acquisition and compare the number of source planes with the scanner or archive. A picture or screenshot cannot supply the missing planes.
2. Open **Review all slices**. The viewer starts with the page containing the selected original plane. Each page contains up to twelve grayscale thumbnails without a heatmap, crosshair or surface. The position, total frame count and available edge directions appear above them.
3. Use the range control or step through pages. Outside the range and direction controls, Page Up and Page Down move one page. Home and End go to the limits. Choose a thumbnail to open the corresponding plane at full viewer size. Escape closes the overview.
4. Compare the first and last source images with the original acquisition. Review every page. Look for sudden jumps, duplicated anatomy, blur, missing tissue or a sharp cut followed by a blank margin. On a volume with usable geometry, compare against axial, coronal and sagittal reformats. A reformat cannot restore a missing plane.
5. If coverage, image quality, provenance or acquisition type is uncertain, set the prediction aside. **Inspection only** allows review of readable images and withholds the model result. A technical pass can miss a problem. The [empty-border experiment](coverage-replay-results.md) demonstrates one failure mode.

The contact sheet uses the existing display intensities for that session. Each preview is scaled for its plane spacing when available. It is a navigation aid. Check details on the enlarged plane and in the source series. On a series lacking volume geometry the viewer keeps frame order, disables reformats and withholds anatomical directions. A single frame and the historic sparse example have no overview.

## Verification

The [browser test](../../tests/whole_volume/overview.cjs) reads display buffers from the bundled public template, computes expected positions and gray levels separately and compares the overview across four directions. It also checks page transitions, keyboard operation, viewport boundaries, crosshair selection and cleanup. Run it with the port of a temporary local Cortex server as the sole argument. [Inspection tests](../../tests/whole_volume/inspection.cjs) use artificial inputs to exercise withheld predictions. No participant data belong in browser fixtures.

The [release comparison](orientation-execution.md) tests the packaged numerical and DICOM paths separately. Neither a viewer check nor a repeat on the original development data can establish performance on a new clinical population.
