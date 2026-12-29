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
