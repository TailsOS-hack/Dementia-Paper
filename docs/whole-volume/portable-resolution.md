# WHV-V4 · Does stored voxel spacing identify coarse T1 acquisitions?

**Technical protocol, 31 December 2026 UTC.** Set after reading provider metadata and the data descriptor, before obtaining the image archive. This is a check of a geometry guard in Cortex 1.6. There is no segmentation, model training, prediction or medical interpretation.

## Source and rationale

Use the [Leiden release, version 5](https://doi.org/10.5281/zenodo.20281403) by Ruben van den Broek, Beatrice Lena and Andrew Webb. The [Zenodo record](https://zenodo.org/api/records/20281403) lists open access and an MIT license. Keep the archive and its notices in private research storage. The authors describe ethical review, a signed volunteer form and defacing. Do not seek identifying information. The protocol uses structural T1 file headers only. Never publish individual observations, dates, names, file lists, participant keys, images or demographic cross-tabulations.

The [data descriptor](https://zenodo.org/records/20281403/files/Data%20descriptor%20to%20Paired%2064mT%20and%203T%20Brain%20MRI%20Scans.pdf) describes 86 low-field sessions in 66 volunteers. Eleven volunteers also underwent 3 T imaging with both coarse and fine T1 acquisitions. It reports sex and age summaries, with a mean age of 30 years in the low-field sample. No demographic field is used to change processing. The study is unsuitable as an Alzheimer’s case or control sample.

The protocol lists through-plane resolutions of 5 mm at 64 mT and at the lower-resolution 3 T setting, and 1 mm for the finer 3 T T1 scans. The stored grid may differ from acquisition resolution. Similarly, [DICOM nominal slice thickness and distance between centers](https://dicom.nema.org/medical/dicom/current/output/chtml/part03/sect_C.7.6.2.html) represent distinct quantities. A small distance between stored planes does not guarantee thin sections.

## Fixed checks

1. Verify the public source object as one file using the published length and checksum. Inspect its directory and use only structural T1 headers. Reconcile the release names with the three protocols independently of image dimensions or model response. Report differences in coverage instead of inferring missing data. Do not open diffusion or other imaging sequences. Do not identify or match volunteers across sources.
2. Read the stored 3D dimensions and millimetre geometry. Check orientation, spacing, valid transforms and ambiguity separately. If the two spatial transforms disagree, withhold the affected result. Cross-check with a separate header parser. Do not print or retain absolute positions.
3. Exercise the [unmodified pre-segmentation condition](../../cortex/scan.py) on artificial arrays with each header's geometry. Stop at the display-grid call and never run a tissue model. Check the result against the independent rule requiring all dimensions at least 64 and spacing from 0.4 to 2.0 mm. Compare the number reaching that first step in each protocol. Treat sessions as technical observations with potential repeats. No estimate of independent people, diagnostic accuracy or field-strength effect follows.
4. Use synthetic DICOM series to test a separate case where stored spacing is close but nominal thickness exceeds 2 mm. Test individual and enhanced frames, disagreement across frames, missing values and the boundary. Any new warning must preserve access to the source planes when the geometry is readable. This separate test is needed because the shared study format is NIfTI.

No file in this release may contribute to a clinical cohort, candidate selection or classification score. A first-stage pass is never sufficient evidence that a series is usable.
