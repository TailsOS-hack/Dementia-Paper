# Reconstructing the original development inputs

**Scope.** An additional provenance check after the whole-volume pilot, with no changes to model selection, inputs, labels or inference. The first experiment used the authorized historical training and validation manifests. The [stand-alone route](../../cortex/study/besga_release.py) can instead reproduce the partition directly from the two public release archives. Holders need the appropriate rights and local protections for the source images. Do not move identifiable data to this repository.

## Which files belong to this comparison?

- [Besga, Graña and Chyzhyk, Zenodo 3935636](https://doi.org/10.5281/zenodo.3935636), CC BY 4.0. The [source article](https://doi.org/10.3389/fnagi.2020.583212) describes both the original 1 mm T1 images and nonlinearly registered images, acquired on a 1.5 T scanner. The archive name is potentially confusing. Use only the original T1 files inside `T1_preprocessed.zip`. Do not use the MNI derivatives, the voxel-based morphometry results or the historical nine-plane exports.
- The diagnostic and demographic fields come from `clinical_data_id_age_gender.csv` in `Clinical_data.zip`. Preserve the two gender categories as source codes. The release contains 35 Alzheimer’s dementia, 19 control and 24 bipolar records. Verify each clinical key maps to one original T1 directory entry. Nothing here provides a new diagnosis, scan-to-assessment interval or adjudication.
- For each eligible class separately, sort source keys lexicographically. Apply Python's seeded shuffle using 1730 for AD and 1731 for controls. Use the first floor of 60% for training and the next rounded 20% for validation. This duplicates the [historical assignment](../kevin_paper_20261011/preprocess_clinical_t1.py) using Python 3.12. Only the selected 43 enter the volume reader. Keep the remainder excluded. Sort the selected rows by partition and key for byte comparison. These data have been used before and cannot form a fresh clinical test.

## Transport, integrity and reproduction

Use the [two-archive instructions](../../cortex/README.md). The complete archive mode checks both published MD5 values as transport checks, pins the image directory, then reads only selected members. Whole-container checksums cover compressed bytes without decoding the excluded scans. Files and the original roster must stay in a protected directory. Preparation requires a new destination. Verification compares an existing cache without updating it. No institutional or clinical review is implied.

Where only previously extracted originals are available, use the final 65,536 bytes of the provider ZIP as a directory check. The HTTPS byte interval is 5,280,731,473 through 5,280,797,008 inclusive. The script checks a fixed digest before parsing this ZIP64 directory. Supply a private path to the directory bytes in place of the T1 archive and add `--originals "$EXTRACTED/T1_original"`. This mode checks source member length and CRC, the local file digest and the actual decoded volume against an existing cache during verification. It cannot verify the entire archive by itself.

## What matched

The reconstruction agreed with the original preparation and a separate local rebuild for all 32 training and 11 reused validation participants. Clinical archive checksum, directory membership, source length and CRC, split and order, outcome, age, recorded gender code, source SHA-256, canonical pixel SHA-256, cached arrays, segmenter identity, cache checksum and intracranial counts agreed. This tests linkage to the same provider release. It does not independently confirm the medical reference standard or the anatomical labels.

## Complete provider stream, 29 December 2026 UTC

A subsequent independent HTTPS stream reached exactly 5,280,797,009 bytes of the provider T1 archive. Its MD5 matched the value published by Zenodo. SHA-256 for the final 65,536-byte ZIP64 directory region matched the pinned value. For each of the 43 selected file entries, a streaming reader checked the local file header, member name, stored length and uncompressed storage method. The 43 SHA-256 values matched the original inputs directly, covering 389,216,573 bytes of compressed NIfTI files. The transport check consumed the other archive bytes without decoding or retaining any excluded scan. The clinical archive MD5 had already matched separately.

These checks establish agreement with the release at the file, ordered roster, decoded voxel and development cache levels. The complete-stream check does not establish external reproducibility, privacy clearance, or the clinical validity of the labels.
