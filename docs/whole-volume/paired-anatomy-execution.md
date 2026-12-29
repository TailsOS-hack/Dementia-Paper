# WHV-V3 · Local reproduction of the paired T1 measurements

Follow the [study and data terms](paired-anatomy.md). Use a private environment with the study dependencies, SimpleITK, NiBabel, the verified SynthSeg resource and the same local CPU settings as the [earlier anatomical check](anatomical-agreement.md). Never add the private inputs or cache to Git. No disease model or personal questionnaire is required.

## Verify the inputs

Use [Figshare+ version 1](https://doi.org/10.25452/figshare.plus.26075713.v1). The [intake module](../../cortex/study/paired_release.py) works offline. Put the provider archives `rawdata_BIDS_3T.zip`, `rawdata_BIDS_7T.zip` and `hippo_subfield.zip` under a protected directory designated by `ARCHIVES`. A separate private directory is designated by `PRIVATE`.

```sh
python -m cortex.study.paired_release "$PRIVATE" --archives "$ARCHIVES"
python -m cortex.study.paired_release "$PRIVATE"
python -m cortex.study.paired_masks "$PRIVATE" axes
python -m cortex.study.paired_masks "$PRIVATE" segment
```

- The offline importer checks each complete archive against the size and MD5 in the release record. It selects only the study entries. For an earlier run limited to the T1 scans, append `--t1-only` to each of the first two commands. The final two commands require both T1 groups. The later manual comparison also requires the complete reference package.
- During the study we used HTTPS byte ranges for the two large BIDS archives to avoid acquiring other modalities. We read the central directories, matched the chosen local headers, decompressed just the selected entries and verified sizes and CRCs. We cannot verify a whole-file MD5 for a partial transfer. The reference package is read in full. Both paths use the same aggregate check on the selected filenames, sizes and CRCs. Keep file-level SHA-256 inventories private. CRC and MD5 checks can detect transfer errors. They cannot establish authorship or valid consent.
- The 7 T release contains two T1 runs for one record. The first run is selected before looking at signal or mask quality. Both field strengths use the export without the ND suffix. The importer accepts no replacement run and rejects an ambiguous match. It selects only the listed filenames and writes to predetermined local names.
- For each T1, compare the complete NiBabel array with the SimpleITK array. Evaluate all eight voxel-center corners in millimeters including the scanner origin after explicit conversion of axis order and signs. Reject a maximum displacement above 0.02 mm. For coded qform and sform transforms also require agreement to 0.02 mm at the voxel edges. Stop for a contradictory source inventory, nonfinite pixels or a repeated T1 array. Retain disagreements in the audit.
- The segmentation step runs the same `scan.isolate` as the viewer and saves the displayed labels and their spatial frame privately. It records standard quality warnings separately. A failed segmentation remains a documented failure. Reruns validate existing receipts and check for a change in code, input or method. Never replace the source files to obtain a higher completion rate.

## Scope

The 3 T and 7 T images are repeated acquisitions from the same people. Rigid alignment is a separate operation and can be a source of measurement error. Nothing in these instructions verifies scanner interchangeability, clinical performance or the location of disease.
