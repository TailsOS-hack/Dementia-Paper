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

## Alignment and comparison

Use the same private root as above. Verify the complete reference archive before processing. These commands perform the alignment, calculate the comparison after both sets of inputs are ready, and then verify the saved measurements.

```sh
python -m cortex.study.paired_alignment "$PRIVATE"
python -m cortex.study.paired_comparison "$PRIVATE"
python -m cortex.study.paired_anatomy_audit "$PRIVATE"
```

### Fit using images alone

The [alignment program](../../cortex/study/paired_alignment.py) takes the image used for the 1 mm T1 display and the supplied 7 T T2 intensity image used for manual delineation. The [rigid fit](../../cortex/study/paired_rigid.py) sees no segmentation. Use block means near 1 mm spacing for the fit, with centers placed at the mean coordinates of the block. Map the 0.2 and 99.8 percentiles of alternate samples to zero and one and clip the extremes. Use the physical center of each image to initialize a rotation and translation. Convert explicitly between coordinates ordered superior, anterior, right and the left, posterior, superior convention of SimpleITK.

At factors of 4, 2 and 1 the physical Gaussian smoothing scales are 2, 1 and 0.5 mm. Use 48 bins for Mattes mutual information and linear interpolation. Sample roughly 110,000 points per level up to a fraction of 0.85, with one worker and separate seeds starting at 26075713. Use one regular-step gradient descent fit per direction. Stop each level after at most 120 iterations with a starting step of 2, a minimum of 0.02 and a relaxation factor of 0.6. Reversing the images initiates a new fit. For each pair, apply both transformations in turn to the display center and six axial offsets of 40 mm. Report the largest return displacement. A missing transformation or displacement over 3 mm sets a warning. This checks consistency only. Two incorrect transformations can agree.

### Compare and audit

The [region calculation](../../cortex/study/paired_regions.py) keeps the estimated and traced masks on their respective original grids. Transfer each estimated mask to the manual grid using the forward transformation and nearest-neighbor sampling. A prediction extending beyond the reference field makes the result unavailable. Count only intersections on matching sides. Pool counts over sides before computing the bilateral Dice coefficient. Divide the intersection by the manual count for the fraction covered and by the transferred count for the fraction inside. Compute relative volume differences on each structure's own grid using the physical voxel volume.

On the same records, use the inverse of the **forward** fit to measure overlap in the other sampling direction. Also apply the six fixed offsets of ±2 mm in physical coordinates. Compare mean, minimum and maximum across the shifts for people with all six results. Show each shift individually. A shift is never used to improve the fit.

The [cohort calculation](../../cortex/study/paired_comparison.py) gives the mean across usable people for each field, and the mean within-person difference on available pairs. For each measure draw 10,000 samples with replacement of the same size, keeping pairs together. Take the 2.5th and 97.5th percentiles. In addition, compute the lowest and highest possible Dice means over all 20 people by setting only missing values to zero or one. For the difference, retain the known side of an incomplete pair and complete its missing side at each extreme. These ranges answer a missing-data question, separate from sampling uncertainty.

The [audit](../../cortex/study/paired_anatomy_audit.py) reads the original mask files, converts the axes separately and enumerates destination centers. It looks up source membership by index without the original resampler. Check all counts, physical volumes, failed comparisons, and the 21 measures in each of three analyses. Recompute intervals using resampling frequencies and sorted means. Verify the signed-difference limits by subtracting the separate field limits in opposite directions.

The synthetic exercises include reversed axes, rotated grids, deliberately changed inputs, missing fits, known translations, loss at the image boundary, and different voxel volumes for the same physical structure. Keep each original warning and failed case in the flow even if a conditional subset looks stronger.
