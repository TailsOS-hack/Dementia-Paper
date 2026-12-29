# WHV-L8 · when estimated tissue reaches an image boundary

**Exploratory technical investigation, 29 December 2026 UTC.** Specified after observing margin warnings and the class-specific intake counts during [L1](center-training.md), before calculating any boundary measurements below. It does not alter the fixed screen, recover failed inputs, supply missing predictions, or select a model. No clinical test, disease prediction, additional acquisition or reidentification is required. Results apply only to this development workflow.

## Why check the warning?

The unchanged [source-grid check](../../cortex/geometry.py) rejects a scan if estimated intracranial tissue occupies at least 180 mm² on any of its six outer faces. We will measure how the area rule responds to known losses from an estimated tissue field. A mismatch can arise from an insufficient field of view, post-processing or a segmentation error. There is no reference annotation of actual truncation. Do not estimate clinical sensitivity, specificity, or a new cutoff for the warning from this study.

## Reference calculation

1. Use the complete [L1 roster](center-intake.md). Leave all intake exclusions intact. Take the original source-grid labels and physical coordinate frames for accepted scans from the [verified capture](center-planes.md). For margin rejections only, rerun the original segmentation on the same unmodified image with the same CPU method. Confirm that the unchanged processing path rejects it for the recorded reason. Never invoke a classifier on a rejection. Stop if any reason differs. Count all other rejections separately.
2. For all six faces calculate the area of every label using the in-plane cell spacing of the original array. Use the existing calculation of voxel volume divided by the corresponding axis spacing. Also evaluate the product of the two in-plane column lengths. Separately calculate the norm of their cross product to check sensitivity to any residual shear. Verify the counts by a second calculation. Derive closest anatomical directions from the affine. Label oblique directions as approximate.
3. Describe which faces reach the threshold, and whether the maximum-area face contains predominantly brainstem, cerebellum, cerebral tissue, fluid or other labels. Treat direction or tissue ties explicitly. The area of a boundary label is not the volume lost. Compare the entire intracranial field with the eight regional measurements used by the original 3D network. The estimates share the segmentation and can share its errors.
4. Retain the entry denominators. Describe the patient pathway by class with separate numbers for exclusions at intake, at the image boundary and for other technical reasons. Compare the maximum attainable whole-process class rate with the rate conditional on eligible intake. No scores are imputed. These limits do not justify changing the population.

## Fixed-label challenge

For each originally accepted scan, separately truncate along the six physical directions at three depths. Remove as few complete planes as needed to remove at least 0.1%, 1% and 5% of all **estimated** intracranial voxels in the original grid. Each direction starts again from the original field. Include surrounding empty planes when counting the removed depth. Do not interpolate, pad, introduce new labels, rerun the segmenter on a cropped field or pass cropped data to a classifier. Evaluate only the area test on the remaining labels at the new face.

- Report how often the new face reaches the threshold, the distribution of actual label loss, and the number of people with zero through six warnings per depth. Summarize directions within each scan before computing overall fractions. The 18 crops from one scan are dependent. Show variation across groups and axes.
- Check that no shallower complete-plane crop met the loss target, that the retained grid is nonempty, and that every simulated label loss plus its retained count equals the original. Confirm that increasing requested losses never decreases removed depth. Check invariance to axis permutation and reversal on asymmetric artificial arrays.
- The initial population was selected by the same warning. Loss on a frozen label map is an artificial geometry experiment. It cannot model changes in estimated anatomy after cropping a new MRI. Failure or success cannot certify the app's ability to detect missing tissue in practice.

## Interpretation and privacy

This is a technical failure analysis for [source eligibility](brainlat-screen.md) and operational reporting. Keep all masks, coordinates, scan keys, face records and participant-level results in the private study area. Limit exposure of small cells. A positive warning still withholds prediction. A negative warning cannot establish full coverage. Independent review needs anatomist judgments on unmodified acquisitions plus prospectively documented failures at new sites, with the rule frozen before use. See the [reference review](clinical-reference.md) and [original protocol](protocol.md).
