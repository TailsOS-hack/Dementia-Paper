# Reproducing the two-grid shape study

Read the [development design](grid-study.md), [source review](center-intake.md), [input checks](center-copies.md), [L1 setup](center-execution.md) and [L2 geometry comparison](center-space.md). Keep the two projections, measurements, IDs, logits, individual decisions and model coefficients in the private study root. This research does not establish a diagnostic indication for Cortex.

## Assumptions checked by the implementation

- The [physical shape calculator](../../cortex/study/grid_shape.py) takes both arrays and their physical transforms from the same L2 record. It verifies the original segmentation and the nearest-neighbor projection. L2 measurements must reproduce exactly. Rejected records never acquire new values. When any structure has fewer than ten voxels, record whether this occurred on the native grid, on the display grid or on both. The failing structure can differ between grids.
- The [paired optimization](../../cortex/study/grid_head.py) uses native training means, population standard deviations and weights. For the smooth maximum, differentiate the logarithm before summing the participant gradients. This is equivalent to weighting the two gradients by the softmax of the two scaled losses. Check a separate signed-margin implementation using hyperbolic tangent, a shifted exponential and scalar summation. The absolute value and derivative discrepancies must both be below 0.00000001. Use the [tangent bound](transformer-execution.md) with the actual nonnegative constraints and separate quadratic penalties. Require a bound below 0.00000001 and a largest projected gradient below 0.0001. Refit the five-variable reference with the L1 solver, requiring a maximum coefficient difference below 0.00001 and a loss difference below 0.00000001.
- The [training procedure](../../cortex/study/grid_training.py) omits the target group from every contributing input statistic, fit and calibration. It fits seven combinations of groups and computes a single native rule for both representations. Report each model at each of the three groups, including any failures. Recreate the measurements from the original fields and refit every model in a separate checkout. A changed result stops the study.
- The [comparison](../../cortex/study/grid_report.py) verifies the L1 and L5 locks and repeat receipts, then reproduces L1 reference statistics for V and J. For every comparison, each participant carries both representations through the same resampling draw. Rejections count against the correct class under an available cutoff. Without a feasible cutoff the corresponding crossing rate and counts are undefined, even when two score arrays are identical. Also give results on joint coverage, retaining the original cutoffs.

## Separate software test

The [synthetic rehearsal](../../tests/whole_volume/grid_rehearsal.py) uses a temporary, empty directory. It generates 36 label fields or rejection records, with 11 valid inputs in each of three groups and an additional shape exclusion. It uses no human data or atlas inference. It replaces only the intake, upstream checks and size assumptions with test fixtures, omits the unrelated historical pilot comparison, reduces each neural fit to one epoch and uses 127 bootstrap draws. Both runs execute on CPU in the same checkout. This exercises the workflow and its numerical checks. It cannot evaluate clinical accuracy or independent reproduction.

Run from the repository root in the study environment.

```sh
umask 077
PYTHONPATH=. python -Werror::RuntimeWarning tests/whole_volume/grid_rehearsal.py
```

## Protected study

Set `STUDY` to an absolute directory outside both checkouts. Use the pinned software. Complete both L1 copy screens and the L2 comparison before new training. Independently check the printed digest and preserve a read-only copy separately from the model folder. Do not overwrite any existing selection.

```sh
umask 077
python -Werror::RuntimeWarning -m cortex.study.grid_training "$STUDY"
test ! -e "$STUDY/grid-training-selection.sha256" &&
  install -m 400 "$STUDY/grid-training/lock.sha256" "$STUDY/grid-training-selection.sha256"

# From a separate checkout of the same revision
python -Werror::RuntimeWarning -m cortex.study.grid_training "$STUDY" --repeat

# From the original checkout after the L1 clinical and reproduction reports
python -Werror::RuntimeWarning -m cortex.study.grid_report "$STUDY"
```

## Reading the output

Form must improve the equal-group native balanced accuracy over Volume with a paired 95% lower limit above zero and no decrease in native AUROC. Guard must reduce the absolute score change relative to Form across the two new centers with an upper limit below zero and no decrease in native balanced accuracy. For both decisions require all draws, no loss of raw or calibrated coverage against J and V in any group, and varied calls under the primary rule in every group on both grids. These conditions identify ideas for further work only. A stable score may still be wrong. The same segmented anatomy appears on both grids, so this experiment cannot measure MRI repeatability.
