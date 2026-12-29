# WHV-T2 · from a checked encoder to six research classifiers

This [predefined exploratory comparison](transformer-study.md) uses the [L1 development allocation](brainlat-development.md) only. Read the [conditions of use and checkpoint instructions](../../cortex/README.md#research-only-3d-transformer-comparison). No T2 image, classifier, model file, output or clinical record is supplied here. Neither rights to commercial use nor clinical clearance follow. Retain all study artifacts privately.

## Order of operations

Start with a verified whole-volume study checkout, isolated environment and the original private files. Preserve the [P1 input checks](../../cortex/README.md), both [development copy screens](center-copies.md), [original segmentation fields](center-planes.md), [L1 fits](center-execution.md) and attached receipts. Store the locked public template locally in the ignored paths as described in the viewer build instructions. The study verifies both the MNI file digest and the 3D label identity. Do not substitute a reorientation, alternate template, person or changed atlas. Verify the encoder with the command in the README before any contextual MRI calculation. Keep the random control separate.

1. [Project](../../cortex/study/transformer_input.py) all 281 records. Retain rejections from earlier steps. For every usable volume, check original coordinates, template landmarks and conservation, then compute all patch tokens on the CPU for both encoders. Summarize in double precision. Retain only the four pooled vectors with checksums and technical information under the protected root. Suppressions due to placement, field of view or tissue requirements keep the original denominator. Numerical, source or implementation errors stop the run separately.
2. Use the same method and a separate source archive and environment to replay the entire projection. Check identity at the original 1 mm label field or native projection, target image, local patch weights, every contextual patch, four pooled vectors and complete disposition. The replay reads the same physical inputs, label fields, reference and two local weight files. Keep each attempt within one study directory. Do not overwrite incomplete or inconsistent records after a failed check.
3. [Fit six methods](../../cortex/study/transformer_head.py) in each of seven training partitions, including a full research refit. No population mean, spread, demographic weight, training loss, scaling or operating threshold for a held-out comparison uses observations from the omitted center. [Save the 42 fits](../../cortex/study/transformer_fit.py), with scores **only for people outside each respective fit**. Calibrate using four sets of reciprocal predictions, including the outer predictions used for the full refit. The in-sample accuracy of that refit is never calculated.
4. Verify the printed digest against the first model lock and preserve it independently before rerunning the fit. Require equality of every coefficient, scaling vector, omitted-group score and calibration. Use the original two-center training pairs only for the evaluation at the third center. T2 and L1 share people and data preparation. Do not treat these comparisons as new validation cohorts.
5. [Run the report](../../cortex/study/transformer_report.py) after completing the L1 clinical summary. The comparator fits must reproduce the earlier estimates and draws on the original and age-restricted samples. T2 uses the identical participant order. Recompute raw rankings and primary, balanced and zero-logit confusion counts directly. Check shared-coverage and complete-denominator results side by side. Report unavailable estimands when either class disappears from a required sample. Preserve no-score cases as errors at an available decision threshold. A missing cutoff is a failed policy, without defined performance.

## Verifying the optimizer

For the stability penalty, each row of a contrast matrix is the difference between weighted mean feature vectors from a pair of training groups for one class. The intercept cancels. With q rows, multiply each by the square root of n/(4q). Half the squared norm of the resulting vector of logit differences implements the prespecified n/8 multiplier on the average squared difference. With a single group the matrix is empty and Stable must equal Joint.

The constrained optimizer uses a fixed diagonal change of coordinates. We compute a second gradient by explicit sums and check the largest projected component is below 0.0001 in the original units. The logistic and stability losses are convex. Replacing both by their tangents at the solution while retaining the exact diagonal coefficient penalty supplies a global lower bound up to numerical precision. Given a full gradient g and a positive diagonal penalty h, the minimizing step per coordinate is −g/h, clipped at the negative of the current coefficient if it is constrained to be nonnegative. Sum −g times the step minus h times half the squared step. Require this estimated upper bound on remaining improvement to be below 0.00000001. This numerical check concerns the fitted objective alone. It cannot guarantee useful predictions. Fit the five-term comparator again using the earlier independent optimizer and verify agreement.

## Reproduction sequence

Use a fresh output location and two source trees from the same revision. The reference and verified parameters stay local. `STUDY` names the private root. Run commands marked for the second checkout there, with its own installed environment. Use the absolute location of the same `STUDY` directory throughout.

```sh
umask 077
python -Werror::RuntimeWarning -m cortex.study.transformer_input "$STUDY"
# Second checkout
python -Werror::RuntimeWarning -m cortex.study.transformer_input "$STUDY" --repeat
# Original checkout
python -Werror::RuntimeWarning -m cortex.study.transformer_fit "$STUDY"
# After comparing the digest and confirming that this receipt is new
test ! -e "$STUDY/transformer-training-selection.sha256" &&
  install -m 400 "$STUDY/transformer-training/lock.sha256" "$STUDY/transformer-training-selection.sha256"
# Second checkout
python -Werror::RuntimeWarning -m cortex.study.transformer_fit "$STUDY" --repeat
# Original checkout, after the L1 clinical result is fixed
python -Werror::RuntimeWarning -m cortex.study.transformer_report "$STUDY"
```

Compliance with the [source terms](brainlat-development.md), enrollment independence, reference standards, performance across sites, and availability of protected data for formal replication require separate review. This run does not replace or alter any clinical study gate.
