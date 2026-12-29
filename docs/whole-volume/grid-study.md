# WHV-L5 · Does 3D shape add information that survives a change of image grid?

**Exploratory development protocol, 29 December 2026 UTC.** Written during L1 preparation after examining prior pilot results, the BrainLat intake counts, the method literature and software that records anatomical labels. No BrainLat morphometric feature, L1 model result or L2 volume comparison informed this plan. Run only on the protected [L1 participants](center-training.md) after the [copy checks](center-copies.md). Use the original [L2 geometry receipts](center-space.md). No additional MRI inference, enrollment, new diagnostic category or change to the locked studies or application.

## Question

A volume cannot distinguish two structures of the same size and different shape. Prior work studied [hippocampal shape in classification](https://doi.org/10.1002/hipo.20627), [later dementia in an initially unaffected cohort](https://doi.org/10.1002/hbm.22333) and [combined imaging features](https://doi.org/10.1016/j.nicl.2016.11.025). A [clinical feasibility study](https://doi.org/10.1007/s00330-021-08503-7) cautions against ignoring failed measurements. These are different populations, methods and endpoints. No published classifier or original source cohort is being reproduced.

The 1 mm anatomical grid and its projection into the acquired MRI space represent the same segmentation in two ways. Estimate whether adding a small set of shape descriptors to the five regional measurements changes out-of-group performance, and whether accounting for both representations during fitting changes prediction stability. This is a test of representation sensitivity conditional on one segmentation. It cannot establish scan–rescan reproducibility, true boundaries or biological atrophy.

## Treat each occupied voxel as a solid

Use all labeled voxels. Analyze left and right hippocampus and amygdala separately in each representation. Validate the identity, affine transform, label set and original-grid projection against both earlier receipts. Use the true volume per voxel and all three spatial basis vectors. The affine maps voxel **centers** to millimeters. For the verified fields, the first, second and third axes of the label array correspond to the first, second and third columns of the stored affine. Apply no additional axis reversal. Verify the convention with an oblique nonsymmetric phantom.

For a label with n voxels let A contain the three physical voxel vectors. With population covariance of the integer voxel indices i, use

```text
volume = n |det A|
C = A (cov(i) + I/12) Aᵀ
```

The second term integrates uniform mass inside the full unit cell. Splitting each voxel into identical smaller cells representing the same solid must leave both quantities unchanged. A calculation using centers alone loses this property. Check subdivision analytically and with phantoms. A different nearest-neighbor projection need not preserve the same solid.

Let d₁ ≤ d₂ ≤ d₃ be the positive eigenvalues of C. Use three continuous shape features per structure.

1. Half the natural log of d₂/d₁.
2. Half the natural log of d₃/d₂.
3. The natural log of the ratio of volume to (4π/3) × 5^(3/2) × sqrt(det C). This denominator is the volume of the uniform ellipsoid with the same covariance.

The first two features measure elongation along the principal axes. The last measures how fully the solid occupies the volume of its equivalent ellipsoid. It does not require the structure to be connected or contained inside that ellipsoid. Average each feature over the two sides of one structure, giving six shape features. They are invariant to translation, axis reversal, rotation and common physical scaling of the **same solid**. The final feature is also invariant to an invertible linear transformation. These properties do not apply to a new MRI acquisition or segmentation.

Each volume ratio in item 3 is at most one. After centering and making C the identity, the mean squared radius is three. Among sets of fixed volume, the centered ball minimizes that mean. This follows by replacing excluded interior points with the same volume of exterior points at greater radius. For a ball of radius r the mean is 3 r² / 5. Thus r cannot exceed sqrt(5), giving the bound after undoing the linear transformation. Verify it numerically.

## Preserve the population

Retain 281 planned participants in three groups and every L1 failure. Use one scan per person and the unaltered grouping, class definition, technical criteria and earlier exclusions. If any of the four structures contains fewer than ten voxels in either grid, withhold **all** new methods for that record. This is a numerical support rule without clinical validation. Keep the original L1 scores for the original comparisons, including on any additionally rejected record. Report eligibility and class counts, every failure category and a common-coverage comparison. Never repair a label or substitute a contralateral measurement. A mismatch of code or identity, nonfinite feature, or failed covariance check is a software error that stops the study.

The first five features are the original [directional quantities](structure-training.md) evaluated on the relevant grid. Retain the 0.000001 floor on the hippocampus plus inferior horn fraction. Compute all tissue fractions relative to labeled intracranial volume. Verify these fractions against L2. The primary input grid for L5 is the **native** acquisition grid, as for L1. The second representation is the 1 mm field. The original Besga records have identical grids and must have identical features and scores.

## One comparison of shape, one of robustness

Use the seven L1 group training sets with the same reciprocal inner procedure and omitted-group calibration. Use the same training-only age overlap, within-center class weights and square-root center weights as L1 J for all models. No site, demographic or scanner field enters the classifier. Use unweighted training means and population SDs on the native grid in each training subset, including only eligible records. Use an SD floor of 0.0001 and z to 2 tanh(z/2) for each term, keeping that transformation for both grids. No fitted statistic can use an omitted group.

| Readout | Input | Objective |
| --- | --- | --- |
| Volume | Five directional quantities | Native logistic loss |
| Form | Five quantities and six shape terms | Native logistic loss |
| Guard | Same eleven terms | Smooth approximation to the larger of the two losses for each person |

For each method sum the per-person loss multiplied by the training weight. Add half the squared coefficient norm with penalties 0.01 on the free intercept, 2.5 on the five directional slopes and 6 on the additional six coefficients. Require nonnegative directional slopes. Give the shape coefficients either sign. Use double precision, analytic derivatives, an independent objective calculation and a projected gradient bound. There are 21 fitted models. No selection over penalties, subsets, folds or features.

For Guard use log((exp(8u) + exp(8v))/2)/8 for the participant's two logistic losses u and v. Evaluate stably. This loss lies between their maximum and that maximum minus log(2)/8, and agrees with ordinary logistic loss if the two inputs are identical. It emphasizes the more difficult representation without counting a person twice. Compare results with the same weights and original calibration on each grid. No individual uncertainty interval or rejection rule is derived from these two endpoints.

## Locked evaluation

Calibrate each original score and set cutoffs only from native inner predictions. Use all three decision rules, including the primary 90% sensitivity target, failed decision policy, ranking and calibration summaries of L1. Freeze both grids' logits, the native decision policies, optimization records and input receipts before computing any summary. Recompute all features and refit under a separate checkout. Require exact agreement of features, fitted parameters, held-out predictions, calibration and decisions. Require numerical agreement of loss and derivative calculations using a second implementation. Keep every measurement, score, label field, model and index private.

The principal descriptive contrast is Form minus Volume in native balanced accuracy with equal group weights. Report projected and original performance on the common planned denominator. Secondary comparisons include Guard minus Form, Guard minus Volume, Form minus L1 J and Guard minus L1 V. Show the original L1 reference on the common L5 subset separately. Report both scoreable-only ranking and failure-inclusive class rates. For the stability question use the two BrainLat groups with equal weight. Compare Guard minus Form in mean absolute change of calibrated score under projection and show both directions of decision change, paired counts and coverage. Include all three groups separately and the equal-group summaries. Constant calls can be stable.

Use 10,000 paired participant bootstrap draws per group and class with both grids attached, retaining L1's separation of exploratory estimates and technical checks. Report descriptive 95% percentile intervals conditional on the fitted models and groups. Use no new tuning, clinical test, confirmatory significance assessment or application change. Prioritize shape for further independent research only if the principal difference has a lower limit above zero, no loss of coverage or discrimination and no collapse to one class at any group. A stability claim for Guard requires a negative upper limit for its stability contrast, no decrease in native balanced accuracy relative to Form and the same coverage and collapse checks. Retain all negative results. Even success cannot meet the original study’s clinical and precision requirements here.
