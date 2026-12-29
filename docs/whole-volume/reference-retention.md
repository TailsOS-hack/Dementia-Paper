# WHV-X6 · How much positive signal can disappear together?

**Exploratory plan, 29 December 2026 UTC.** We know the historical validation and scanner-repeat [X5 results](reference-bounds-results.md). We have not inspected a retained-mass optimum or a measured-motion heatmap result. The [X5 family](reference-bounds.md) can change the sign of many positions while preserving the predicted score and class exactly in the underlying algebra. Separate choices per position may be impossible to realize together. A positive average contrast with other positions can persist even if the highlighted signal becomes very small. We now ask how much positive signal can remain in the original highlighted area under **one choice shared across all people, positions, scans and model members**.

This experiment studies a limitation of a particular Grad-CAM representation. It changes no parameter, input, classification rule, clinical comparison or app display. It cannot measure the importance of an intervention on an MRI. [X2](native-occlusion.md) addresses that distinct question. [Viering and colleagues](https://arxiv.org/abs/1907.10901) motivated the earlier work on equivalent readouts. No claim of priority for invariance testing is intended.

## Measurement

1. Keep X4 and X5 sample roles, precision, coverage, support mask, exclusion rules, thresholds and ensemble checks. Run only after each sample's X5 report. Use the predicted class direction, the original field O and the original top positive tenth H. If insufficient, record a missing map. Exclude the original training split because of the earlier [numerical failure](precision.md).
2. Write S(v,u) = B(v) + d(v)·u for the direction-adjusted X5 value at location v. All eight components of u lie in [0,1]. A zero uses the whole foreground for that channel's mean subtraction. A one uses its tissue distribution. At any choice, form a single positive field by clipping **after** summing the signed member contributions and interpolating to the input grid. No color scaling, clipping to an upper quantile or per-map normalization enters the comparison.
3. On each eligible acquisition divide the sum of max(0, S(v,u)) over H by the sum of O(v) over the same H. The denominator is fixed and positive. One denotes equal total positive signal in the original area. Zero means it disappeared. The ratio can exceed one. This is neither a fraction of the whole new map nor spatial overlap. A redistribution within H can preserve this ratio.
4. Average ratios over eligible scans within each person, then equally over people. Keep each MR-ART acquisition condition separate. Report all denominators. Keep failed scans out of the ratio and show their counts. A person with no eligible acquisition supplies no ratio.

## What transfers?

Choose u once by minimizing the mean ratio on the 11 reused historical validation scans. Save its eight values and a separate digest of the result **before** computing X6 ratios on the scanner-repeat or motion samples. This is a stress test of an explanation, never a trained classifier or a proposed display setting. The optimum need not be unique. Keep the first best attainable vector from the deterministic procedure and never change it after exposure to a transfer sample.

- The main descriptive estimate is the mean ratio at that fixed choice on the standard-condition MR-ART acquisitions. Give the same results for both motion conditions and ON-Harmony. Compare with fixed whole-foreground and fixed tissue references. Report means and paired differences with descriptive percentile intervals from 10,000 person resamples. Do not optimize in the resamples. These intervals condition on the reference, weights, eligibility, technical samples and earlier discovery work.
- As a secondary numerical limit, optimize a single choice within each sample. Distinguish this in-sample minimum from transfer. State how close the locked choice came to that minimum. Show a lower benchmark allowing a different reference at every position. It need not correspond to any single visualization. Do not give a sampling interval for an optimized value or claim significance.
- Retain the historical result as a demonstration only. Do not treat the three motion conditions, overlapping outputs or multiple scans of the same individual as independent replications. No result determines which spatial explanation is biologically correct.

## Computational check

Absorb the denominator and both levels of averaging into the coefficients. For n selected positions minimize

    f(u) = sum_i max(0, a_i + d_i·u)   with   0 ≤ u_j ≤ 1.

The optimum can lie strictly inside the cube. Exhausting the 256 corners is insufficient. Use a [cutting-plane method](https://doi.org/10.1137/0108053) in eight dimensions. Start with evaluations at the whole-foreground, tissue and halfway references. Add affine lower bounds from positive terms at visited points. Minimize the largest such bound and zero over the cube to propose the next point. The solver is only a way to propose feasible points and weights.

For **any** vector q with entries in [0,1], max(0, t) ≥ q_i t. A lower bound for every choice follows by minimizing the weighted sum over the cube. For any feasible candidate w the optimum lies in the interval

    sum_i q_i a_i + sum_j min(0, sum_i q_i d_ij)  ≤  min f  ≤  f(w).

Use a convex combination of active-set indicators, clipped to [0,1], for q. Re-evaluate both sides with outward rounding, including reductions, independently of the solver's claimed optimum. The certificate concerns the stored double-precision coefficients. It does not certify upstream segmentation, interpolation, normalized coefficients before rounding or validity of a heatmap. Require a gap at most 0.000001 in ratio units. Stop and report failure if the numerical checks fail. Keep all individual coefficients, selected locations and raw fields private.

Compare against direct linear programming with one additional variable per position on small synthetic arrays, including interior minima, ties, all-zero fields and box boundaries. Check interval arithmetic independently on small rational examples. For the empirical readout check all original parity conditions, both named endpoint ratios, the sign direction and support. Verify the fixed choice independently by direct differentiation on the selected layer. All interpretations are conditional on this eight-dimensional family.
