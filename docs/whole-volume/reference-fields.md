# WHV-X4 · Which information survives a change of reference?

**Exploratory extension specified after [X3B](centering-results.md).** Test the frozen E model without fitting, new clinical labels or a change to the original display. The central observation is that implementation choices that preserve a score can change a map. This is a specific measurement study of a known [limitation of Grad-CAM](https://arxiv.org/abs/1907.10901). It does not claim a general discovery of non-uniqueness.

## Technical samples and controls

1. The main sample is one designated standard-condition T1 per volunteer in [MR-ART](motion.md), 148 before processing. Keep every R2 failure visible. This release was used separately for a quality model. Its E scores and maps have not been used in designing this extension. Never use this sample to estimate dementia accuracy.
2. Analyze the two real-motion conditions separately with their original denominators and report paired changes within people relative to standard. Repeat the comparison descriptively on the previously scored [ON-Harmony](repeatability.md) acquisitions. Average repeated acquisitions within a person before summarizing people. Do not pool releases. The 11 earlier historical validation scans are a bridge to X3B. The 32 original training cases stay excluded from map interpretation.
3. In each case repeat the original E calculation with the original thread count. Check the model seal, correspondence between each stored record and input, and matching scores and calls. Check stored signed maps when available. Monitor all failures. No perturbation, mask change, case substitution, label-based selection or change to the prediction method.

## Equivalent last-layer tensors

Keep the actual convolutional activations and cast the terminal tensors, coefficients and calibration parameters to double precision. Let A(j,v), m(j), s(j) and w(j) be as in [X3](centering.md). Angular brackets denote a spatial mean. Compare the original tensor with four alternatives, each differentiated through its own readout to the same calibrated AD score.

- **Positive scale control.** Multiply each channel by a different fixed factor from 0.25 through 4 and divide its pooled value by that same factor before the original readout. Both signed field and logit should agree.
- **Uniform and foreground references.** Subtract m(j) g(v) from channel j before pooling and omit the original subtraction after pooling. Use a spatial constant one or occupied intracranial fraction divided by its mean.
- **Tissue-specific reference.** For each regional channel set g(j,v) = A(j,v) / ⟨A(j,v)⟩ when its mean exceeds 10⁻¹². If a channel has no such occupancy, use the foreground reference for it and count the fallback. The resulting per-channel map is proportional to the tissue occupancy times its own signed centered term. Its spatial mean still yields the exact centered contribution. This allocates the term over estimated anatomy by construction. It cannot localize a lesion or establish biological importance.

For every input the reference fields have unit spatial mean. Thus moving the subtraction preserves all three logits. At the terminal grid, removing the common positive score derivative and the global pooling factor allows each integrated centered regional projection to be compared with its term in the model. Also check both the total contribution and the coefficient-weighted mean of each channel. Repeat the map calculation by direct differentiation with respect to the alternate feature tensors. Do not use an additive shift applied to the displayed image.

Stop the affected sample on a changed decision, altered archive, nonfinite result, error above 0.00001 for a member logit, above 0.000001 for the probability or original signed map, or above 0.000000001 for double-precision logit identities, centered regional terms or scale control maps. Retain the reason. An absent clinical score or unavailable original map is a flow outcome. Do not impute these as zero agreement.

## Measurements

- **Principal description** Mean Spearman rank correlation of original and foreground-centered signed AD fields on occupancy above 0.1 for the standard acquisitions. This uses all defined comparisons, including cases with too little positive support for a decile. Report the change relative to the uniform reference. Never declare the more plausible-looking rendering correct.
- Secondary comparisons use the tissue-specific and uniform references. Show positive-support eligibility, paired Dice of the strongest positive decile, positive mass outside the comparison mask, and analogous in-mask eligibility and Dice for the predicted target. Also compare the raw in-mask signed sign and summarize the number of changed signs per occupied comparison voxel. For equal-sized top sets report their overlap directly. Use the original stable tie and positivity rules, and count all undefined values.
- Check the sign of each integrated projection against the actual centered logit term. Use the X3B magnitude rule for comparisons of the original. Report the frequency of absent channels and signs as descriptive counts. Use no independent statistics on voxels or terms.
- Estimate two-sided 95% percentile intervals from 10,000 people-level bootstrap resamples for defined mean comparisons, preserving all pairings. Describe the distributions and failure denominators even when map support is rare. The external technical conditions were not sampled to represent a clinical service. This analysis cannot trigger release of a model or a new display.
