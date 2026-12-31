# Numerical copies in the development archive

> **Scope update · 31 December 2026.** This initial review covered the original development selection. A [later comparison across the larger release](release-findings.md) found the same image under conflicting diagnoses. Use the [revised exclusion rules](release-integrity.md) when interpreting these counts.

**WHV-L1D, first pass · 29 December 2026 UTC.** [Plan](center-copies.md) · [implementation](../../cortex/study/center_copies.py) · [exact pixel checks](center-intake.md)

The raw-image comparison flagged one pair. Both records were already in quarantine because they contained an identical image. No additional pair exceeded the review threshold. Most images differed in dimensions, which limits what this comparison can establish.

We verified 436 canonical 3D T1 arrays. The denominator includes all 404 BrainLat AD and control records and 32 training records from Besga. The former include records ineligible for the center study. There are 94,830 possible unordered pairs of records.

| Array representation | Distinct dimensions | Pairs with matching dimensions | Pairs with incompatible dimensions | Pairs needing full comparison | Flags |
|---|---:|---:|---:|---:|---:|
| Full canonical array | 71 | 6,883 | 87,947 | 1 | 1 |
| Without constant exterior planes | 312 | 874 | 93,956 | 1 | 1 |

All 874 pairs with matching cropped dimensions were among those eligible for the first comparison. Overall, 6,883 distinct pairs, or 7.3%, were eligible for either screen. The projection bound ruled out an absolute correlation of at least 0.999 in every eligible pair except the known copy. Full-precision computation recovered that pair in both representations. A synthetic verification compared the screen with exhaustive correlations for padding, scale changes, contrast inversion, lateral reflections and perturbed values immediately on either side of the cutoff.

The comparison on prepared model inputs requires the full L1 preparation receipt and has a different denominator. Even a complete screen on that common grid cannot rule out repeated enrollment, different scans from the same person, transformations below the similarity threshold or overlaps with sealed cohorts. No one was added to or removed from the study by this first pass.
