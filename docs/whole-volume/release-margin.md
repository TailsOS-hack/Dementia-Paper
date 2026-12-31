# WHV-L17 · Distinguish a missing measurement from a missing flag

**Post hoc verification correction, 31 December 2026 UTC.** The [two searches](release-review.md) agreed on every flagged pair and every tested grid size. The subsequent physical check stopped. The first implementation at `7fd2dd345bb9dac6470d9b4914340fe848f659cf` assumed that any flag absent from the trimmed list meant the trimmed comparison had been impossible. That assumption was wrong. The earlier [review description](release-review.md) was too restrictive on this point as well. Keep both failed checks and the original results.

The affected pair is outside both study samples. The second search recorded an actual numerical comparison after trimming. Before the correction, a separate inspection confirmed that both arrays had the same constant outer value and the same interior bounds. Their correlation meets the original threshold on the full array and falls below it inside. Both observations are close to the cutoff. They are on opposite sides even before rounding. We will verify that explanation with exact arithmetic before allowing a revised research analysis.

## Required evidence

The [original rule](release-flags.md) requires different dimensions when a comparison was **omitted**. Use three distinct states.

1. The interior dimensions differ. The cross-product was never computed. Require evidence of unequal dimensions and no direct result.
2. The interior dimensions agree and the pair meets the criterion. Require the direct result on both grids and agreement with both flag lists.
3. The interior dimensions agree and the pair falls below the criterion after trimming. Accept this explanation only for the observed full-grid-only pattern outside both planned groups. Require measured results on both grids from the stored second search. Reconstruct the full grid by adding exactly the same constant margins to both interiors, without translation or alignment. Independently confirm both threshold decisions using exact products of the original binary32 samples. An unavailable measurement, unequal margin, unresolved threshold or any inconsistent result stops the analysis.

Compute integer sufficient statistics on each original array and its interior. Show that adding the constant margin terms to the interior yields exactly the original sums, squared sums and paired product sum. Compare the squared centered cross-product with the product of centered sums of squares times 998001/1000000. This implements the same absolute correlation threshold of 0.999. Do not publish input-level measurements. Confirm the algorithm against independent rational calculations on manufactured data.

All flags on either view continue to exclude both endpoints. No threshold, cohort, release content, model weight or prior score is altered. Agreement cannot determine why images match, establish distinct people or resolve conflicting labels.
