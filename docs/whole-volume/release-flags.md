# Review of additional high-correlation pairs

**WHV-L17 · Post hoc integrity review, 31 December 2026 UTC.** The [first search](release-comparison.md) returned additional high-correlation pairs without identical canonical arrays. The required agreement between canonical and transformed matches failed. A trimmed view did not reproduce every full-grid flag. The original strict check remains unchanged. These exceptions trigger the investigation specified in the [amendment](release-integrity.md). The revised outcome analysis stays on hold.

## Information available at this step

Before this review, a numerical inspection established that the additional pairs had nonidentical arrays on matching physical grids. The original full-array criterion was met. The pairs appeared outside both planned analysis samples and included records used only for integrity checks. No pilot image was implicated by the new flags. This is a statement about image contents and study membership. Clinical diagnoses and identity cannot be inferred. No original decision is changed by the size or direction of a measured model effect.

## Second search

Keep the original threshold, all 619 images and the two views. Use a separate implementation of the constant-margin crop and a second orthogonal projection. Sum the centered array within disjoint complete 5 × 9 × 7 boxes instead of the original partition. Omit incomplete margins only for the lower bound. Divide each sum by the whole-image norm and the square root of the number of voxels in a box. The Euclidean distance after this projection cannot exceed the distance before projection. Check both signs and retain the original numerical buffer. For every pair not ruled out by that bound, compute the Pearson coefficient by accumulating the centered products directly in blocks of planes. Reject ambiguous cases at the numerical boundary.

Require agreement with the first search on the complete flag list for each view, compatible sizes and the total number of candidate pairs. A pair flagged only on the original extent must still have a verified full-grid match and a documented explanation for the other view. No image is registered to another. The comparisons do not rule out other transformations or repeated visits.

## Release conditions

- Repeat the independent release, canonical-array, byte and prior-source checks. Keep every identical pair on the exclusion list. Require the two transformed searches to recover the identical pairs in both views.
- For every additional pair, verify the absence of identical canonical arrays and check both records against the actual planned rosters. Require matching physical geometry, a direct high-correlation confirmation, disjoint endpoints and a pair outside both planned samples. A pilot overlap, an additional match involving a planned record, or another unresolved mismatch stops the revised analysis. An omitted cropped comparison requires verification that the trimmed dimensions really differ.
- Keep these additional records unavailable for future use pending provider clarification. They already have no modeling role. This review cannot decide whether related source records refer to the same participant. Never relabel them, pool them as unique participants or disclose record-level information.
- Preserve uncertainty in the original results. Any revised analysis must require a separate validated review record. An independent custodian must resolve the provenance issue before any submission or clinical interpretation.
