# Verifying the paired rankings

**Numerical verification of WHV-P3 and P4.** We added this check before either paired ranking report was available. The original [P3](paired-ranking.md) and [P4](matched-ranking.md) designs, analysis code, outcomes, estimators, intervals and training runs remain unchanged. The new verifier has no checkpoint selection or repair function. An inconsistency stops the verification.

## Reconstruct the paired scores

Use the original 32 training records only. Complete both original reports including their CPU checks. Verify the source versions, receipts, paired assignments and digests again. For each training record, read the two omitted indices and use the locked labels to orient the two scores. This reconstruction uses neither the original pair permutation nor a stored comparison matrix. Require one of each class, all remaining records in the original training set and exactly three seed results for each included arm and pair. Verify that the 48 included 3D comparisons in P4 correspond to the original P3 pairs.

For P4 also reload each of the 144 full-volume checkpoints on the CPU. Require an exact match to both saved combined logits. Use double precision to pool the last feature grid and multiply the learned regional and spatial coefficients separately. Include the bias with the spatial term. Check that the largest absolute error in reconstructing the raw score stays below 0.001 and that using the recomputed terms gives the same aggregate results for each component. These two terms share a fitted network and need not represent independent information.

## Refit each of the six controls twice

The original control optimizer can emit floating-point status warnings in matrix products on the development machine. This occurred in earlier pilot work and again while testing this verification on artificial features. A warning alone does not establish whether the reported rankings are sound.

1. Reconstruct acquisition, tissue, age, age with recorded category, mask and exterior image features. For the last two verify the original coarse cell averages against separate double-precision sums. Apply the existing training-only centering, scaling and logistic penalty to the same 30 records for every opposite-class pair.
2. Record matrix multiplication warnings in the original comparator, retaining the category and the number of affected fits. Stop for any other diagnostic in that calculation. Run the [explicit-sum version](../../cortex/study/numeric_audit.py) of the original limited-memory optimizer. Recompute the two logits without accelerated matrix products.
3. Fit an independent [Newton model](../../cortex/study/ranking_recheck.py) with second derivatives and backtracking. With the intercept as the last column of X, predicted scores p and penalty diagonal D, use the Hessian Xᵀ diag(p(1 − p)) X + D. Require a maximum absolute gradient below 0.0000000001. Keep the same positive penalty on the intercept as in the control fit.
4. Require all scores to be finite. Divide absolute score errors by the larger of one and the absolute original logit. Require maxima below 0.00001 for the arithmetic replay and 0.0001 for Newton. Require **identical pair votes including ties** on each of the 231 pairs for all six controls, even when score errors are small. Record both maximum absolute and scaled errors. Do not treat unchanged arithmetic as independent validation of a classifier.

## Recheck the intervals and the choice of controls

Rebuild all paired summaries, counting ties as half. Also check all three seed results, disagreements, differences and ranges when one participant's comparisons are removed. Recreate the two random streams of participant draws. For each draw, form the sampled rectangular grid and count the occurrence of each cell with a histogram of its linear index. Use those counts to compute concordance and paired contrasts, rejecting no-edge draws from interval calculation and recording their number. Check each percentile against the original 10,000-draw results.

The main P4 implementation uses dynamic programming over cases and occupied controls. An independent sparse bipartite graph calculation checks the maximum number of disjoint pairs. Then explicitly list every assignment of that size, choosing at most one case for each control and checking that each case occurs at most once. Compute the sum of absolute age gaps and every vote and contrast for each assignment. Recover the closest subset afterwards. Require exact agreement on counts, means, minima and maxima across all assignments and again across this subset for all three age limits. A range across assignments is a sensitivity result. It is distinct from uncertainty under resampling people.

## Local command

Use the original verified environment, with both reports already present.

```sh
umask 077
python -Werror::RuntimeWarning -m cortex.study.ranking_verification "$STUDY"
```

The [verification entry point](../../cortex/study/ranking_verification.py) records an aggregate receipt and the [tests](../../tests/whole_volume/test_ranking_verification.py) use only artificial data. Keep all pair assignments, records, labels, model parameters and score matrices private. The verification does not inspect historical validation images or any independent evaluation cohort.
