# A classifier at its numerical boundary · WHV-X3B

**Post hoc amendment after a failed replay.** The original [X3 design](centering.md), code and historical pilot remain unchanged. This record specifies the rerun before calculating the split summaries. It cannot make the original all-case audit pass.

## What stopped X3

The initial run checked the 11 historical validation cases and 31 of 32 training cases. It stopped at a check that the current single-case prediction matched both the stored score to within 0.000001 and its decision exactly. A subsequent diagnostic check found a single disagreement among the 32 training records. Its stored out-of-fold score equaled the cutoff exactly. Among the 32, the largest absolute difference between the single-case PyTorch score and the stored score was below 0.00000041. Taking the mean of those single-case member outputs and applying calibration in double precision also yielded one disagreement.

The original estimation used held-fold batches of up to four, a double-precision mean, calibration and a search including observed training scores. Equality is positive by definition. Explanation uses one volume, single precision and the already frozen rule. Floating-point changes can cross an exact tie. Moving the cutoff, rounding, deleting the record or choosing a new tie direction would change the study.

## Diagnostic repeat

- Reproduce **every** original out-of-fold member logit in the same batch order, with identical stored weights and four CPU threads. Require exact equality for all 96 and their calibrated scores. Recheck all 11 stored signed validation maps. Keep the model lock intact.
- For each original group compare the stored score, single-volume explained score and independent NumPy score in all three pairs. Count all changes, changes at an exact tie and changes elsewhere. Report absolute maxima. Cross the two sources of member logits with the two calibration arithmetic paths, holding all fitted values constant. Explicitly require the single-case PyTorch pathway to reproduce the explanation score. No classification metrics are re-estimated.
- Keep all X3 tolerances, data, map definitions and summaries. Apply the numerical gate separately to each **entire** pre-existing split. Any decision change anywhere in a split or failure of the original tolerances withholds all map comparisons for that split. Preserve numerical diagnostic counts. A broken lock, failed stored-field replay, incorrect alternative decision or non-reproducible original computation halts the analysis. Any passing result remains an exploratory, same-team, post-failure analysis.
- Do not use a map as evidence of disease localization, do not update the app, and do not redefine a completed result. The confirmation study will need to specify a single end-to-end numerical path and a prespecified treatment of scores near its threshold before inference.
