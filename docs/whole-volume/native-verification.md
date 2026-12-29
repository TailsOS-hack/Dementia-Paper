# Checking the original-MRI intervention

**Scope.** Supplement to [X2](native-occlusion.md) recorded on 29 December 2026 UTC while edits were running and before examining the first outcome comparison. Some source images and interventions have already been processed. These are verification and interpretation checks only. Retain every original contrast, exclusion and interval. No additional clinical subject, fit, label or intervention is introduced.

## Can the processing pipeline itself change the result?

Reprocess the unedited source volume through the same path as an edit, beginning before intensity conversion. Require all original segmentation labels, model channels, grid locations, coverage, signed fields, decisions and scores to match. A disagreement interrupts verification. Keep the original result and report the discrepancy before any change. Test the unchanged input for all 11 historical validation people, including any who lacked a usable target. The same software and hardware are used.

Rebuild both blur strengths and all three masks on the available target cases. Compare independent nearest-grid indexing with the spatial reslicer, including alignment, boundary conventions and disjointness. Verify edited array digests, saved matching and intensity summaries, fixed-label predictions and unchanged tissue channels. Check direction, magnitude and threshold crossings in the full-path records. This does not recalculate a second fresh segmentation of each altered image.

## Are the interventions comparable?

Report mean fractions of intracranial volume selected, actually changed and effectively weighted by the taper. For each person divide the sum of absolute intensity changes by the number of original foreground voxels and by the original white matter minus ventricular fluid intensity anchors. Use both source scales from the study preprocessing. Report the paired difference between the highlighted and control edits on this standardized scale. This measures the strength of an intervention. It cannot remove confounding by local tissue composition, geometry or artifacts. Do not divide a predicted effect by this dose or adjust away an observed difference.

## How much does resampling matter?

Recompute the paired score contrasts from their stored condition scores, pairing by participant and preserving failures. Verify the saved 10,000-draw summaries and report the number of valid pairs. For the main 3 mm full-processing comparison of highlighted and random blocks, enumerate the exact empirical distribution of the mean of n paired differences drawn with replacement from those n people. Assign each vector of n nonnegative counts summing to n its multinomial multiplicity. Use integer sums at the shared binary scale of the recorded differences where representable. Report the first values whose cumulative mass reaches 2.5% and 97.5%, the median paired effect, the numbers of positive, negative and tied contrasts privately, and whether all means after omitting a single pair have the same strict sign. A missing case is never a zero effect.

The enumerated distribution checks simulation error. It is conditional on the observed people, model, selected blocks and fixed random match. It cannot account for acquisition diversity, matching uncertainty, selection, model refitting or a population of future patients. No causal or disease-localization inference is warranted.
