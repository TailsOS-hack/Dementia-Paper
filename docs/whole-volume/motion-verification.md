# Rechecking the motion comparisons

**29 December 2026 UTC.** This verification procedure was prepared before running the main [R2 motion comparison](motion.md). It adds checks to the existing calculations. All endpoints, models, cutoffs, scan inclusion rules, ordered visits, missing data treatment and estimators remain as defined in the original plans. Healthy volunteer scans can address sensitivity to movement. They cannot establish accuracy for Alzheimer’s disease (AD) or turn a crossing into a diagnostic error.

## Who is counted

The unit is the person. All 148 standard, 141 lower-motion and 147 higher-motion acquisitions enter the flow. Seven missing lower-motion and one missing higher-motion scan leave 140 complete triplets before processing. A person can contribute to one paired comparison without contributing to the other. Registering or displaying an attribution can fail after a successful score. Never discard that score. The separate grade analysis checks whether the original pipeline returns scores on poor images. The experimental quality model has no role in case inclusion.

[Verification code](../../cortex/study/motion_recheck.py) rebuilds the sorted visit sets, checks membership and source digests, and requires the completed [CPU verification](cpu-runtime.md) for R2. It checks the original acquisition order, one file per acquisition and all successful and failed records. It rereads the sources after verification. The receipt includes digests of the code, source index, report and measurement records. It refuses to replace a different receipt. Keep all records, including digests of private files, in protected storage.

## Independent calculation and replay

- **R2.** Replay every available complete input and its original signed AD map with the three frozen E members. Require exact equality of stored map values, scores, decisions, display status and parity error on this host. Repeat the same intensity-only rigid registration with one thread. Recompute tissue Dice, check the 0.85 cutoff, rank centered voxel midranks on the intersection and separately identify the largest positive tenth by partition. Resolve ties by original index. Hold the reported failure reason when an estimate is unavailable. This check reuses the registration optimizer. It is neither independent anatomical annotation nor external validation.
- **[R3](structure-training.md).** Compare E from the six-model replay with the original E scores for every retained record, requiring equal decisions and absolute score errors of at most 0.000001. Recalculate score changes, spread, rates and contrasts for all six models. Replay the first and every tenth subsequent usable acquisition in original order for each model.
- **[P5](slice-weighting.md).** On the same systematic sample, enable the full per-plane checks and reconstruct both models' pooled logits. The score comparison includes all retained acquisitions.
- **[P6](motion-training.md).** Recalculate every available uncalibrated logit with separately summed regional volumes, scalar transformations, coefficients and intercepts. Apply the frozen calibration and cutoff. Check all decisions. Compute sample deviations about weighted means within each resample. A repeated constant has spread zero and no defined standardized ratio. Keep invalid draw counts. Require 95% valid draws to display a ratio interval.

For the four studies, reconstruct participant-level summaries using frequency weights for the original 10,000 draws and linear interpolation between sorted bootstrap values. Check both motion levels, threshold crossings with equality assigned to the upper class, directions, coverage and comparison-specific denominators. Compare numerical summaries to absolute tolerance 0.0000000001. Require identical count values, missingness and decision indicators. The priority indicators in P5 and P6 reuse the original decision rules on recalculated summaries. Neither a positive nor a negative finding changes Cortex.

## Reproduce

Run the [artificial rehearsal](../../tests/whole_volume/motion_rehearsal.py) from the repository root with the study environment. It uses no participant data. It exercises pairing, map summaries and resampling on the original sample sizes, with simulated measurements and a stand-in for registration. The [unit tests](../../tests/whole_volume/test_motion_recheck.py) also exercise exact ties, geometry, failed registration, missing scores, constant predictions and changed fields.

```sh
PYTHONPATH=. python -Werror::RuntimeWarning tests/whole_volume/motion_rehearsal.py
```

Complete each original report before its corresponding check. The other checks require the R2 verification. Wait for the original R3 report before P6. Use a local authorized research workspace.

```sh
umask 077
python -Werror::RuntimeWarning -m cortex.study.motion_recheck "$STUDY" R2
python -Werror::RuntimeWarning -m cortex.study.motion_recheck "$STUDY" R3
python -Werror::RuntimeWarning -m cortex.study.motion_recheck "$STUDY" P5
python -Werror::RuntimeWarning -m cortex.study.motion_recheck "$STUDY" P6
```

Stop on discrepancy, preserve the existing report, investigate the precise cause and document any correction. Do not choose a different operating point or remove a difficult case in response to a discrepancy.
