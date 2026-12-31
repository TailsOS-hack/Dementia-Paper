# Reconstructing the neighborhood inputs

**Correction to the independent verifier, 31 December 2026 UTC.** During verification of [WHV-L13](neighborhood-study.md) the original reconstruction stopped on a strict array comparison. The training and repeat files had already been frozen. This change concerns how we check the inputs after fitting.

## What happened

Each reduced cell is the mean of eight stored single-precision values. The [training operation](../../cortex/study/neighborhood.py) reduces three axes at once with a double-precision accumulator, then stores a single-precision result. In this environment the shortest, contiguous axis is reduced first. The [original check](https://github.com/TailsOS-hack/Dementia-Paper/blob/0ac52e458687519e29ea55679ddfc123ad877019/cortex/study/neighborhood_audit.py) added the same eight terms in sequence. Two floating-point addition orders can land on different sides of a rounding midpoint.

In the diagnostic comparison across 258 eligible scans, 3 of 84,541,440 reduced values differed. In each case the two values were adjacent single-precision numbers. The largest absolute difference was 2.98 × 10⁻⁸. Grouping the values in a fully balanced tree also produced three differences, at other positions. Both comparisons used every input voxel.

## How to reproduce the audit

The [revised verifier](../../cortex/study/neighborhood_audit.py) adds the two adjacent columns at each of four explicit offset pairs in double precision. It then accumulates the four sums in order. A cell in any channel that differs from the frozen result still stops verification. The code also records the original serial comparison and checks each discrepancy against a separately summed mean and a roundoff bound. The bounds are diagnostics only. They cannot excuse an inequality in the primary reconstruction.

Use the [execution steps](neighborhood-training.md) and run `python -m cortex.study.neighborhood_audit "$PRIVATE"` with both prior sealed runs available. The output counts each common input once and requires the same rounding summary on the second run. The audit also checks the independent network evaluations, signed fields, perturbations, calibration records, and paired estimates. Fitting, preprocessing for the model, scores and decision rules are unchanged.

Two [synthetic midpoint tests](../../tests/whole_volume/test_neighborhood_report.py) distinguish a serial sum from the ordered pairs and from a balanced tree. They also require the audit to reject a deliberate one-step change in a frozen value. Check the reduction order again when porting this experiment. A different array implementation, layout or arithmetic environment may require separate verification.
