# Reproducing the three neighborhood fits

Read the [design and limits](neighborhood-study.md) first. This is an additional development experiment. It has no path to the sealed clinical assessment. Run only with the approved private [L1 inputs](center-training.md), both completed L1 training executions and their separate selection receipts, the archived [coverage check](center-planes.md) and the matching local scientific environment. Keep the private working directory outside the repository.

## What changes between the conditions

All three models have 737 learned parameters. The same five-measurement regression, separately fitted for each training subset, gives the initial logit. Restore and independently refit every regression, including the centering and scaling, and check its original scores on each omitted group. Recheck all image file contents against the recorded digests. Require the same failures and source-plane coverage.

Average each 2 × 2 × 2 block in double precision. Retain a 32³ grid in single precision. Form local sums by applying three one-dimensional three-cell sums with zero padding and subtracting the center. The order-independent condition uses the total minus the center. Do this separately for the signal, occupancy channels and their squares, all in double precision. Store the context values in single precision. Check the contribution of all source planes to the integrated grid separately from these local summaries.

A single draw per record per epoch scales both signal and mean. Its square scales the second moment. For Labels all three multipliers are zero. Split the L1 permutation into the same nearly equal batches, with a maximum of eight records. Fit in single precision. Evaluate the new fitted layers on the CPU in double precision using the saved parameters and single-precision inputs. Reuse the original E scores exactly, including their existing ensemble arithmetic. Average three learned corrections in double precision with compensated summation before adding J. Retain failures for both calibration and evaluation.

## Sequence

In the commands below, PRIVATE stands for the authorized local study directory. The first pair runs in the primary checkout. Run the second pair from an independently extracted archive of the same revision and a separately installed environment. Keep the numerical versions and device unchanged. The MPS backend uses the local Mac. CPU is available for a different reproduction but cannot be mixed into a run.

1. Run `python -m cortex.study.neighborhood_train PRIVATE --device mps`, then `python -m cortex.study.neighborhood_lock PRIVATE seal`.
2. Independently recompute the SHA-256 digest of `PRIVATE/neighborhood-training/lock.json` and check it against the adjacent `lock.sha256`. Copy the verified text without replacement to `PRIVATE/neighborhood-training-selection.sha256`.
3. Run `python -m cortex.study.neighborhood_train PRIVATE --device mps --repeat`, then `python -m cortex.study.neighborhood_lock PRIVATE repeat`. Repeat the digest verification for `neighborhood-training-repeat` with a separate `PRIVATE/neighborhood-training-repeat-selection.sha256` receipt.
4. Run `python -m cortex.study.neighborhood_lock PRIVATE compare`. Preserve the comparison, including any difference. Fit statistics are training diagnostics. Only the subsequent omitted-group analysis can estimate performance on these development sources.

Synthetic checks in `tests/whole_volume/test_neighborhood_training.py` exercise both summary calculations, original block accounting, all nine denominators, empty tissue, gain, baseline isolation, unavailable inputs, shuffled views, loss arithmetic and a short training round trip. They do not measure diagnostic performance.

## Independent spatial checks and interpretation

After both fits have separate receipts, run `python -m cortex.study.neighborhood_report PRIVATE` followed by `python -m cortex.study.neighborhood_audit PRIVATE`. Preserve the signed fields privately. A numerical failure or a missing model stops the run. No replacement evaluation is performed on the reserved test.

For an activation a at cell i and feature c, let p be the nine sets of normalized occupancy weights and W the final 9 × 8 coefficient array. Sum a(i,c) × p(r,i) × W(r,c) over r and c at each position. Average this signed field over the three seeds. Sum the field and add the mean fitted intercept and J. Check agreement with the frozen raw ensemble logit within 10⁻¹⁰. Compare analytic derivatives with automatic differentiation and independently evaluate the head. Direct effects on the pooled score can depend on information from other cells. The field neither identifies causal voxels nor includes the effect of J.

On each accepted omitted-group scan, keep 32³ spatial values per arm. Index i on this grid corresponds to 2i + 0.5 on the previous grid. Verify every point against the midpoint of its source block and again against the mean of the eight physical centers. Record positions in millimeters, with axes superior, anterior, right. Never display signed values as a disease probability.

- Permute the spatial axes to third, first, second and reverse the first and third output axes. Keep all channels together. Separately scramble the positions of occupied cells, leaving their support unchanged. For Set also permute all cells. Use the same two permutations for both repetitions with the generator initialized by 691313 and the roster position. Require each seed to preserve its score within 10⁻⁶ for the axis operation and both Set permutations.
- Multiply the direct intensity by 0.85 and by 1.15 after integration and recompute all moments. Labels must be exactly unchanged. For each manipulation record the signed change, absolute change and crossings of the raw zero rule. No fitted cutoff is moved.
- Reconstruct every inner and outer prediction using eight explicit source offsets, a 26-position neighborhood loop and an independent implementation of the two-layer network. Recreate all changes of inputs and all paired estimates. Retain original E and J reference estimates exactly. The duplicated experiment uses the same authorized inputs and methods. It checks reproducibility on this machine.

After the corresponding L1 technical checks, run `python -m cortex.study.neighborhood_technical PRIVATE harmony` and the same command with `motion`, then `combine`. Use the prior volunteer pairs and their failures. Recompute J from the complete 64³ tissue sums. Probe only all-source fits. Check both training repetitions against a second inference calculation, and reconstruct person-level averages, source counts and paired estimates independently. The across-scanner test and each of the two movement comparisons must all meet the specified drift criterion in both executions. No volunteer is assigned a disease label.
