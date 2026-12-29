# CPU memory and worker policy for the remaining technical comparisons

**Execution detail, 29 December 2026 UTC.** This follows pilot timing tests on artificial tiles, before the affected technical assessments. The scan pathway, CPU provider, ONNX graph, 32-bit floating point precision, six intra-operator threads, one inter-operator thread, sequential execution, graph optimization level, tile layout, blending, model, weights, geometry, sampling, subject order and scientific code remain fixed. No application or in-progress study changes. The [technical motion comparison](motion.md), [age assessment](age-training.md) and [age encoder challenge](transfer.md) keep their own methods and original data checks.

## Two runtime settings

In a dedicated serial process, enable the [CPU memory arena](https://onnxruntime.ai/docs/api/python/api_summary.html#onnxruntime.SessionOptions.enable_cpu_mem_arena) to reuse allocated space within one image's session. Keep memory patterns disabled. Set [intra-operator worker spinning](https://onnxruntime.ai/docs/performance/tune-performance/threading.html) to zero. No dynamic work split option. These two settings are restricted to the original verified atlas in separate motion, age and simulated-change commands. No new inference backend. No reuse of a learned activation across scans. Timing varies with other active work and serves only to plan local execution.

The rationale for the checks is empirical. A preliminary timing experiment with other thread and work division settings changed floating-point bytes on a random array. We rejected those settings. Agreement of hard labels alone can conceal such a discrepancy.

## Guard against numerical changes

1. Run the [artificial tile comparison](../../cortex/study/runtime_equivalence.py) with ONNX Runtime 1.23.2 on the same host. Each tile dimension is at least 128 and a multiple of 32. The product limit is 160 × 160 × 128. Check all ten possible ordered shape combinations, including axis permutations. Alternate which setting runs first. Use a different reproducible random input per shape, with the same bytes for the two members of each pair. Check input identity, output shape, dtype, finiteness and a digest over the entire output, before conversion to labels or loss of precision.
2. Preserve the separate verification receipt. The [study runner](../../cortex/study/runtime_controls.py) requires the checks, pinned software and environment, and a fresh destination or its own prior execution receipt. In **each** of the four stages, check the first actual tile of each encountered shape with both settings. Require byte identity of all 33 output channels before accepting it. This checks a sample of real tiles. It does not establish equality for every possible input. Persist the checks privately. An unexpected setting, runtime or numerical error stops the operation separately from any participant quality rejection.
3. R2 keeps its 436 original inputs, full fresh segmentation, one row per acquisition and standard map and score comparisons. The G1 Philadelphia and Hong Kong runs still capture every 1 mm label field with the [age replay procedure](age-replay.md). T1 age replay uses the **original** allocator and spinning settings for its planned fresh sample of fields. For the T1 stress comparison rerun full segmentation on every one of the 129 changed images. The original program requires matching coverage, exact model tensors, close original E scores and identical decisions where successful. Keep previous failures. Never replace a disagreement by using another source or a cached score.
4. If the synthetic comparison fails, do not use the alternate policy. If a real comparison fails, withhold the stage, investigate the discrepancy and keep its earlier results isolated from any rerun with original settings. Do not open partial scores or study outcomes to select settings. Existing Dallas and three-group development jobs, training, clinical groups and app behavior are outside this execution option.

## Reproduction

Keep logs, per-stage comparison digests and all derived artifacts in the protected study root.

```sh
umask 077
python -Werror::RuntimeWarning -m cortex.study.runtime_equivalence "$STUDY"
```

Verify the printed SHA-256 against `runtime-equivalence/verification.json` and preserve the digest alone in a separate read-only `$STUDY/runtime-verified.sha256`. For the affected stages only, use the following commands once their respective prerequisites are met. These call the original scientific entry points. The same application import path runs without a wrapper in all other contexts.

```sh
python -Werror::RuntimeWarning -m cortex.study.runtime_controls "$STUDY" motion
python -Werror::RuntimeWarning -m cortex.study.runtime_controls "$STUDY" temple
python -Werror::RuntimeWarning -m cortex.study.runtime_controls "$STUDY" hongkong
python -Werror::RuntimeWarning -m cortex.study.runtime_controls "$STUDY" stress --encoder "$ENCODER"
```

Run the existing motion report only after the motion stage has verified its final index. Run the age report after both age stages, then perform the original T1 age replay. Preserve the T1 encoder and its original model files. Check the study-level results alongside the additional runtime receipts. These checks address numerical repeatability on one host. They cannot support a diagnosis or establish the validity of an anatomical estimate.

## Local qualification

On the same Apple silicon host all ten paired trials had equal output bytes, including all 33 channels. The original settings took 220.12 CPU seconds in total and the alternate settings 210.16. Corresponding elapsed times were 106.94 and 106.01 seconds. Single-tile times thus show little difference in elapsed time. This is a host check, with other computations running, and cannot establish hardware performance elsewhere.

Two additional engineering checks outside the statistical analysis used the same host and version.

- The complete 189-plane public MNI152 educational volume was analyzed with the original settings and then the checked alternate settings. The native labels, projection grid and all ten channels of the model input matched byte for byte. The display labels also matched the saved template. No diagnostic prediction entered the test.
- A private timing rehearsal used eight consecutive artificial tiles of 160 × 128 × 160 voxels in each session. For position j from zero to seven generate the full 1 × 160 × 128 × 160 × 1 float32 input with NumPy default_rng(74881 + j).random. Run the alternate session first and the original session second. Require equality of the full output digest at each position. All eight comparisons passed. The inference calls took 86.02 versus 95.21 elapsed seconds, including the first call in each session. The process high-water marks were 2,569 and 4,011 MiB, respectively. These measurements are order-dependent. Use the alternate policy with the specified first-tile checks for the remaining technical stages. Do not transfer a timing estimate to other workloads.
