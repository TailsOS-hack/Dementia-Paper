# WHV-V6 · Compare dense and rolling segmentation on the same inputs

Use only an authorized local copy of the [paired study materials](paired-anatomy.md) after [original verification](paired-anatomy-execution.md). Keep the same protected study directory and two separate local installations. Complete the synthetic tests first. This extension reads checked T1 inputs and the original anatomical comparisons. It does not read clinical labels, run a disease classifier or change the installed software.

## Processing

The [accumulator](../../cortex/study/volume_buffer.py) keeps one interval of first-axis positions in memory. It visits the original overlaps in their original order. The display array uses superior, anterior and right as its axes. The underlying segmentation function uses the reverse order. The first axis of the accumulator therefore runs along the left to right direction. After completing all tiles at a start position, no future tile will add a vote before the next start. Commit those planes. Copy the planes still needed into the beginning of the buffer and clear the rest.

Retain the two full arrays that store the foreground decision and preliminary winning label. Mark a voxel as foreground if the accumulated background value is below 75% of the weight sum. Clear the winner when its vote does not exceed 20% of the weight sum. Apply the largest connected foreground component to the **complete** grid after all local decisions. A component that crosses a boundary competes as a single object. No other numerical agreement follows from these arguments alone.

For a nonempty X by Y by Z grid, K output channels and tile width W along X, the float32 vote and weight arrays together have the following storage.

- Dense storage in bytes equals 4 × (K + 1) × X × Y × Z.
- Rolling storage in bytes equals 4 × (K + 1) × min(W, X) × Y × Z.

Report the ratio of the sums of those byte counts over successful inputs, separately for the unchanged anchors and the extension. They are sums of per-case buffer requirements. The scans are processed sequentially. These sums do not represent simultaneous allocations or the memory consumed by the entire process. The inference session, temporary output tiles, independent checks, original images, connected components, resampling and other arrays also need memory.

## Reproduction

The [input checks](../../cortex/study/volume_repeat.py) verify the original roster and receipts. A differing anchor blocks further analysis. The second pass reopens all anchors, confirms the original results and compares the new masks between two installations. It does not use the same Python environment twice. The [comparison](../../cortex/study/volume_measure.py) reuses all originally available measurements. For a new mask it applies the original transformation without a new fit, checks overlaps by both methods and rechecks all 63 summaries on the resulting cohort. A failure remains missing in the relevant measurement.

Run from the repository root with the approved atlas weights locally available. Use two Python executables from distinct environments with matching study dependencies. The first command uses synthetic data.

```sh
"$FIRST" -B -m unittest discover -s tests/whole_volume -p 'test_volume_*.py'
"$FIRST" -B -m cortex.study.volume_repeat "$PRIVATE"
"$SECOND" -B -m cortex.study.volume_repeat "$PRIVATE" --repeat
"$FIRST" -B -m cortex.study.volume_measure "$PRIVATE"
"$SECOND" -B -m cortex.study.volume_measure "$PRIVATE" --check
```

Receipts, masks and individual comparisons stay inside protected storage. Existing records can be checked on restart but an unpaired archive requires review. The [study definition](volume-memory.md) records when this extension was proposed. Changes relative to the original processing are exploratory.
