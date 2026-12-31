# Warnings before selecting a series

**Cortex 1.8 candidate.** Three [constructed series](arrival-study.md) had identical dimensions and a T1 label. Their thickness and contrast status differed. The new menu presents additional evidence from the same in-memory archive. This preliminary review does not change the selected-series reader, segmentation, research model or cutoff.

## User workflow

Use only an authorized, de-identified and defaced export. Choose the original precontrast 3D T1. When there are several choices, compare the displayed acquisition information with the imaging source. Select a single verified export if the menu cannot distinguish them. An explicit privacy warning blocks that choice. Other warnings can still permit inspection. A preview or absence of a warning does not establish eligibility. The [complete selected-series checks](series-review.md) run after selection.

The [worker](../../cortex/worker.py) requests [additional checks](../../cortex/series_menu.py) only if the bounded reader has already indexed multiple series in the same immutable upload. The review visits all instances and checks declarations across frames without decoding pixels. It returns fixed categories and a nominal thickness when within the supported range and consistent. It preserves the original ordinals. The user does not receive source paths, identifiers, free text or dates. Positive privacy warnings include declared recognizable features, an explicit negative identity-removal flag and declared burned-in annotation. De-identification requires independent confirmation.

The header step cannot verify true geometry, missing tissue, ordinal agreement with physical ordering, blank frames or duplicate pixel content. The displayed contrast label can be absent or wrong. The initial T1 label may conceal contradictory frame-level declarations. The fallback reports incomplete review for any exception or an upload above 16,384 reported frames. It grants no permission to score. The normal import still applies all restrictions. An oversized menu stops with a request to supply one complete series. No background transfer, persistent archive or additional model is required.

## Scanner-export check defined before running the new menu

Reuse only the [three public MR-BIAS calibration exports](phantom-input.md) verified for the [earlier reader comparison](phantom-results.md). The original file and series counts, existing privacy refusals, and derived and thickness warnings are known. This is a regression test, independent of the synthetic menu fixtures. The objective is to verify selection data for all 80 series in both directions. It cannot estimate clinical performance.

1. Verify the pinned inventory, license, original reader identity and earlier checks before calculating menu results. Keep objects, filenames, study identifiers and raw headers out of reports.
2. Derive the expected series roster and the three privacy flags directly from each source object's header in a separate pass. Require single-frame classic storage. Calculate independently whether each series has valid, consistent nominal thickness across objects. An absent, nonfinite, nonpositive, excessive or conflicting thickness requires a warning. Validate counts and shapes against the manifest.
3. Repackage each export in the original member order used by the inventory and in reverse. Rebuild all menu choices. Determine the expected numeric ordinal from each series' first occurrence in that order. Verify order, sizes, warnings, thickness and absence of source text by checking a strict field list, categorical vocabulary, numeric values and the formatted label. Compare checks across both orders after mapping back to source series. Retain unsupported series.
4. Require that all prior explicit privacy refusals are signalled and no header fallback occurs in these calibration sets. Retain failures and investigate mismatches. No segmentation or predictions. Test the actual keyboard and button behavior separately using [invented headers](../../tests/whole_volume/series_menu.cjs).

## Results on calibration objects

The [menu check](../../cortex/study/phantom_menu.py) verified all 2,412 objects. Reversing file order preserved the warnings and supported thickness values for all 80 series after matching ordinals to the original inventory. No incomplete-review fallback occurred. All 29 previously refused series with explicit privacy markers received that warning. All 80 series were derived. Warnings overlap.

| Export | Series | Derived | Privacy | Thickness | Small dimension | Sequence or processing |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 25 | 25 | 0 | 24 | 24 | 17 |
| B | 26 | 26 | 0 | 24 | 24 | 17 |
| C | 29 | 29 | 29 | 27 | 27 | 27 |

Run `python -m cortex.study.phantom_menu "$STUDY"` after [both original checks](phantom-results.md). These are scanner exports of calibration objects with no human reference standard. The privacy flag test measures software behavior. It cannot certify an archive as anonymous.

The [local browser test](../../tests/whole_volume/series_menu.cjs) uses four artificial 64-plane series. A fabricated previous score disappears on upload. A privacy-marked series is visible but cannot be submitted from the keyboard. The other two warned series remain selectable for inspection. Selection by keyboard and pointer opens the intended series without a score. The test also checks tab order, cancellation, absence of outside requests and horizontal fit at five viewport sizes. Neither this test nor the [Python checks](../../tests/whole_volume/test_series_menu.py) measures performance of clinicians making choices.
