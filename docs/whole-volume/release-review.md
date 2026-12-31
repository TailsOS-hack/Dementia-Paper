# Reproducing the additional release review

Follow the [outside-scope rules](release-flags.md) after the [initial comparison](release-comparison.md). Keep the first failure in the research record. Do not substitute an empty list or edit the independent verification command. Its exact-agreement condition is intentionally strict. These additional commands apply only to this pinned release and the specific out-of-sample pattern discovered here.

```sh
python -m cortex.study.release_projection "$STUDY"
python -m cortex.study.release_resolution "$STUDY"
```

1. The [second numerical search](../../cortex/study/release_projection.py) recomputes unit-vector distances from centered products, with a different partition for the preliminary bound. It uses the entire original population of 619 images, including 32 pilot training inputs. It includes cropped and uncropped passes. Different preliminary candidate counts are allowed. Different final flags are not.
2. The [review](../../cortex/study/release_resolution.py) independently enumerates the release T1 aliases and pairs, verifies original and canonical signals and repeats the exact file and prior-source checks. Every new suspect pair must be outside both planned rosters. It must have matching physical geometry and nonidentical arrays with the specified level of correlation on the full extent. A missing cropped comparison requires a demonstrable change in dimensions after constant margins are removed. Every endpoint stays unavailable pending source clarification.
3. A separate review receipt is required. The [exclusion code](../../cortex/study/quarantine.py) now checks this receipt, the two search results, the full inventory and the current programs. The [second FTD calculation](../../cortex/study/competing_check.py) and [refit history check](../../cortex/study/reconciled_history.py) still require exact agreement with the repeated canonical signals for every record in the analyses. Neither the flagged pairs outside these rosters nor the unused T1 sessions can be promoted to clinical data.

The [search tests](../../tests/whole_volume/test_release_projection.py) include planted rescaling and sign reversals, constant margins and a one-voxel edge difference. They compare with all-pairs correlation on synthetic arrays. The [review tests](../../tests/whole_volume/test_release_resolution.py) check changed frames, pilot overlap, endpoints reused in multiple pairs, incomplete reporting and any extra flag entering an analysis. No test data from participants are included.

## Clarification following the failed verification

The first version treated a flag absent from the cropped list as a missing measurement. The second search recorded an actual correlation on the cropped grids below the threshold. The [verification correction](release-margin.md) requires the [exact integer calculation](../../cortex/study/release_arithmetic.py) to reproduce both decisions and the full-array statistics. [Synthetic checks](../../tests/whole_volume/test_release_arithmetic.py) compare the calculation against rational arithmetic and test unequal margins, altered measurements and invalid signals. Preserve the failed verification with the initial strict stop.
