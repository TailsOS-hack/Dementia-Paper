# How to repeat the release-wide T1 integrity check

This is the comparison step of [WHV-L17](release-integrity.md). Use it only in the approved noncommercial research setting with a private study directory. The [BrainLat subset](brainlat-development.md), [separate FTD inventory](competing-execution.md) and their prior image audits must already exist. Run **only the source steps** of the FTD procedure before this check. The original project, the public derivative, access conditions and restrictions are described in the amendment.

## Reconcile all T1 files

The [inventory](../../cortex/study/release_remainder.py) reconciles the two release tables and the pinned archive list. The 587 T1 sessions are partitioned into 404 original records, 115 separate records and 68 previously unexamined records. The latter have no disease or demographic fields in this analysis and are never passed to a model. The five other sessions have no T1 to compare.

In the additional inventory, an updated filename can have a different prefix from its enclosing folder. For numerical comparison only, the program requires a unique alternative prefix, no collision with an original key, identical suffixes and an unambiguous original member. The two copies must agree after the same header cleaning as the initial inventory. A naming difference is no evidence of shared identity. A changed file or ambiguous assignment stops the procedure.

```sh
python -m cortex.study.release_remainder "$STUDY" metadata
python -m cortex.study.release_remainder "$STUDY" fetch
python -m cortex.study.release_remainder "$STUDY" verify
python -m cortex.study.release_integrity "$STUDY" scan
python -m cortex.study.release_integrity "$STUDY" transformed
python -m cortex.study.release_recheck "$STUDY"
```

Only the second command retrieves additional images. All other steps are offline. Keep the source objects, cleaned files, receipts and logs in protected storage outside the checkout.

## Check the comparisons

The [first analysis](../../cortex/study/release_integrity.py) checks the 1,173 original T1 file entries, cleaned image digests and orientation-normalized arrays. It looks for matches with 2,532 earlier receipts without opening protected evaluation scans. It repeats the [same-grid comparison](center-copies.md) with 32 original development images and all 587 release images. The full and constant-margin-trimmed views are separate checks. Incompatible shapes and screened pairs are counted. A direct comparison is not performed for every possible pair.

The [independent check](../../cortex/study/release_recheck.py) reconstructs membership from the T1 file table, reopens the images, recalculates oriented arrays, visits all 171,991 pairs of release sessions and compares the actual bytes in each flagged pair. The transformed checks must flag the same pairs as the direct comparison, in both views. A new pilot match, earlier-source match, unsupported alias or transformed-only flag requires a separate investigation. Passing this check establishes agreement about the screened image copies. It cannot identify a person, rule out repeated visits or resolve a clinical label.

The original agreement condition failed on this release. Read the [specific investigation and further verification](release-review.md) before any revised analysis.

If the original check passes, its final receipt lists every member of every flagged pair by its position in the correct private inventory. A later analysis must verify that receipt and skip these records before processing images. The original reports stay intact.

Synthetic tests cover [the inventory](../../tests/whole_volume/test_release_remainder.py) and [the comparison](../../tests/whole_volume/test_release_integrity.py).
