# A potential independent study with J-ADNI

**Review of public metadata only, 29 December 2026 UTC.** The [NBDC entry for JGAD000051](https://humandbs-production.ddbj.nig.ac.jp/en/dataset/JGAD000051) lists Type I controlled access. This review used the public dictionary, study record and MRI quality manual. There was no request, participant access, training or assessment. A future study needs authorization, current data use and publication terms, a secure analysis environment, a documented split and clinical review.

## Why this source is useful

The [Japanese ADNI study description](https://humandbs-production.ddbj.nig.ac.jp/en/research/hum0043/v1) lists 537 participants, including 149 with AD, 154 controls and 234 with MCI. A [longitudinal MRI study](https://doi.org/10.3233/JAD-160621) reports three vendors and 38 acquisition sites using 1.5 T three-dimensional structural imaging. The [MRI quality manual](https://humandbs-production.ddbj.nig.ac.jp/files/hum0043/J-ADNI_MRIQC_Ver1.1.pdf) includes checks for artifacts. These characteristics make J-ADNI a candidate for studying lower-field scans at unfamiliar sites. Enrollment totals do not tell us how many independent people with an eligible T1 and concurrent clinical reference will remain in each class or center.

## What the public dictionary can establish

The [field dictionary](https://humandbs-production.ddbj.nig.ac.jp/files/hum0043/Data_dictionary_J-ADNI.tsv) reviewed here contains 1,039 named entries in 32 tables. Its SHA-256 is `c843d79de62217d8eff646b608196fd835ff14a0bce02bb50aaa0c4049186f9f`. It describes possible fields. Verify population, coding, missingness and permitted use on the specific release before applying any crosswalk.

| Question | Where to look | What to verify with the custodian |
| --- | --- | --- |
| Can each independent person be linked to one visit? | `REGISTRY`, `PDXCONV`, `MRIQC` | Resolve the person, site, examination and visit keys across tables. Differentiate screening from baseline. Confirm date offsets and avoid matching by row order. |
| What was the clinical diagnosis when scanned? | `PDXCONV.DXCURREN`, `DXNORM`, `DXMCI`, `DXAD`, `DXAPP`, `DXOTHDEM`, `DXCONFID` | Review clinician assessment, AD certainty, other causes and conflicts. The `ARM` field combines enrollment diagnosis with scan assignment. Never substitute it for a concurrent diagnosis or include it as a feature. |
| Which records should be analyzed separately? | `DXMDUE`, `DXCONV`, `CONVERSIONS` | Keep all MCI separate even when attributed to AD. Do not change the reference diagnosis of an earlier scan based on later conversion. Resolve contradictions before analysis. |
| Are demographic comparisons feasible? | `PTDEMOG.PTGENDER`, `PTEDUCAT`, and locally derived age at scan | Retain the source name “gender.” Confirm education units and special codes. Request age at scan or a permitted age band and an assessment interval. Keep dates and birth information inside the custodian environment. |
| How were repeated acquisitions selected? | The 1.5 T, domestic 1.5 T and 3 T sections of `MRIQC` | Reconcile scanner identifiers, visit, software, repeated scans, quality results and physical geometry. Determine whether the selected images are original, processed, corrected or averaged and whether original DICOM can be tested. |
| Can unusual clinical appearances pass intake? | `PASS_FOR_IMAGING_TOTAL_QC` and `PASS_FOR_IMAGE_READING` | The first concerns image quality. The second asks about anomalies with causes other than AD. Separate technical failure from clinical exclusion. Report both and examine any effect of prior MRI review on reference assignment. |

## How many centers could be large enough?

For planning, treat the enrollment totals above as upper bounds on baseline AD and controls. The original [per-site rule](site-capacity.md) requires at least 85% correct and a two-sided exact 95% lower confidence limit of at least 80% for each class at each site. The table gives **necessary** sample sizes to tolerate a specified number of errors, including failures, in each class. For each row, take the first positive class size at which [the required count](../../cortex/study/site_capacity.py) exists and leaves room for that many errors. Divide 149 and 154 by that size, round each down, and keep the smaller value.

| Errors allowed per class | Minimum people in each class per site | Most sites possible with both classes |
| ---: | ---: | ---: |
| 0 | 17 | 8 |
| 1 | 26 | 5 |
| 2 | 34 | 4 |
| 3 | 41 | 3 |
| 4 | 48 | 3 |
| 5 | 55 | 2 |

At best, eight sites could meet even the zero-error requirement on these baseline counts. There could be no qualifying site if the classes are concentrated in different centers. The calculation assumes perfect allocation, no attrition, and excludes MCI. The 38 sites reported for a serial imaging analysis need not correspond one-to-one to independent institutions. Do not merge or choose centers after viewing outcomes. Use this bound for feasibility only. Performance and power are unknown.

## Before any analysis

1. Ask the custodian for a permitted feasibility summary at the **person** level, after linkage, overlap checks, timing and case definition. Confirm the forms distinguish probable AD dementia, other or mixed dementia, unimpaired cognition, MCI and uncertain assessments. The public catalog alone does not supply reference labels.
2. Check site and person overlap against past cohorts, derivatives and pretraining. Establish individual scanner and center capacity with both classes. Apply the [study precision checks](site-capacity.md) to effective counts. A collection spanning many centers can still have very few people of either class at each site.
3. Freeze [index selection](data-eligibility.md), the intended population and handling of failed inputs before allowing access to predictions. Keep all repeated visits, field strengths and protocols for one person in one partition. Any paired-field comparison is a secondary repeatability study.
4. Retain the existing independent tests under seal. Before designating this cohort for a new locked assessment, confirm data rights, external custodianship, reference independence, full pipeline eligibility, model freeze and sufficient precision. Count every prespecified failure in the whole-process analysis. No result here authorizes a test opening or clinical use.
