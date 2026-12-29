# Two Korean MRI resources and the meaning of a control

**Public feasibility review · 29 December 2026 UTC.** These are candidates for an independent investigator to evaluate. No application, collaboration request or participant access took place. Neither source contributes an eligible case to the present study.

## Gwangju Alzheimer's and Related Dementias (GARD)

The [cohort report](https://doi.org/10.1002/alz.70981) describes T1 MPRAGE imaging. Sections 2.2 and 3 and Table 2 distinguish the initial screen (21,746), structural imaging (10,843) and the diagnosis table (10,798). The diagnosis counts include 5,123 unimpaired, 3,250 MCI, 2,125 Alzheimer’s disease **and related dementias** and 300 unspecified. Do not equate the combined dementia row to the AD endpoint. A structural entry can span several sequence types. The published marginal totals do not establish the same-visit intersection.

- The report includes age, sex and education at screening. Verify definitions, units, missing codes, age at MRI and availability in the proposed analysis file. Review family and household links as well as repeat visits. A reported population distribution cannot be assigned to an imaging subset.
- The reference procedure excludes significant imaging abnormalities such as medial temporal atrophy from the cognitively unimpaired group. Cortex receives regional measurements from MRI. Sorting controls in part by the appearance of those same structures could favor the classifier. Document the imaging visible to the adjudicators and whether a blinded clinical classification without the index image exists. Otherwise report this cohort separately as a selected population.
- The [NIAGADS source description](https://dss.niagads.org/cohorts/id-93/) also describes differing recruitment settings. Resolve release, recruitment route, local diagnostic criteria and overlap before treating a community sample and a hospital sample as comparable. Neither that catalog nor the paper grants this project access to original scans.

## Dementia Platform Korea (DPK)

The [Trial Ready Registry paper](https://doi.org/10.1002/alz.71040) describes the Diagnosis and Prediction registry, three scanner manufacturers, defacing and assessments at memory clinics. [Seoul National University](https://www.snu.ac.kr/research/highlights?bbsidx=163990&md=v) reports 1,765 participants across 29 hospitals through December 2024. Table 1 of the paper lists 581 controls, 614 people with MCI and 404 with dementia. Those denominators sum to 1,599. Account for the difference of 166 before using either denominator. This calculation does not assign the difference to missing scans.

The table reports age, sex and education. Verify the participant-level definitions separately from the narrative description of group matching. Require the diagnosis subtype, visit dates, independent clinical reference, T1 parameters, site, scanner, quality decisions, retained frame geometry and the exact defacing procedure. Check whether the authorized release supplies a complete volume and what the defacing method changes. The paper describes an application with a research plan and collaboration with Korean researchers for investigators elsewhere. Only a qualified team with the applicable approvals could explore this route.

### Precision under optimistic assumptions

For illustration only, suppose every dementia record in Table 1 were AD and every record usable. Using the [existing count calculation](../../cortex/study/site_capacity.py), require at least 85% correct and an exact two-sided 95% lower limit of at least 80% in each class within a hospital. The bounds use only the 404 and 581 records in that table.

| Errors allowed in each class | Minimum per class and hospital | Upper bound on hospitals with both counts |
| ---: | ---: | ---: |
| 0 | 17 | 23 |
| 1 | 26 | 15 |
| 2 | 34 | 11 |
| 3 | 41 | 9 |
| 4 | 48 | 8 |

For each row, take the smallest sample meeting both criteria with the stated error count. Divide each class total by that minimum and round down. Use the smaller quotient, capped at 29. Even the zero-error row needs 493 AD cases to cover all 29 hospitals. These are ceilings for the tabulated subset under ideal allocation. They are neither expected results nor a reason to choose sites after examining performance. The number of suitable hospitals could be zero.

## What to establish before a study

Have a custodian count eligible visits by recruitment route, acquisition center, class, demographic field availability and whether MRI entered the reference decision. Check for duplicate people across cohorts and hold relatives or linked visits together where required. Finalize the [independent protocol](protocol.md) and preserve the [existing exclusions](previous-cohorts.md). Keep MCI and other dementias separate. Never replace a clinical diagnosis with imaging appearance, screening score or biomarker positivity alone.
