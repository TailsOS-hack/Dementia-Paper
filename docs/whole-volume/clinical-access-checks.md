# Which clinical cohorts could support the next comparison?

**Public reports reviewed on 31 December 2026 UTC.** These are leads for the institution responsible for the study. No individual records were obtained, no agreements were made and no site or participant was assigned to evaluation. Published counts cannot establish an eligible sample. The [rules for choosing one visit](data-eligibility.md) still apply.

## Amsterdam Dementia Cohort

[Table 1 in Groot et al.](https://doi.org/10.1016/j.nicl.2021.102660) separates 679 people with a clinical diagnosis of AD dementia and amyloid evidence from 127 cognitively healthy participants with negative amyloid assessments. The investigators analyzed two atypical syndromes separately and excluded known familial mutations from the primary grouping. An evaluation limited to this contrast would leave open how the model behaves with atypical presentations and discordant clinical and biomarker evidence.

- The published mean ages under the heading “Age at diagnosis” differ by 8.6 years (66.3 versus 57.7). The table lists 318 and 53 male participants, respectively. Median education differs by one category on the Dutch Verhage scale (5 versus 6). Preserve the ordinal scale. Request age at scanning and check common age ranges, missingness and the demographic baseline before interpreting any apparent MRI advantage.
- The study used 3D T1 MRI on three 3 T scanners. Imaging and neuropsychological assessment could occur together or close in time. Obtain the actual difference in dates. Use one institution for planning. Scanner models do not constitute independent hospitals.
- The [clinic’s workup](https://doi.org/10.3233/JAD-170850) includes brain MRI. The clinical reference may reflect some of the same anatomy as the model. Record what the diagnostic team saw, when it made the diagnosis and whether independent adjudication is available.
- [Facility information](https://onderzoeksfaciliteiten.nl/en/facilities/adc) describes a local committee. The [JPND catalogue](https://neurodegenerationresearch.eu/amsterdam-dementia-cohort/) describes investigator collaboration. Confirm both requirements and whether the specific model analyses, computing environment and aggregate exports are acceptable.

## Swedish BioFINDER-2

[Pelkmans et al.](https://doi.org/10.1186/s13195-021-00876-7) studied 533 participants. Of 283 cognitively unimpaired people, 178 had negative and 105 had positive amyloid assessments. The other groups comprised 122 participants with MCI and 128 with AD dementia, both amyloid positive. MRI was a 3 T T1 series with 178 slices at 1 mm isotropic resolution. Age and sex entered the analyses. The publication describes sharing for qualified investigators seeking replication. A separate evaluation of Cortex would need permission for its own purpose.

The [study design](https://biofinder.se/two/population-study-design/) includes an older control group aged 66–100 enriched for APOE ε4, another younger group, people with subjective complaints or MCI and a group with mild to moderate AD dementia. These recruitment descriptions cannot be assigned to individuals in the paper. Verify referral route, education, demographic definitions, visit dates and the link to the imaging site. A biomarker alone cannot assign a clinical diagnosis. Keep MCI separate from subjective symptoms, AD dementia and normal cognition. Preserve clinical group definitions for the primary question. Report amyloid strata separately when permitted.

## Ontario Parallel Pathways

The [ONDRI-03 release index](https://indocconsortium.atlassian.net/wiki/spaces/JSDNXT/pages/4179886096/Parallel%2BPathways%2BStudy%2BData%2BRelease%2BPackages) lists structural T1, demographics, neuropsychological testing, controls, stroke, primary progressive aphasia and a combined AD/MCI group. The combined code is insufficient for either diagnostic analysis. Establish whether a visit-level reference separates those conditions. Check control screening, overlap with the ONDRI Foundation cohort, complete source geometry and demographic definitions. The other conditions could support a separate challenge for specificity. They cannot supply healthy controls. Follow [Brain-CODE controlled access](https://braincode.ca/) and obtain the required institutional and ethics decisions before seeking records.

## How missing results constrain a study

For illustration only, suppose each published group below were fully eligible at one institution. The [exact per-class rule](site-capacity.md) applies to everyone who enters, including cases that never return a score. The fourth column assumes a hypothetical 10% no-result rate, rounded up to the next whole person. It does not use measured failures. The last column is the maximum number of incorrect decisions among those still scored.

| Published group | People | Minimum correct | No result in example | Other errors allowed |
| --- | ---: | ---: | ---: | ---: |
| Amsterdam AD | 679 | 578 | 68 | 33 |
| Amsterdam healthy controls | 127 | 111 | 13 | 3 |
| BioFINDER-2 AD | 128 | 112 | 13 | 3 |
| BioFINDER-2 unimpaired, amyloid negative | 178 | 154 | 18 | 6 |

Reproduce the table from the repository root with the existing [exact calculation](../../cortex/study/site_capacity.py).

```python
from cortex.study.site_capacity import needed
for n in (679, 127, 128, 178):
    no_result = (n + 9) // 10
    k = needed(n)
    print(n, k, no_result, n - k - no_result)
```

The selected Swedish subset illustrates arithmetic only. Restricting controls to biomarker-negative people would alter the target population. The table supplies neither statistical power nor the independent institutions, calibration group and paired superiority evidence required by the [protocol](protocol.md).

## First request for an authorized custodian

Start with a blinded inventory of original T1 series and linked references by acquisition institution. Verify duplicate enrollment and conflicts across releases inside the approved environment. Determine whether the first eligible series can be matched to a clinical assessment within 180 days. Check 90 days on the same series. Record whether originals are DICOM and whether de-identification changed the face, brain or field of view. A reported T1 sequence cannot establish DICOM compatibility. For each proposed role, obtain permitted coarse summaries of missing dates, age at scan, recorded sex, education, other self-reported demographics, scanner, competing diagnoses and eligibility losses. Protect small cells and their complements. Keep external scores sealed until roles, thresholds, subgroup definitions, preprocessing and handling of failures have been fixed.
