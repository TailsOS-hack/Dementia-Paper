# Dataset eligibility and custody

The historical pilot uses only the authorized development subset of [Besga et al.](https://doi.org/10.5281/zenodo.3935636). Additional sources below are acquisition candidates. A public catalogue, delivery notification, image directory or preprocessed table alone cannot qualify a cohort.

## Priorities

| Candidate and role | Relevant recorded fields to confirm at each visit | Outstanding checks |
|---|---|---|
| [NACC mixed-protocol and SCAN](https://www.naccdata.org/about-nacc-data/imaging-data/) for development | Linked UDS diagnosis and etiology, age, sex, education, self-reported groups, scanner and site | Verify authorized current tables and images together. Resolve mixed and SCAN overlap, centre vs acquisition site, residual identifiers and [coding version](https://www.naccdata.org/the-nacc-researchers-guide/). |
| [BrainLat](https://doi.org/10.1038/s41597-023-02806-8) for geographic transfer | T1 MPRAGE, clinical AD and controls, site, age, sex, education | Check [MRI permissions](https://www.synapse.org/Synapse:syn51549340/wiki/624187), updated identifiers, ReDLat overlap and actual date offsets. |
| [COMPASS-ND](https://cihr-irsc.gc.ca/e/53979.html) for independent evaluation | 3D T1, AD, unimpaired cognition and MCI, age, education and demographics | Obtain authorization and verify site-specific matched counts and individual field definitions. Separate mixed dementia. |
| [ADNI](https://adni.loni.usc.edu/data-samples/adni-data/) as alternate development | Longitudinal T1, visit diagnosis, age, reported gender, education, ethnicity and race | Check current team and [agreement](https://adni.loni.usc.edu/wp-content/themes/adni_2023/documents/ADNI_Data_Use_Agreement.pdf), AI restrictions and review before release. Investigate [dual enrollment](https://adni.loni.usc.edu/support/experts-knowledge-base/question/?QID=2224). |
| [MIRIAD](https://www.ucl.ac.uk/brain-sciences/ion/research/research-centres/dementia-research-centre/research-clinical-trials/minimal-interval-resonance-imaging-alzheimers-disease-miriad) for repeatability | Back-to-back T1 scans, age, gender, AD and controls | Verify permitted uses and repeat timing. Keep longitudinal change separate from immediate repeatability. |

Alternates include [AIBL](https://data.aibl.org.au/adni/), [EDSD](https://www.neugrid2.eu/index.php/data-portfolio/), [ANMerge](https://doi.org/10.7303/syn22252881), [OASIS-3](https://sites.wustl.edu/oasisbrains/home/access/) and [J-ADNI](https://humandbs-production.ddbj.nig.ac.jp/en/research/hum0043). Confirm original T1 availability, participant-level linkage, permissions, enrolment criteria and actual demographic coverage. Avoid derivative mirrors and repeated participants.

## Before intake

- Record the release, access authority, team, use and publication conditions, retention, ethics review and consent or waiver basis. Keep restricted records encrypted with least privilege. Check storage location and the rules for weights and derived measurements.
- Verify acquisition site and scanner, age at scan, raw reported demographic categories, education, assessment dates or approved offsets, reference standard and cause. Preserve missing and unknown categories. Never infer a demographic group from anatomy, a numeric code without its dictionary, institution or nationality.
- Screen headers, burned-in text and recognizable facial anatomy locally. Keep identifiers, matching keys, raw and derived scans, embeddings, maps, individual results, weights and logs out of public tools and repositories.
- Resolve global identity and source aliases before splitting. Link all visits and repeated scans. Block duplicates across historical, pretraining, development and final cohorts. Absence of exact duplicate pixels alone is insufficient.

## Index scan and analysis

Choose the first eligible complete structural T1 with an in-window assessment. Break same-day scan ties by a fixed blinded quality rule and then series key. Match the nearest assessment within 180 days before inspecting diagnoses, preferring the earlier date on ties. Exclude unresolved conflicts and mixed or unclear diagnoses. Do not skip a closer visit to recruit a preferred class. Assign exactly one role across visits, including MCI. Repeat with a 90-day window on the same index series.

An independent custodian supplies only blinded feasibility counts until protocol, splits, models and evaluation code are locked. Count people retained and excluded at each stage by source, true acquisition site and class. Review demographic missingness, diagnostic mix, label consistency, class balance and power before releasing any evaluation data. Apply provider-specific disclosure limits. Unavailable or unreviewed inputs keep the confirmatory gate closed.
