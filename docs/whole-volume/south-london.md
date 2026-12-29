# South London and Maudsley Image Bank

**Potential field study · 29 December 2026 UTC.** A [clinical imaging study](https://doi.org/10.1038/s44559-026-00002-y) reports brain MRI linked to health records in South London between 2008 and 2022. We inspected published aggregates and access instructions. No patient records, application, permission or contact resulted. Neither these numbers nor the other reports below enlarge the Cortex study sample.

## Why this source is worth pursuing

It could test whether a fixed full-scan workflow can handle variation in routine imaging and clinical referral. The study describes five scanner configurations at 1.5 or 3 T, age at imaging, self-reported sex and ethnicity and an area-level deprivation measure. Area information cannot establish an individual’s financial situation. Missingness, age overlap, differences in referral and linkage losses all matter for subgroup comparisons.

Figure 1 of the [study](https://pmc.ncbi.nlm.nih.gov/articles/PMC13832606/#Fig1) traces 13,703 T1 entries through checks on dimensions, image and segmentation quality, processing, duplicates and linkage to 10,286 outputs. The text identifies 9,057 MPRAGE and 1,229 other T1 sequences in that total. A successful segmentation in a published study does not establish access to the original scan or eligibility for Cortex. Some people had only a contrast-enhanced T1. Verify sequence, contrast status, field of view, coverage and geometry before running any model. Retain counts of failures at every stage.

## A denominator to resolve

The [results section](https://pmc.ncbi.nlm.nih.gov/articles/PMC13832606/) reports 10,286 people with T1 outputs, 10,758 with T2 outputs, 9,534 with both and 11,202 with linked results. If those counts all describe the same participant roster, the union would be 10,286 + 10,758 − 9,534 = 11,510. That differs by 308 from the linked total. The abstract also cites 11,543 people. Different analysis populations or definitions may account for differences. We cannot infer a corrected count. Before any calculation of power or eligible MRI yield, have the custodian reconcile versions, unique participants, visits, exclusions and linkage using a single dated release.

## Clinical controls require positive evidence

[Table 2 and the methods](https://pmc.ncbi.nlm.nih.gov/articles/PMC13832606/#Tab2) describe groups using primary post-scan diagnostic codes. The table reports 2,389 AD, 1,045 MCI and 1,049 people in a reference group without a diagnosis. These are counts from the clinical analysis, without confirmation of suitable T1 images or visit timing for our task. The AD and reference groups differed in mean age by 23.9 years. A missing or absent diagnosis cannot establish normal cognition. Require documented assessment of controls and etiologic review of AD. Keep MCI separate. If only technical eligibility can be established, restrict the work to a technical analysis under explicit approval.

An [earlier study using SLaM-BRC records](https://doi.org/10.1007/s00062-026-01688-8) evaluated volumetric classifiers in memory services. Do not sum its enrollment with this study. Request linkage and exclusion checks inside the authorized environment, including any overlap with training or prior assessment cohorts. A model tested in one of the cohorts cannot be assumed to have performed similarly in the other.

## Access and evaluation

The [investigator instructions](https://www.maudsleybrc.nihr.ac.uk/facilities/clinical-record-interactive-search-cris/information-for-researchers/) describe governance, supervision, a Trust contract and recent information governance training. The publication’s data availability statement limits analysis to a secure environment. Review any additional conditions for image access, local software, checkpoint import, approved exports and human review. Keep all records within the approved setting. No permission to transfer images or train a model can be inferred from the article.

Where rights and reference standards allow, plan a frozen, supervised evaluation before exposure to the data. Include all eligible referrals in the flow, describe cases outside the binary question, and report missed AD, false alarms and unavailable results with their own denominators. Follow the [existing study rules](protocol.md), [reference review](clinical-reference.md) and [site capacity calculations](site-capacity.md). Clinical use remains outside this research.
