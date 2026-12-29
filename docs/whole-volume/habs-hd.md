# Can HABS-HD support a demographic evaluation?

**Public evidence review · 29 December 2026 UTC.** The [Health and Aging Brain Study–Health Disparities](https://www.unthealth.edu/institute-for-translational-research/our-studies/habs-hd.html) is a promising source for studying variation across age, education, language, population and scanner. It is distinct from the Dallas Lifespan study used for [technical follow-up](dallas.md). Check any actual participant overlap under approved linkage. No HABS-HD records or images were requested or used for fitting, calibration or evaluation.

## Distinguish dementia from Alzheimer’s dementia

The [Release 6 methods report](https://doi.org/10.1002/trc2.70140) describes a cognitive assessment algorithm with additional review of MCI and dementia cases and a subset of unimpaired classifications. The diagnostic definition table also has a separate category for people reporting a cognitive change despite normal testing. Confirm how that category was handled in the release. Never infer uncomplicated normal cognition from an absent dementia code.

The three rows for cognitive status in [Table 4](https://pmc.ncbi.nlm.nih.gov/articles/PMC12340423/#trc270140-tbl-0004) describe 2,788 unimpaired records, 804 with MCI and 236 with dementia. Together they account for 3,828 of 3,840, leaving 12 outside that sum. Do not infer their status. Another [analysis of dementia ascertainment](https://pmc.ncbi.nlm.nih.gov/articles/PMC12945572/) included vascular and mixed causes. The broad dementia total is insufficient to identify clinical AD. Locate the etiology, reference date and adjudication record before considering the primary comparison. Analyze MCI separately.

## A feasibility calculation using imaging measurements

We checked two available T1-derived measurements as an illustration of incomplete linkage. [Table 6](https://pmc.ncbi.nlm.nih.gov/articles/PMC12340423/#trc270140-tbl-0006) reports parahippocampal measurements for 3,427 participants on the left and 3,419 on the right. Neither measurement establishes permission or ability to use original images. Assume the two tables refer to the same release participants within each of three reported demographic categories. If that assumption fails, withhold this calculation.

For a stratum of size N with C records in a clinical category, L left measurements and R right measurements, at least max(0, C + L + R − 2N) and at most min(C, L, R) can belong to all three sets. The lower bound puts missing measurements on as many distinct members of the category as possible. The upper bound nests the smallest set inside both others. We calculated each bound within the three reported strata and added the results. The authors did not report these intersections.

| Category | Published total | Range with both measurements |
| --- | ---: | ---: |
| Whole roster | 3,840 | 3,006 to 3,419 |
| Unimpaired | 2,788 | 1,954 to 2,788 |
| MCI | 804 | 42 to 804 |
| Dementia, all causes | 236 | 0 to 236 |

These are separate bounds for each row. Their extremes need not occur together. For MCI the three-stratum calculation raises the lower limit from zero to 42. For dementia it still permits zero. Raw MRI availability, sufficient quality and a valid visit-specific diagnosis are different events. No eligible T1 sample size or diagnostic performance follows from these ranges.

## What an approved investigation must resolve

- The source describes age, sex, education, language and reported race and ethnicity. Preserve self-description and missingness. Verify common age and education ranges, assessment language and differential review. Consider date and scanner together. Differences between groups cannot by themselves identify a cause.
- The methods describe 3 T Siemens Skyra and Vida systems in different calendar periods. Establish which scanner and protocol produced each series. Hardware changes over time need not supply independent geographical test sites. A [separate HABS-HD imaging study](https://pmc.ncbi.nlm.nih.gov/articles/PMC13240416/) describes T1 MPRAGE acquisition. Confirm access to original data, file format, contrast status, orientation and series completeness.
- The visit protocol permits several appointments over up to six months. Require actual approved assessment and scan dates or offsets. Keep all visits and aliases together. Within the authorized setting, request the intersection of clinical status, etiology, time window, unique participant, permitted MRI, scanner and usable image. Retain failures by class.
- The [investigator portal](https://apps.unthealth.edu/itr/data) describes a data use agreement and review for Image and Data Archive access. Verify the current release, named users, approval, software restrictions and publication terms. This review grants no access and authorizes no data transfer.

[Clinical reference review](clinical-reference.md) · [Cohort rules](data-eligibility.md) · [Study design](protocol.md)
