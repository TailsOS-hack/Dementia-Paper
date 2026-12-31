# Imaging availability in two European studies

**Catalogue review, 31 December 2026 UTC.** No agreement was accepted, request submitted, account created or clinical file downloaded. These counts describe different resources. A participant with a regional measurement need not have an available 3D image.

## AddNeuroMed and ANMerge

[Birkenbihl and colleagues](https://doi.org/10.3233/JAD-200948) describe six European centers, 1.5 T structural T1 imaging at baseline, month 3 and month 12, clinical diagnoses and information on age, sex and education. ANMerge covers several recruitment sources. Its table of modalities reports 1,702 clinical participants and 453 with MRI data. The latter corresponds to 26.6% of the clinical total. No class-by-site estimate for original full-volume scans follows from this number.

- The [ANMerge release](https://doi.org/10.7303/syn22252881) is a useful application candidate for site transfer with 1.5 T scanners. Check the [original image collection](https://www.synapse.org/Synapse:syn16807688), the curated clinical tables and the [versioned crosswalk](https://www.synapse.org/Synapse:syn22023005) together. Public catalogue metadata showed 1,067 entries in the [nested imaging folder](https://www.synapse.org/Synapse:syn16784230). These are catalogue entries. We did not count scans or people from filenames.
- The [curator’s explanation](https://www.synapse.org/Synapse:syn2790911/discussion/threadId=8006) describes changes in visit coding, month-three imaging that can lack a matching assessment and possible gaps between raw and processed releases. Verify the assessment and scan dates at each center. Do not assign a diagnosis using visit order or carry one across missing visits. A volume table cannot replace an image.
- [The publication](https://doi.org/10.3233/JAD-200948) describes a Synapse account, collaborator certificates, project proposal and citation commitments. Confirm the current [portal process](https://help.adknowledgeportal.org/apd/faq), permissions for model work, review requirements and output restrictions first. Keep original and updated identifiers in an authorized environment.

## AMYPAD

The [MRI paper](https://doi.org/10.1038/s41597-026-07988-5) and [consortium account](https://amypad.eu/news/recent-news/new-paper-describing-the-amypad-multimodal-mri-dataset/) describe 2,759 people from ten European cohorts with normal cognition or MCI. Use this as a possible resource for scanner comparisons, longitudinal stability and the secondary MCI question. The imaging sample cannot by itself support the primary AD comparison.

The [June 2026 release](https://amypad.eu/news/recent-news/new-amypad-raw-and-rarmonised-datasets-now-available/) has different parent cohorts and totals in the raw and harmonized datasets. It includes demographic, cognitive and biomarker information. Do not add these releases to one another or to EPAD or DELCODE without linkage. Check measurement definitions, missingness, structural T1 availability, scan dates, field strength, scanner changes and overlap within the [approved workspace](https://www.alzheimersdata.org/amypad). The [separate patient-management study](https://doi.org/10.1002/alz.12696) includes memory-clinic referrals. Membership in that study does not establish an eligible AD diagnosis or healthy control.

## Decision sequence

1. Ask the custodian to determine whether the exact images, linked visit data, demographic fields and intended model analyses are permitted. Keep authorization and every export decision with the appropriate institution.
2. Check one prespecified index scan per unique person, diagnosis timing, source-specific demographic definitions, acquisition location, training overlap and unusable images. Include every processing failure in the eligible denominator.
3. Establish whether each institution can supply both groups and enough eligible participants under the [planned comparison](protocol.md). Keep development, calibration, independent assessment and repeated imaging distinct. Do not select an institution by its observed model performance.
