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

Alternates include [AIBL](https://data.aibl.org.au/adni/), [EDSD](https://www.neugrid2.eu/index.php/data-portfolio/), [ANMerge](https://doi.org/10.7303/syn22252881), [OASIS-3](https://knightadrc.wustl.edu/professionals-clinicians/request-center-resources/) and [J-ADNI](https://humandbs-production.ddbj.nig.ac.jp/en/research/hum0043). Confirm original T1 availability, participant-level linkage, permissions, enrolment criteria and actual demographic coverage. Avoid derivative mirrors and repeated participants.

## Before intake

- Record the release, access authority, team, use and publication conditions, retention, ethics review and consent or waiver basis. Keep restricted records encrypted with least privilege. Check storage location and the rules for weights and derived measurements.
- Verify acquisition site and scanner, age at scan, raw reported demographic categories, education, assessment dates or approved offsets, reference standard and cause. Preserve missing and unknown categories. Never infer a demographic group from anatomy, a numeric code without its dictionary, institution or nationality.
- Screen headers, burned-in text and recognizable facial anatomy locally. Keep identifiers, matching keys, raw and derived scans, embeddings, maps, individual results, weights and logs out of public tools and repositories.
- Resolve global identity and source aliases before splitting. Link all visits and repeated scans. Block duplicates across historical, pretraining, development and final cohorts. Absence of exact duplicate pixels alone is insufficient.

## Index scan and analysis

Choose the first eligible complete structural T1 with an in-window assessment. Break same-day scan ties by a fixed blinded quality rule and then series key. Match the nearest assessment within 180 days before inspecting diagnoses, preferring the earlier date on ties. Exclude unresolved conflicts and mixed or unclear diagnoses. Do not skip a closer visit to recruit a preferred class. Assign exactly one role across visits, including MCI. Repeat with a 90-day window on the same index series.

An independent custodian supplies only blinded feasibility counts until protocol, splits, models and evaluation code are locked. Count people retained and excluded at each stage by source, true acquisition site and class. Review demographic missingness, diagnostic mix, label consistency, class balance and power before releasing any evaluation data. Apply provider-specific disclosure limits. Unavailable or unreviewed inputs keep the confirmatory gate closed.

## Acquisition update

The [Knight ADRC resource office](https://knightadrc.wustl.edu/professionals-clinicians/request-center-resources/) posted a December 2026 OASIS access interruption. Recheck that notice before planning acquisition. [Cardenas and colleagues' Dryad release](https://doi.org/10.7272/Q6MW2F2N) is another structural MRI lead. The provider [requires sign-in](https://blog.datadryad.org/2026/12/18/bots-force-dryad-to-require-log-in-to-download-open-data/) for downloads. No account, consent or agreement was created. Neither source is qualified.

Public repeat and age studies now have verified local T1 images and demographic linkage. See [ON-Harmony](repeatability.md) and [the two-site aging analysis](aging.md). They cannot supply a new balanced AD/CN evaluation. Treat their subjects as used in research.

## Proposed custodian check

The [feasibility module](../../cortex/study/qualification.py) is a synthetic-tested adjunct to the reviewed Round 3 controls. It has no path to authorize training or release. Run inside an independent custodian's environment. Source aliases, global pseudonyms, blinded quality ranks and common relative day offsets must be resolved in advance. An officer must verify the actual review documents, identity registries, rights, age and site linkage, and approved diagnostic mappings. A digest is a check on a document's identity, never evidence of approval on its own. A study should include professional review of scanner site and participant grouping, mixed diagnoses, secondary MCI definitions, subgroup disclosure and representativeness.

This extension chooses one eligible series before inspecting diagnoses. A closer mixed or conflicted assessment disqualifies that participant instead of allowing a later, more convenient class. It checks the 90-day sensitivity subset on the original index series. Subsequent processing failures remain in the denominator. It returns a private roster to the custodian, while the optional screen returns only flags. Do not publish the roster, row hashes, acquisition-site keys or small cells. The [power scenarios](../../cortex/study/power.py) exercise the original statistical implementation on explicit hypothetical assumptions. Any real calculation requires actual blinded site and class counts and clinical input.

## Additional screening, December 2026

A targeted [DataCite](https://api.datacite.org/) catalogue search used 13 overlapping queries combining dementia, AD, MCI, older age, structural MRI, demographic and data-release terms. This yielded 2,090 metadata rows, 1,581 distinct DOIs and 904 titles after HTML, case, punctuation and whitespace normalization. The queries were capped, results include versions and derived data, and titles are not cohorts. We also checked a [Neurobagel](https://neurobagel.org/) query returning 100 study entries with older participants. These are discovery efforts, not an exhaustive systematic review. They did not establish authority for another independent AD/CN evaluation.

- The [Complutense MEG Repository](https://doi.org/10.25493/SB0F-G2D) is a promising Spanish source with T1 MRI and multiple stages including AD, MCI and cognitively normal participants. The distribution page specifies restricted access through the provider. The public metadata license is insufficient. Verify actual T1 and diagnosis pairing, diagnostic standard, date offsets and demographics after authorization.
- The [Nigerian aging study](https://doi.org/10.1038/s41597-025-04743-0) describes a dementia group. Dementia alone does not meet this study's AD definition. [AMYPAD PNHS](https://pubmed.ncbi.nlm.nih.gov/43058145/) focuses on earlier stages. Clinical and access review would be needed before assigning roles.
- Examples of unsuitable substitutes include [longitudinal summary measures](https://doi.org/10.5281/zenodo.23565282), [AQP measurements](https://doi.org/10.5281/zenodo.8418118) and [visual ratings](https://doi.org/10.5281/zenodo.10445663). Require verified original volumetric T1 images linked to the appropriate visits before considering eligibility.
- [Michigan](mind.md) contributes a second MCI analysis. [Dallas](dallas.md) supports longitudinal technical and continuous biomarker checks. Three additional [age studies](age-training.md) supply reference measurements or technical transfer tests. No volunteers from these sources may be appended to the Besga control group.

## Custody update

The source screen now includes every OpenNeuro release used in the clinical development, MCI, motion, age, scanner and longitudinal studies, plus the [reader fixtures](dicom-evidence.md). It normalizes compatibility characters, case, punctuation and spacing in alias comparisons and blocks the complete participant if a related source, person or canonical pixel digest matches. This is only a supplement to independent identity and training-source review. Minimum numbers of institutions do not establish adequate denominators at each site. Flag incomplete site strata even if two other institutions in the same role contain both classes.

For an approved NACC request, the [provider FAQ](https://www.naccdata.org/data-file-faq/) distinguishes restoring an expired delivery link through support from requesting an updated file. A restored link alone does not establish imaging entitlement, study-specific rights, eligible clinical labels or independence. Keep correspondence and request identifiers out of the repository.

## Additional cohorts with multiple diagnostic groups

The [Korean Brain Aging Study for the Early Diagnosis and Prediction of Alzheimer's Disease](https://pmc.ncbi.nlm.nih.gov/articles/PMC5714729/) enrolled 591 participants, including 291 older cognitively normal participants, 139 with amnestic MCI and 87 with mild AD dementia. The published study includes a younger comparison group, age, gender, education and 3 T structural imaging. Enrolment is not a count of authorized, complete or eligible pairs. The [AI2D access description](https://pennlinc.github.io/AI2D/docs/datasets/KBASE/) specifies an agreement for raw data. Verify the current scope with the custodian, including whether linkage, external testing and an overlap review are possible. Do not infer transportability or demographic coverage from country alone.

The [Peng cerebellar release, version 4](https://doi.org/10.17632/tc7xmjbmfw.4) lists 21 NIfTI files of 586 KB in each of three structural folders. Its description reports SUIT preprocessing. The public listing did not establish complete native structural T1 coverage, participant-level demographics or scan-to-visit linkage. Exclude from whole-brain testing. This screen used public metadata only.

The [CIMA-Q data bank](https://www.cima-q.ca/en/data-cima-q/) reports 423 baseline participants in March 2026, including 68 controls, 181 with subjective cognitive decline, 137 with MCI and 37 with AD. Of the full roster, 307 had at least one MRI assessment. The [core scanner protocol](https://www.cdip-pcid.ca/_files/ugd/6e16ef_36023d58ae7a438da2f3f274184298a9.pdf) describes 3D T1 acquisition. The provider lists sociodemographic and clinical data. Access requires consortium membership, ethics approval, a user agreement with institutional signatures and committee review. Check cross-enrolment with other Canadian sources. Verify the eligible counts per clinical group and acquisition site. Do not classify subjective decline as a healthy control by default.

## Aligning the prospective binary matcher with the study index

On this study branch the [prospective binary matcher](../../research/dementia_round3/data.py) and the whole-volume [preflight](../../cortex/study/qualification.py) now share the [prior-use screen](../../research/dementia_round3/source_history.py). For Round 3 pass an acquisition-only screened inventory. Resolve series quality upstream without using labels. The matcher retains its scan identifier tie rule. Apply the same approved series decision for both pipelines. Require agreement on the selected scan and visit before permitting any analysis. Recreate and independently verify all affected code and inventory receipts for the new version. The historical repository manifest records the prior snapshot.

- A first in-window scan with MCI, mixed etiology, unresolved conflict or missing reference cannot be replaced by a later convenient AD or control visit. The binary matcher excludes these cases. Use the separate protected MCI roster from the whole-volume workflow for the MCI analysis. The 90-day sensitivity cohort is a subset at the same index scan.
- Check the inventory source identifier and family, plus any aliases supplied as a list under `aliases`. Full manifest verification examines every supplied scan of an external participant, including later, repeat and excluded visits. An unknown source or missing prior-use declaration on these visits blocks admission. This screen does not discover undisclosed enrolment.
- Continue to verify independent identity, pixel, site, pretraining and alias registries with the custodian. No string list can identify an undisclosed renamed cohort. The prospective checks do not grant data access, remove the existing execution gates or change any reported historical model.

## Additional regional candidate

The [GeNED.ar resource in Argentina](https://doi.org/10.1016/j.neuroimage.2026.122117) describes 367 participants aged 18–94 with 3 T imaging and sociodemographic information. The clinical series includes 65 cognitively unimpaired participants, 37 with MCI, 24 in a combined AD or mixed-dementia category and six with vascular dementia. Keep the community sample separate. These counts cannot be treated as usable binary labels. In particular, the combined category needs independent etiologic separation and scan linkage. A [related access statement](https://doi.org/10.1038/s41467-026-76434-2) describes a request route. Confirm current MRI rights, scanner site, assessment timing, overlap with other Latin American studies and specific use in model evaluation. No access request was sent.
