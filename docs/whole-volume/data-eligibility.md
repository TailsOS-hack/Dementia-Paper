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

## Additional hospital and population studies in Asia

- The [BCAS cohort in Zhejiang, China](https://doi.org/10.1186/s13195-025-01937-x) is a candidate for a future memory-clinic comparison. Baseline MRI was reported for 346 of the first 1,013 participants. The protocol includes three-dimensional T1 MPRAGE at 1.5 T, age, sex, education and multidisciplinary assessment of unimpaired cognition, MCI and AD dementia. Participants came with cognitive concerns. Check the definition of controls, MRI availability by diagnostic group, assessment timing and the contribution of imaging to diagnosis before proposing a comparison. [The authors](https://pmc.ncbi.nlm.nih.gov/articles/PMC12837085/) describe investigator requests and restrictions on sharing. Access to original MRI or transfer outside China is unconfirmed.
- The [LASI-DAD Wave 2 imaging portal](https://lasi-dad-neuroimaging.org/index.html) reports 638 participants aged 60 or older from 11 sites in India, with 3 T MRI and possible linkage to cognitive and sociodemographic measures. Imaging requires institutional access, an agreement and review. Linkage to other data must occur inside the designated enclave, with export limited to permitted statistical summaries and programs. [Wave 2 methods](https://doi.org/10.1111/jgs.19252) describe a consensus dementia severity assessment. Neither a severity rating nor a reported prior diagnosis establishes the required visit-specific AD etiology. Verify that an appropriate independent etiological assessment exists before considering binary evaluation. Otherwise consider technical transfer only, in an approved setting.

These are literature leads. No application, data linkage, training or evaluation took place with either source.

## Additional Korean sources

The [K-ROAD description](https://doi.org/10.12779/dnd.2024.23.4.212) documents several prospective cohorts across hospitals, clinically assessed unimpaired cognition, MCI and Alzheimer’s dementia, and a standardized 1 mm, 3 T T1 protocol for a subset. A published Samsung Medical Center analysis included both 3D T1 MRI and amyloid PET for 575 unimpaired participants, 576 with MCI and 437 with Alzheimer’s dementia. These are counts at **one** center. They cannot supply independent evidence from several hospitals. Other diagnoses in the registry require separate handling. The detailed social and demographic collection, including age, sex, education and literacy, is explicitly described for the PREMIER and LLOD components. Confirm what actually accompanies each imaging visit.

This is a high-priority lead for independent review. A [related study's data availability statement](https://doi.org/10.1038/s41467-026-68732-6) describes requests subject to institutional review and agreements. No rights to this broader cohort or its original scans are implied. Verify the actual acquisition institution, assessment timing, effect of including PET-selected people, clinical versus biomarker definitions, overlap across Korean registries and eligibility for on-site analysis. Never include additional diagnoses or use PET status to silently replace the clinical reference.

[Korea AI-Hub's dementia imaging listing](https://aihub.or.kr/aihubdata/data/view.do?dataSetSn=227) advertises approximately 280,000 MRI DICOM images and specialist labels, sex and age groups. This figure counts images. It does not establish the number of people, complete structural T1 series or independently adjudicated diagnoses. The listing limits application eligibility to Korean nationals. Treat access as unconfirmed and check original series geometry, age granularity, diagnosis definitions, site linkage and cohort overlap. No application was made to either source.

## Region labels for technical comparison

[CoBrALab](https://github.com/CoBrALab/atlases) supplies high-resolution research atlases. Use only the five T1 references and relevant anatomical labels in the [V2 comparison](anatomical-agreement.md). The source is reserved for this technical role. These healthy volunteers cannot augment the clinical controls. The prospective prior-use screen also covers atlas names and source publications.

A [separate paired 3 T and 7 T study](https://doi.org/10.1038/s41597-025-04586-9) and [public instructions](https://doi.org/10.25452/figshare.plus.26075713) describe 20 younger adults and manual hippocampal subfield outlines. The outlines refer to 7 T T2-weighted images. A T1 comparison would depend on registration across contrasts and possibly across field strengths, a different question. We reviewed the paper, listing and text documentation only. No images or annotations from this source were used.

## German multicenter candidate and a closed benchmark

[DELCODE](https://www.dzne.de/en/research/studies/clinical-studies/delcode/) is a high-priority candidate for a blinded feasibility review. The [design paper](https://doi.org/10.1186/s13195-017-0314-2) describes ten university-based memory centers, clinically assessed referrals and separately recruited controls. Verify age, sex, education, clinical assessment timing and the role of MRI in assigning each diagnosis. Treat subjective cognitive decline and relatives recruited on the basis of family history separately. Confirm the locations where the structural scans were acquired. A recruitment center alone cannot establish an independent imaging site.

[Nemali and colleagues](https://doi.org/10.1016/j.compbiomed.2025.110829) reported a 1,079-person baseline cohort including 236 cognitively normal participants, 191 with MCI and 126 with AD. Among all diagnostic groups, 973 people aged 60 to 89 had T1 imaging and 943 remained in that analysis after quality exclusions. These totals do not establish matched cases by center, eligible independent scans or adequate power for this protocol. The [DZNE Clinical Research Platform](https://www.dzne.de/en/research/research-areas/clinical-research/for-researchers/) describes parameter review and formal requests. Verify rights for original images, derived outputs, local computation, retention and publication. No application or linkage was made.

The historic [CADDementia benchmark](https://doi.org/10.1016/j.neuroimage.2015.01.048) paired T1 scans with age, gender and scanner information. Its [overview](https://caddementia.grand-challenge.org/About/) lists 30 labeled training cases and a blinded test set from three centers. The [current notice](https://caddementia.grand-challenge.org/Home/) says participation closed in October 2024. Do not rely on earlier registration instructions or treat this benchmark as an available source.

The [DELCODE catalog review](delcode.md) checks which fields to distinguish, including a specific coding conflict between screening, study group and follow-up diagnosis. An [illustrative recruitment analysis](site-capacity.md) bounds what candidate totals could support under explicit assumptions. Neither the dictionary nor the published totals provide eligible counts by acquisition institution.

## BrainLat development allocation

The [WHV-L1 intake plan](brainlat-development.md) assigns the BrainLat family to research development only. The openly distributed PT010 component is a separate access route with a mapped roster and scan manifest. Use its per-person mapping for duplicate control. The direct Synapse route was not used for imaging. The two qualifying contributing centers have different source class distributions and incomplete acquisition records. The public fields cannot establish assessment timing, complete identity linkage or an independent clinical reference. They do not satisfy the prospective study requirements.

## European scanner mix and lower-field imaging

The [aggregate composition check](source-composition.md) details EDSD and the Alzheimer’s Disease Repository Without Borders (ARWiBo). Confirm the delivered denominator independently. The published EDSD device table counts diffusion images, and the selected ARWiBo sample is age restricted. [neuGRID](https://www.neugrid2.eu/index.php/data-portfolio/) requires a form and data use agreement even for these open-access listings. Neither cohort has been acquired. No center was designated a test site from published counts alone.

## DICOM, demographics and competing causes of impairment in North America

The [first Mayo Clinic Study of Aging release report](https://doi.org/10.1002/alz.091346) describes 5,925 people with clinical records. The MRI subset comprised 1,802 people. The report lists de-identified DICOM images, facial modification of T1 and FLAIR images, repeat visits, age, sex and self-reported race and ethnicity. This could support assessment of a DICOM workflow under demographic and acquisition differences. The listed cognitive status categories include dementia. Dementia without a verified etiology cannot qualify as the AD endpoint.

- Distinguish the [GAAIN subset](https://www.gaaindata.org/partner/MCSA) from the full Mayo study and from a separate approved extract. The [provider dictionary](https://www.mayo.edu/research/centers-programs/alzheimers-disease-research-center/research-activities/mayo-clinic-study-aging/for-researchers/data-sharing-resources/data-dictionary) describes demographics at baseline, repeated clinical assessments, and scan-specific summaries including FreeSurfer measurements. A table of regional volumes cannot replace the original T1 series.
- Establish whether original DICOM data, acquisition parameters, assessment offsets, a visit-specific AD reference and source field definitions are available together. Record face processing and whether it affected brain coverage or the analysis metadata. Check overlap with other Mayo releases. Review the applicable [access process and agreement](https://www.mayo.edu/research/centers-programs/alzheimers-disease-research-center/research-activities/mayo-clinic-study-aging/for-researchers/data-sharing-resources) before relying on this source. Do not infer a downloadable roster or granted access from the abstract.

The [Ontario Neurodegenerative Disease Research Initiative longitudinal release](https://portal.conp.ca/dataset?id=projects%2Fbraincode_ONDRI_Foundation_Study_Baseline_Data_Release) lists 520 participants across several diseases. The [structural MRI report](https://pmc.ncbi.nlm.nih.gov/articles/PMC7431907/) describes 126 participants in a combined AD and MCI group. The [enrollment study](https://pmc.ncbi.nlm.nih.gov/articles/PMC7242844/) describes MRI review for competing causes of impairment. This is relevant to selection bias. The same imaging information used to exclude participants could make a classification task easier than in a referral clinic.

- Investigate this source for a separate challenge involving competing conditions and incidental findings. Do not count MCI as AD or treat other diagnoses, unaffected study partners or controls from another institution as matched CN. Check which demographic fields and original images are available by visit after the Brain-CODE controlled-access review. Keep the clinical reference independent of any new predictions.
- Neither assessment used participant data. No access request or agreement was submitted. No source above supplies eligible class counts for the proposed independent evaluation.

## Japanese longitudinal imaging

The [J-ADNI review](jadni.md) links the public clinical, demographic and scanner definitions to questions for an independent custodian. Separate the visit diagnosis from enrollment, image quality from clinical findings and repeated scans from independent people. Only public documentation was reviewed. The images and participant data require controlled access.

The [Brain/MINDS aging review](brain-minds.md) identifies a separate controlled 3 T DICOM release for a small technical and MCI study. Treat the English and Japanese population descriptions together with the registered cognitive and amyloid criteria. The public material gives no basis for counting a clinical AD dementia group or assuming complete demographic fields.

## Australian DICOM evaluation

The [AIBL review](aibl.md) separates the historical ADNI collaboration subset from broader study access. It identifies potential selection by imaging availability, two field strengths, clinical table checks and an opportunity to test complete scanner exports. Clinical and site eligibility remain unverified.

## Recruitment, reference labels and Korean multisite imaging

The [GARD and DPK review](korean-cohorts.md) distinguishes structural imaging counts from eligible volume and diagnosis pairs. It identifies a potential control-selection effect, a discrepancy in registry denominators, and a calculation of how many hospitals could possibly meet the proposed precision target. The review used public documents only.

## Routine clinical referrals and scanner diversity in the United Kingdom

[Oxford Brain Health Clinic and NHS Scotland Brain Health Data](clinical-scanners.md) could help distinguish selective MRI completion from reader failure under varied scanner conditions. The Oxford publication has a group without a diagnosis. Confirm normal cognition independently. The Scottish dementia comparison used earlier scans with subsequent diagnoses and needs a different reference design for the cross-sectional endpoint. Both require governance review and source confirmation.

## Additional sources for demographic and scanner checks

The [HABS-HD review](habs-hd.md) examines a study of diverse communities in Texas. Clinical status, imaging measurements and permission for original images need separate checks. The [South London review](south-london.md) assesses a routine imaging archive with electronic records. Its reported counts require reconciliation. Neither review supplies new individual data or a clinical test.

## Original MRI availability and visit timing in Europe

The [European release review](european-access.md) distinguishes original AddNeuroMed scans from ANMerge measurements and separates the AMYPAD MRI sample from broader study releases. Access and record linkage remain unverified. Consider the 1.5 T clinical sample only after both are confirmed. Keep the non-dementia imaging population separate from the primary comparison.

## Biomarker-supported groups and combined clinical labels

[Amsterdam, BioFINDER-2 and Ontario Parallel Pathways](clinical-access-checks.md) illustrate three different challenges. MRI may inform the clinical workup, biomarker selection changes the control population and a combined AD/MCI code cannot support either endpoint. Published counts support planning only.

## Shanghai and two-site MCI feasibility

The [demographic denominator review](clinical-denominators.md) distinguishes diagnostic subgroups, enrollment, MRI availability and eligibility. It records unresolved arithmetic in the Shanghai study and limits on the number of BioFIND participants with MRI in each group. No study access was obtained.
