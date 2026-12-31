# A DICOM feasibility study for the secondary MCI question

**Public documentation reviewed 31 December 2026 UTC.** The Brain/MINDS Human Brain Aging Imaging Study is a possible small test of series selection, image preparation and the secondary mild cognitive impairment (MCI) question. It cannot supply the primary contrast of Alzheimer’s dementia against controls. No files from the controlled release have been requested, received or analyzed.

## Reconcile the population before choosing any group

| Source | What the source establishes | What to verify |
| --- | --- | --- |
| [UMIN000017505 registration](https://center6.umin.ac.jp/cgi-open-bin/ctr_e/ctr_view.cgi?recptno=R000020292) | Target of 50 participants. Ages 60–90, both sexes eligible. The design distinguishes cognitive status from amyloid status. | Actual enrollment, original CDR and memory scores, diagnostic visit, interval to MRI, and availability of amyloid results |
| [Japanese study entry](https://humandbs-production.ddbj.nig.ac.jp/research/hum0250) | Description of 28 older adults without cognitive impairment and 11 with MCI | Confirm which if any of the 39 have the required consent, scans, dates and linked fields. A recruitment target exceeding this count does not establish attrition. |
| [English study entry](https://humandbs-production.ddbj.nig.ac.jp/en/research/hum0250) | Describes MCI and preclinical Alzheimer’s disease, without a split by imaging biomarker | Reconcile the two descriptions with the actual visit data. The English wording alone does not classify all cognitively unimpaired people as amyloid positive. |
| [Release JGAD000383](https://humandbs-production.ddbj.nig.ac.jp/en/dataset/JGAD000383) | Controlled access, Type I. Lists MRI, PET and cognitive tests. The age description is broad. | Obtain a field dictionary and institutional approval. Verify availability and missingness of age at scan, recorded sex, education and other collected demographics. |

The registration distinguishes participants with normal cognition by amyloid status. It also specifies separate criteria for MCI. Neither clinical MCI nor amyloid positivity alone establishes dementia. The registry describes eligibility. It cannot supply observed age or sex distributions. Do not infer a participant's group from a billing code, a test score in isolation or a scanner file. Preserve missing information.

## Test the complete export separately from classification

The [release summary](https://humandbs-production.ddbj.nig.ac.jp/en/hum0250-data-summary) lists structural MPRAGE or IRSPGR and five additional MRI sequence categories, all DICOM, with a 3 T GE Discovery MR750w scanner. It also describes a clinical workbook and separate processed amyloid PET. It does not guarantee that every person received every sequence. Confirm that released files retain consistent geometry after de-identification, that facial information has been addressed and that the image and assessment can be linked in the approved environment.

1. Under the [series selection protocol](arrival-study.md), document the exact archive version and the full set of series presented to a reader. Determine whether the release reflects the original clinical export or a curated subset. Have blinded readers establish which structural series, if any, is suitable. Keep failed and ambiguous studies.
2. Assess the menu on **all** offered series. Distinguish a missing structural series, a reader selection error, a rejected input and a processing failure. Do not route perfusion, diffusion, fMRI, T2, FLAIR or PET images into the T1 model. Avoid performance claims for a different scanner vendor based on this description.
3. Before using any participant for the secondary comparison, reconcile people and sites with [J-ADNI](jadni.md) and all other studies. Use the [original visit rules](data-eligibility.md), the prespecified MCI analysis and an independent custodian. If a patient or site is used to change the software, record this before considering any later validation role.
4. Even if all 11 people described as having MCI had eligible images, each single missing result would change a patient-level proportion by about nine percentage points. A technical pilot of this size can describe individual failure mechanisms privately. It cannot establish demographic performance or clinical readiness.

Keep archive names, visit-level records, small intersections, images and derived outputs inside the approved environment. Any future access would require a separate decision by the data holder and appropriate institutional oversight.
