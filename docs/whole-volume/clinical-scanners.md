# Can a clinical imaging archive test Cortex?

**Source review only, 29 December 2026 UTC.** No application, data transfer, new research contact or permission has been obtained. No person, scan or diagnosis from these resources entered the study. These are possible sources for testing under supervision within a future authorized environment. Use the [eligibility and custody rules](data-eligibility.md) before any study. Neither set of published counts establishes a sample for the [primary comparison](protocol.md).

Also see the [South London and Maudsley Image Bank review](south-london.md) for an additional clinical imaging source, questions about record linkage and the limits of using an absence of diagnosis as a clinical reference.

## Oxford Brain Health Clinic

The [Oxford clinical protocol and initial results](https://doi.org/10.1016/j.nicl.2022.103273) describe memory service referrals and a 3 T examination with a 1 mm T1 MPRAGE. Figure 2 reports different attendance, scan completion, permission and research completion counts. Among 108 attendees, 100 finished the clinical scans, 95 consented to research use of their clinical MRI, and 47 completed all the additional research scans. Requiring the extra sequences for a T1 experiment could select people better able to tolerate prolonged scanning.

Table 3 gives an age range of 66 to 101 years and 47 male and 48 female entries in the sex field. Of those 95 people, 48 had an AD code, 26 an MCI code, 11 no diagnosis, and 10 another diagnosis. The 11 without a diagnosis cannot be assumed cognitively normal. MCI remains a separate analysis. A later [clinic study](https://doi.org/10.1038/s41598-025-91178-7) includes attendees from a period overlapping the first. Do not combine the two totals as distinct people.

The [research team](https://oxfordhealthbrc.nihr.ac.uk/oxford-brain-health-clinic/researchers/) describes clinical and demographic data plus **derived imaging measures**. Confirm the availability of the original volume, orientation and sequence metadata, source DICOM, consent status and visit-specific fields in a dated release. Request the actual reference definition, the timing and independence of the diagnosis from imaging, and documented cognitive assessment of potential controls. Confirm the current access path with the provider. A [metadata listing](https://discover.metadata.works/browser/dataset/1137/6) describes a virtual desktop and the provider describes committee review, registration and agreements. Do not assume the downloadable files needed for the app exist.

**Useful question.** What fraction of clinical referrals can supply a usable structural MRI? Among those permitted for research, measure intake, geometry, segmentation, score and display failures by age, reported sex, image quality and competing diagnosis. Track the referral, invitation, scan and consent denominators separately. Establish the control group and the clinical index before considering a diagnostic study.

## NHS Scotland Brain Health Data

The [national study](https://doi.org/10.1093/gigascience/giag072) describes an archive with 417,341 MRI studies from 2010 through 2018. The requested MRI subset in SCANDAN spanned 35 hospitals and 27 scanner models. The authors report that 94% of scans were acquired at 1.5 T. The study reports age at scan, recorded sex and the Scottish Index of Multiple Deprivation. The area measure cannot establish any individual's income, education or self-identified background.

| Published step | Unit | Count | Interpretation |
| --- | --- | ---: | --- |
| MRI requested | studies | 21,418 | A subset of a national archive |
| MRI received | studies | 21,197 | 221 withheld for privacy |
| T1 before series filters | series | 27,627 | Several series may belong to one person |
| T1 retained in Table 4 | series | 13,651 | Before confirming the 3D protocol and final conversion |
| Selected MRI studies before final failures | studies | 15,558 | Includes T2 and FLAIR pathways |

Table 4 permits a check on the T1 count. Removing 1,290 series without the brain, 4,670 with a partial brain, 2,707 with other body parts, 3,153 with contrast or angiography and 2,156 additional series leaves 13,651. These sequence labels do not establish complete precontrast 3D T1 acquisitions. The report also states that 277 of 15,558 studies failed conversion or later processing, which leaves 15,281. The separate counts of 8,145 cases and 7,236 controls sum to 15,381. Resolve the difference of 100 and the distinction between studies and people with the custodian. Neither number is an eligible T1 denominator.

**Timing and reference.** The published dementia comparison required scans more than a year before diagnosis. AD mentions were nonexclusive. Controls were selected using linked records. Neither a future code nor absence of a dementia code establishes the clinical state on the imaging date. Do not convert that comparison to a cross-sectional AD-versus-control test. In particular, 3,774 records with some mention of AD provide no count of adjudicated, contemporaneous, unique AD cases with complete 3D T1.

**Useful question.** Can the reader reliably sort, identify and safely withhold unsupported series from a routine clinical archive? For a future blinded sample retain partial scans, contrast, localizers, uncommon vendors and uncertain sequences for technical review. Have qualified readers assess original geometry, coverage and sequence independently of Cortex. Measure wrong-series acceptance, incorrect withholding and loss of patient coverage, including reviewer disagreements. Include hospitals with zero usable scans. A prefiltered set containing only readable files cannot measure this.

The paper directs applications to the Electronic Data Research and Innovation Service and the NHS Scotland Public Benefit and Privacy Panel for Health and Social Care. Verify the current governance procedure, software review, data controller, secure environment and output review. Never load clinical archive data into a personal build. An authorized technical study would need the same frozen algorithms and separately verified numerical equivalence inside the provider environment.

## Conditions for a later field study

- Confirm who was eligible, approached, scanned and covered by authorization, in that order. Obtain blinded counts before image or diagnosis access. Keep people distinct from visits, studies, series and frames.
- Keep technical sampling independent of admission by the reader. A separate consecutive-referral sample can measure prevalence and workflow. A sampled challenge set can reveal failure mechanisms. Report both designs and their denominators separately.
- Verify demographics and acquisition details at the visit. Document missingness and coding changes. Do not pool overlapping cohorts or infer personal characteristics from the hospital or postcode.
- Only a separate clinically adjudicated sample with eligible controls and matching assessment dates can address the diagnostic endpoint. Preserve the clinical test firewall. Study unassisted clinical care separately before any proposal to show model outputs to clinicians.
