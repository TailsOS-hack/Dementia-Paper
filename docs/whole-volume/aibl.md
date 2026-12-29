# AIBL as a possible external DICOM evaluation

**Public documentation review, 29 December 2026 UTC.** The Australian Imaging, Biomarkers and Lifestyle study (AIBL) is a candidate for evaluating an entire imaging workflow. This is a feasibility review for an independent custodian. No application, individual clinical table, imaging download or model test was involved. No release has been allocated.

## Why the exact release matters

The [research team](https://aibl.org.au/collaboration/) distinguishes an ADNI collaboration subset from data supplied through a separate expression of interest. The [subset description](https://data.aibl.org.au/adni/) links provision to participants with both MR and PET imaging. The [imaging notes](https://data.aibl.org.au/adni/imaging.html) describe a further restriction to conforming series, including structural MPRAGE in raw DICOM at 1.5 and 3 tesla. Some early baseline acquisitions were omitted. A model tested on that subset could miss the very failures expected with a routine hospital export. Request the joint distribution of release eligibility, site, imaging visit, available series and diagnostic group before assigning a role. Never combine denominators from the two access routes.

The [cohort report](https://pmc.ncbi.nlm.nih.gov/articles/PMC8293663/) describes 2,359 participants across the broader study and a clinical review distinguishing AD dementia, MCI, two cognitively normal groups distinguished by subjective memory complaints and another impairment group. That total gives no eligible MRI count. Check whether the more limited extract preserves the distinctions, the visit-level etiology and the criteria used. Do not infer AD from a score, a scan or a later diagnosis. Retain both complaint strata within confirmed normal cognition when permitted by the protocol. Preserve the source flag and compare the strata separately where supported. Keep other causes outside the binary endpoint and MCI separate across all visits.

## What to verify before any model is available

| Question | Evidence to request | Reason to pause |
| --- | --- | --- |
| Are the right images present? | Original complete pre-contrast 3D T1 series, mapped acquisition identifiers, processing history and physical frame geometry | A series title cannot establish modality, completeness, geometry or scoring eligibility |
| Which clinical visit supplies the reference? | Link registry and visit records to diagnosis and MRI metadata, confirm the actual assessment interval and check whether the reader saw the index MRI | A shared visit code alone cannot resolve disputed labels or an unknown time difference |
| What is the age at the scan? | An approved clinical value or derivation at acquisition, category definitions, date shifting and rounding procedure | Birth information, age and recorded gender in DICOM headers are unreliable for this extract |
| What do the other demographic variables mean? | Recorded field definitions, mapping history, unknown categories and availability by class and site, including education if present | Missing columns stay unknown. Never reconstruct a personal attribute from anatomy, location or identity |
| Are the physical sites independent? | A confidential map from study site, scanner and period to actual acquisition institution plus a custodian overlap check | Two enrollment codes alone cannot establish two eligible acquisition sites |
| What is left after intake? | Unique people with eligible scans, clinical exclusions and technical failures separately, by class and acquisition institution | [Precision checks](site-capacity.md) use actual denominators. A withheld score remains a failure in the whole-process analysis |

The [non-imaging inventory](https://data.aibl.org.au/adni/nonimaging.php) lists a participant table, visit and registry tables, diagnostic history and acquisition metadata. It warns that the mapping to ADNI is incomplete. Freeze one dated extract and its own field definitions, then confirm local availability, join cardinalities and the meaning of missing codes. Use the clinical tables for demographics. Keep any clinical variables and PET results outside the MRI-only predictor.

## A useful test even with limited class counts

Subject to approval, count exports at each point from the original selected acquisition through series selection, decoding, geometry review, tissue coverage, scoring and the final displayed result. Reconcile raw DICOM with a separately verified conversion of the same series in the same private environment. Check decoded signal, patient-space orientation, first and last physical planes, per-plane contribution, classifier score and sign of the explanation. Retain discrepancies without changing selection or tuning. Count the person once. This can expose implementation failures even if the data cannot support a precise clinical comparison. It also tests the full input process beyond the [controlled re-encoding checks](orientation-results.md).

Lock the [index rule and privacy checks](data-eligibility.md), preprocessing, thresholds, comparisons, numerical tolerances and reporting plan before opening a candidate external set. [Independent review](protocol.md), permissions and disjointness from every development and pretraining source remain prerequisites. A matching image hash can reveal overlap. A negative hash screen cannot rule out reuse of another visit or processing version.
