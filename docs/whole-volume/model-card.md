# Cortex 1.6 model card

**Research only · WHV-P1 E · 29 December 2026 UTC.** **Review in progress.** The [release review](release-integrity.md) found a conflict in data used for additional evaluations. Treat the BrainLat comparisons below as provisional historical results. The pilot training group was separate. For changes since this build see [section thickness and model scores](series-resolution.md).

This is the three-network classifier in the local Cortex 1.6 research build. Version 1.6 adds a comparison of highlighted and matched regions. It retains the 1.5 classifier, input checks, score calibration and decision rule. Other experiments on this branch do not change the installed weights. There is no independent clinical validation. Do not use the result to diagnose or exclude a condition, estimate a person's risk, decide who receives care, guide treatment or predict progression from mild cognitive impairment (MCI).

## Task and intended use

A researcher with authorized, de-identified data can inspect a structural brain MRI, compare the model score against a fixed cutoff and examine its sensitivity to changes in the input. The output labels correspond to the **source groups** Alzheimer’s dementia (AD) and cognitively normal controls (CN). The study cannot establish biological AD or the cause of a participant’s symptoms. Other forms of dementia, mixed disease and real referral populations remain untested. MCI is a [separate descriptive analysis](secondary-analyses.md).

Use a trusted, isolated local machine. Check the permission to process the actual images and their metadata, including recognizable anatomy and text within the pixels. Neither local computation nor removal of identifying header fields alone guarantees de-identification. Keep original and derived images, case results, model files and local logs private.

## What the model sees

1. Select one complete original 3D pre-contrast T1 series. Inspect physical ordering and coverage in the original frames. A single planar image is a preview. A supported multi-frame object can contain the complete series. See the [series checks](series-review.md) and [technical reader evidence](dicom-evidence.md).
2. Estimate anatomy at 1 mm with [SynthSeg](https://doi.org/10.1016/j.media.2023.102789). Return the estimates to the source geometry. Integrate masked, normalized intensity, foreground occupancy and eight tissue channels into a 64 × 64 × 64 grid. Every brain-bearing plane must have geometric support. The reduction loses spatial detail. An error in the estimated tissue can change many inputs together.
3. Each of the three [3D networks](../../cortex/networks.py) has 25,213 fitted parameters. It pools 20 learned channels and adds a linear function of eight standardized tissue fractions. Average the three raw outputs. If that mean is z, the score is the sigmoid of approximately 0.7202201 × z + 0.5936295. Assign AD at or above 0.5349122. The stored values control the call. The interface rounds for display. A score of 0.7 does **not** imply 70% personal risk.
4. Review the scan even if a score appears. Check both sides, field of view, correct sequence, tissue estimates and motion. Withhold interpretation whenever the input is doubtful. Missing scores belong in the failure count. Never count a rejection as a control. Clear the case between uses.

## How it was fitted

The [Besga release](https://doi.org/10.5281/zenodo.3935636) of [original structural MRI and clinical tables](release-reconstruction.md) provided the 32 historical training participants, including 21 AD cases and 11 controls. Each person contributed one scan. No slice was used as an independently labeled example. The [training protocol](protocol.md) used four participant folds, three seeds (101, 307, 809) and 36 epochs. We selected E over a 3D intensity model by balanced accuracy on out-of-fold training predictions. Calibration and cutoff selection used those same predictions. The cutoff sought at least 90% sensitivity in that fitting sample. We then refitted the three networks on the 32 training participants.

All 43 development participants, including the 11 historical validation participants, passed processing. Ages ranged from 56 to 89. The codes in the source gender field lack a verified mapping here. The sample cannot support claims of comparable accuracy by sex, racial or ethnic group, socioeconomic background, institution or scanner. The 11 historical **test** participants are a different group and were kept out of this work.

## How often the decisions were wrong

| Comparison | Correct AD | Correct CN | Balanced accuracy | AUROC | Brier loss |
| --- | ---: | ---: | ---: | ---: | ---: |
| Reused historical validation | 6 / 7 | 3 / 4 | 80.4% | 0.750 | 0.154 |
| Nested training comparison | 20 / 21 | 6 / 11 | 74.9% | 0.771 | 0.186 |
| Original cutoff fitting | 19 / 21 | 7 / 11 | 77.1% | 0.779 | 0.184 |

In historical validation, the exact binomial 95% intervals span 42.1–99.6% for sensitivity and 19.4–99.4% for specificity. The matched nine-position model got 10 of 11 labels right, the all-axial model 6 of 11 and this model 9 of 11. A separate regional model and age alone each got 9 of 11 right. The historical validation group had been studied before. These counts cannot establish a winning architecture. The last two rows refer to the **same** 32 people. In the [nested comparison](paired-results.md), refitting calibration and the cutoff without the evaluated fold gave different models from the final refit. Neither the reused data nor these intervals capture new-center performance. See [threshold sensitivity](threshold-results.md) and [training reproduction](core-reproduction.md).

## What happened in two additional development groups?

We applied the **unchanged P1 E weights and cutoff** to [the 249 planned BrainLat records](center-coverage.md) using their prepared MRI volumes. P1 saw neither group during fitting. These groups now contribute to separate development work. The numbers measure agreement with [source diagnoses](clinical-reference.md) and do not test the original DICOM export path. We did not assess P1 on its own training group.

| Source | Correct AD / planned | Correct CN / planned | Scored | Balanced accuracy, all | Balanced accuracy, scored | AUROC, scored |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Bogotá | 12 / 22 | 36 / 45 | 67 / 67 | 67.3% | 67.3% | 0.780 |
| Santiago | 66 / 107 | 63 / 75 | 159 / 182 | 72.8% | 82.3% | 0.896 |

- In Bogotá the model missed 10 AD cases and flagged nine controls. Sensitivity was 54.5% (exact 95% interval 32.2–75.6%) and specificity was 80.0% (65.4–90.4%).
- In Santiago it missed 24 **scored** AD cases and flagged six controls. Another 17 AD cases and six controls had no score. Counting unavailable results as failures in their respective classes gave sensitivity of 61.7% (51.8–70.9%) and specificity of 84.0% (73.7–91.4%).
- AUROC measures how often the score ranks an available AD case above an available control, giving half credit for ties. Even with a high AUROC in Santiago, 41 of 107 AD cases did not receive a correct flag. A clinical interpretation of the displayed threshold is unsupported.

We [checked the counts and intervals](center-verification.md) separately from the first calculation. No new threshold was fitted. These exact class intervals condition on the chosen classifier and groups. They cannot estimate performance in other hospitals. Source material comes from [Prado et al.](https://doi.org/10.1038/s41597-023-02806-8) via [Cerri et al.](https://doi.org/10.1038/s41597-026-07688-0) under the [documented noncommercial research conditions](brainlat-development.md).

## Where the result can mislead

- **Motion and resolution.** After [simulated motion or resolution loss](paired-results.md), the full pipeline flagged two of four controls in each condition, up from one on the originals. One AD case was missed on the originals and none with either alteration. Each row describes the same 11 people.
- **Age and scanner mix.** Among volunteers from [two cities](aging-results.md), 14 of 120 older participants and none of the 180 scored younger participants crossed the cutoff. No clinical reference was available to define errors. In a [repeat-scan study](technical-results.md) of 20 volunteers, 18 of 165 acquisitions failed coverage checks. All 147 successful scores were below threshold. This gives little information about decisions near the cutoff.
- **Heatmaps.** The last feature grid is 16 × 16 × 16. Cortex displays an upsampled, score-specific gradient-weighted field. Removing the learned spatial term left all 11 reused decisions unchanged. Under [two alternative feature references](reference-results.md), the same scores produced different maps. In the eight cases with adequate positive AD support, the mean Dice overlap of the highest tenth with the original map was 0.620 with a foreground reference and 0.268 with a tissue-specific reference. [Intervention tests](native-results.md) measure sensitivity to an edit. They cannot show disease location or tissue injury. A missing positive map must stay missing.
- **Test this map.** Cortex [blurs selected blocks](map-intervention.md) in copies of the model input. It keeps the target fixed and measures score changes after altering normalized MRI intensity, estimated anatomy or both. In 11 reused cases, the mean extra drop versus matched blocks was [4.277 points for both inputs together](map-intervention-results.md) on the original map. It was 4.270 for anatomy alone and 0.0066 for intensity alone. Alternative references changed the result. Matching was approximate. These are artificial edits to processed inputs. They cannot show whether a region is diseased, establish the importance of raw MRI intensity to segmentation or determine that a prediction is correct.
- **Numerical sensitivity.** Recalculating the installed decision threshold after each possible [omission of one or two calibration records](cutoff-band-results.md) preserved both validation mistakes. In a different [out-of-fold audit](centering-results.md), one prediction exactly at its own threshold changed during single-volume scoring. Treat a borderline call with particular caution. Use the same numerical path throughout an independent evaluation.
- **Storage and geometry.** A repeated nonconstant frame, a uniform interior plane or conflicting position indices can block reconstruction even when files are readable. Review the [limits of these checks](series-review.md). [Packaged orientation tests](orientation-results.md) check whether changing storage alone can move the output. Agreement in those tests cannot establish performance on oblique acquisitions, malformed metadata, other conditions or unseen equipment.

## Before any broader use

Keep this build and the [model selection record](progress.md) separate from later research. The private classifier is identified by the sealed WHV-P1 selection. No weights or participant images accompany this card. Confirm provenance and permissions, resolve participant linkage and reference standards, and lock any new model on separate development sites. Measure failures, calibration, harms and subgroup performance in independently held populations. Human factors, workflow, monitoring, privacy, safety, ethics and any applicable regulatory review would require separate assessment.

Reporting references include [Model Cards for Model Reporting](https://doi.org/10.1145/3287560.3287596), [TRIPOD+AI](https://doi.org/10.1136/bmj-2023-078378) and [DECIDE-AI](https://doi.org/10.1136/bmj-2022-070904).
