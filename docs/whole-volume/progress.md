# Whole-volume progress

## 28 December 2026 · Protocol and source audit

- Reviewed the baseline at `84c1d731154d12103abf1adce5a57ad6f7bb6b8a` and recorded [historical exclusions and failures](previous-cohorts.md).
- Recorded a [coverage comparison and development protocol](protocol.md) before model fitting. The separate Round 3 clinical protocol is unchanged.
- Matched the 43 available Besga development records to original source groups, participant keys and the historical split. The 11 test scans are excluded from processing. Preprocessing is underway.
- Recorded [access and qualification requirements](data-eligibility.md). No additional source is certified for new clinical training or untouched evaluation.

Public milestones contain reviewed project code, synthetic checks, documentation and permitted aggregate evidence. Scans, individual records, predictions, maps, access details, model files and private execution traces stay outside this branch's updates. The historical manifest describes the base snapshot.

## 28 December 2026 · Pipeline and repeat scans

- Implemented physical-coordinate volume reduction, all six development arms, participant-level fold training, calibration, shortcut controls, a locked selection rule and score-matched Grad-CAM. See [reproduction steps](../../cortex/README.md).
- Verified the synthetic geometry, coverage, gradients, pooling, padding, fitting, threshold and attribution tests. The Apple GPU passed planar optimizer checks. Local 3D training uses CPU because the installed GPU backend lacks 3D average pooling.
- Found and acquired [ON-Harmony v2.0.1](repeatability.md) through its ordinary public release. Each of the 165 T1 objects passed its release checksum and linked to the 20-person age, sex and phase table. These data support a separate scanner repeatability analysis only.
- The new clinical study remains closed. Current preprocessing and technical checks establish no diagnostic performance.

## 28 December 2026 · Viewer and additional analyses

- Implemented the integrated [Cortex workflow](../../cortex/README.md) with DICOM series selection, four linked slice views, rotatable anatomy, volume rendering, cutaways and a score-matched 3D overlay. Synthetic checks exercise orientation, missing frames, multi-frame inputs, RLE, consent enforcement, cancellation, privacy boundaries and suppression of invalid predictions or blank maps.
- Reached full geometric coverage on all 43 development inputs. Among 7,552 acquired planes, 6,162 carried segmented tissue and 1,390 contained background only. Geometric support does not imply equal influence or native spatial resolution.
- Verified the 15 prediction-only historical MCI source files. Recorded [secondary analyses](secondary-analyses.md) and [scanner comparison details](repeatability.md) before opening the pilot validation results. Training is underway. The application and all estimates remain research-only.

## 28 December 2026 · Locked pilot and external technical acquisition

- Completed 90 scheduled fits over 3,240 epochs and three label-permutation control refits. The training-only rule chose E. Its locked manifest digest is `63d2dc370f7a0871060858f2a12c5694da136cfdc0a670a2579616986b9ef730`. The study uses the method from `efba150` and the eligibility and secondary analysis records through `39198b1`. No historical binary test group was rescored.
- Observed numerical warnings in matrix products during calibration. Repeating the six calibrations and six control fits with explicit sums gave the same calls and less than 0.000000000001 maximum absolute probability difference. No model, threshold or evaluation input was changed.
- The selected 3D ensemble scored 9 of 11 historical validation participants correctly. The matched sparse reference scored 10 of 11, and the all-axial network scored 6 of 11. The small reused sample cannot decide the independent study question. A simpler tissue model reproduced all 11 selected decisions. This motivated a post-hoc readout analysis. The tissue readout alone preserved every decision on this small sample after removing the learned spatial output with the original calibration fixed.
- Performed the fixed perturbation and attribution checks. Blurring highlighted blocks moved scores more than blurring matched controls. Intensity alone had much less effect. Map similarity persisted in the shuffled-label control. Cortex identifies the masked visualization as exploratory and reports the contributions of estimated tissue measurements separately. The MCI substudy retained 11 of 15 scans and recorded four field-of-view failures. No MCI accuracy was calculated.
- Verified the [two-site aging sample](aging.md). All 301 T1 files matched their published checksums. Together with 165 scanner-repeat acquisitions these support technical checks, separate from a clinical comparison. Both analysis plans were written before scoring their respective cohorts. Reproduction and external technical assessment are ongoing.
- Added verification of the local application worker, score decomposition, technical comparisons, study eligibility and illustrative sample-size scenarios. All 71 synthetic software checks passed. The compiled local build and all weights remain private.

## 28 December 2026 · Packaged viewer and frozen inference replay

- Reassembled training-only DICOM fixtures at both original stack depths, with reversed in-plane axes and shuffled files. On one fixture the original display differed from the reference by two byte levels at a single voxel despite identical raw scores and signed maps. A nominally empty grid cell had residual occupancy near machine precision. The new display-only mask excludes occupancy at or below the single-precision epsilon. The model, data, analysis masks, original one-level display tolerance and all clinical gates are unchanged.
- Rebuilt the Mac application. The two packaged DICOM checks reproduced the original scan order, coordinate transforms, anatomical labels, brain-plane coverage, locked decisions, signed attributions and displayed overlays. Maximum absolute errors in scores, raw signed maps and rendered overlays were zero. The eight-term score readout reconstructed both scores within 0.000001. This checks two fixtures and one local build.
- In a separate environment from source snapshot `7318220`, reinstalled all 34 Python packages and passed the 71 tests in that snapshot. All six validation models, six control models and paired comparisons replayed identically apart from timings. All 66 attribution archives were byte-identical. The current tree passed 75 synthetic tests. See [reproduction commands](../../cortex/README.md#reproduce-the-feasibility-pilot). Repeating the entire pipeline from the original development acquisitions is a separate check.
- Exercised the local viewer with the public 189-frame anatomical reference and synthetic failures. Checked consent, single-frame preview, invalid inputs, reimport, clearing the prior case, historical illustration and layouts at five widths. The source package is for research only. No distribution or clinical validation of the executable is implied.

## 28 December 2026 · Frame checks, Michigan and motion

- In a [post-hoc native-coordinate analysis](source-planes.md), the frozen E model had nonzero local intensity sensitivity on every estimated brain-bearing source frame, 4,582 of 4,582 in training and 1,580 of 1,580 in historical validation. B, C and D also met the numerical floor on all those frames. In validation the matched sparse model A reached 396 of 1,580 frames. The nine reduced-grid planes each combine adjacent original samples. In E, 97 frames accounted for 90% of absolute direct sensitivity in the median validation scan. This result does not imply uniform influence or an advantage in accuracy.
- Added a linked graph to Cortex. Verified navigation from the chart to the original frames and back, peak selection and background display using the MNI152 public template. The graph omits changes through segmentation and does not modify the score.
- Pinned the [Michigan extension](mind.md) before outcome analysis and verified 282 T1 volumes selected by session and group. All structural sidecars report the same nominal T1 sequence and scanner model. The fMRI upgrade indicator describes a collection period. All 806 acquisitions across the five study components passed the exact file and canonical pixel duplicate screen. Repeat visits remain grouped. Image hashes alone cannot detect all overlapping people.
- Recorded the [real motion study](motion.md) and image-quality experiment before fitting a quality model. Its development, within-study held-out subset and transfer study concern image quality alone. The original E classifier and its thresholds remain frozen.

## 29 December 2026 UTC · Repeatability, quality transfer and further analysis plans

- The [scanner-repeat study](technical-results.md) scored 147 of 165 acquisitions in 20 volunteers. Threshold decisions were constant. Positive support was insufficient for the intended cross-scanner top-decile overlap comparison. Signed regional rank agreement and within-participant score changes are available with uncertainty.
- Fitted a separate warning on the 100-person development group in MR-ART. Locked model and thresholds before assessing 48 different participants and 22 Copenhagen volunteers. All 502 acquisitions in the two motion releases passed the source integrity checks. The monitor missed its external specificity goal and was excluded from Cortex. Healthy-volunteer ratings are inadequate to establish performance in dementia.
- Checked exact file and pixel reuse across 1,308 source acquisitions, including the historical pilot and prediction-only MCI inputs. Linked repeated acquisition groups are retained. No additional clinical test group has been opened.
- The [Michigan sensitivity plan](michigan-coordinates.md) addresses conflicts found during the main analysis. Preserve all original exclusions and the distinction between coordinate systems.
- Added the [post hoc paired-view training plan](paired-training.md) before generating the training corruptions or fitting the extension. Keep this work separate from the sealed P1 results. The methods and analyses in this milestone pass 97 synthetic software checks.

## 29 December 2026 UTC · Complete P1 reproduction and viewer review

- Reinstalled all 34 pinned packages under CPython 3.12.16 from the archived code at `7318220`. Repeated the entire 90-fit P1 workflow from the original authorized T1 inputs. The same Apple M5 with 24 GiB of memory was used. CPU handled volumetric fits, and the local MPS GPU backend handled planar fits. The replica selected E and sealed a separate timing-dependent manifest, `5428ccdc1d6094e399d0d22872d9740c9d83bf1617e6fb63e93142d51a73814c`. Outcomes never selected between runs.
- Checked 43 preparation records, the tensor index, folds, all 90 model checkpoints, all six ensembles, six controls, training-fold and validation scores, thresholds and calls. Every checkpoint and ensemble was byte-identical. Maximum absolute logit and probability differences were zero. All 66 signed and component map archives were byte-identical. The validation reports were equal after excluding elapsed times and the lock reference. The alternative explicit-sum audit of 12 calibrations after numerical warnings agreed on all decisions, with maximum absolute probability difference below 0.00000000000018. See the [reproduction commands](../../cortex/README.md). This same-machine check does not address external generalization.
- Added manual motion review in Cortex. A stress test exposed dropped viewer frames under slow rendering. Playback now waits for the slice render before scheduling its next step. The [browser test](../../tests/whole_volume/stack.cjs) verified all 189 public reference frames in order, synchronized navigation, pausing, resuming, manual input and clearing. Tested 3D rotation, zoom, overlay strength, slice alignment, region isolation, invalid input, single-image preview and replacement. A temporary instrumented copy passed native WebKit checks for WebGL 2, reference labels, heatmap, final-frame linkage and clear. Verified the local application's signature and 29 packaged resource checksums.
- The [nested extension](paired-training.md) has started. Test cases cover omitted-person changes, matched loss, deterministic transforms, participant-level resampling and failure-inclusive comparisons. All 108 Python software tests passed. Existing models, controls and clinical test protections remain unchanged.

## 29 December 2026 UTC · Age contrast and additional cohort

- [WHV-A1](aging-results.md) scored 300 of 301 T1 scans. The frozen E score was higher among older than younger volunteers by 0.2233 after averaging contrasts equally across the two sites (95% interval 0.1943 to 0.2536). All 42,670 segmented brain-bearing planes in accepted scans had support. This study cannot supply AD/CN accuracy.
- P2 has completed 108 additional inner fits across the original six networks. Training views are being prepared for the consistency experiment. No decision has been taken on the new model.
- The Dallas Lifespan Brain Study has 464 participants, up to three MRI waves and corresponding continuous PET measurements for subsets. Checked the release, visit linkage and measurement tables. Recorded the [D1 plan](dallas.md) and analysis implementation before scoring. D1 uses no PET images and no binary diagnostic labels. The independent clinical study remains closed.
- All 120 synthetic tests passed, including checks of visit matching, duplicate keys, coordinate eligibility, voxel volume, coverage, ranking, robust standard errors, linkage across visits and measurement agreement. See the [reproduction steps](../../cortex/README.md).

## 29 December 2026 UTC · Lossless input and age extension

- Added restricted grayscale lossless JPEG, JPEG-LS and JPEG 2000 support to Cortex 1.1, prior-lossy and mixed-echo checks, a leave-one-member-out score range and a warning for sparse positive heatmaps. Verified 40 independent synthetic encoding, precision and signedness combinations. On two training-only volumes of different depths, both compressed and uncompressed imports reproduced the reference probabilities and every displayed heatmap byte. This is software agreement only.
- Checked upload through one 189-frame JPEG-LS public template, a multi-series ZIP, a folder and loose files in reverse order. Verified playback through every frame, navigation, view linkage, single-frame preview, clearing and invalid inputs. A temporary WebKit test verified the reference, labels, WebGL 2, heatmap and navigation. Verified all 30 packaged resource checksums, the local code signature and the strict signature on a clean copy without Finder metadata. The app is a locally signed research build.
- [WHV-G1](age-training.md) will test a penalty on model response along a direction of anatomical variation estimated in the Basel cohort. Fixed the comparison before constructing that reference, training either new arm or scoring the two technical transfer cohorts. The [additional source search](data-eligibility.md) did not establish an independent AD/CN test.
- Acquired 103 Basel, 114 Philadelphia and 50 Hong Kong T1 volumes (2,335,290,965 verified bytes) from three CC0 releases. All 267 passed coordinate agreement. The overlap screen found no repeated files or exact canonical pixel arrays among 2,532 acquisitions. This cannot rule out shared participants with different scans. All 132 synthetic tests passed, including the optional codec tests.

## 29 December 2026 UTC · Matched comparisons before assessment

- Added the [G1 training and evaluation code](age-training.md), a [matched anatomical comparison and motion replay plan](structure-training.md), and the [execution steps](../../cortex/README.md). The studies add no independently diagnosed cases or controls. The extra cached tissue channels are local for paired replay. The primary E motion method is unchanged.
- All 145 synthetic tests passed, including same-weight recovery when the age direction is zero, fold isolation, analytical gradients, projected coefficient directions and signed motion comparisons. A separate disposable trial on synthetic 16-cube arrays exercised both new study locks, reloading omitted-fold models, calibration, corruption rejection and matching explained predictions. It has no role in reported clinical counts.
- The measurement-only control produced a spatially varying map on synthetic data while its direct intensity derivative was identically zero with labels held fixed. Test this distinction on development scans. No model has been selected from these extensions.

## 29 December 2026 · Pooling and original-scan checks

- Specified the [S2 analysis](pooling.md) before its four-way pooling comparison. It asks whether a shift arises when averaging extra slices with a given encoder or after learning different weights and decision rules. Both the original and fold-specific calibration rules remain intact. P1 is unchanged.
- Specified [X2](native-occlusion.md) before editing any original intensity in this analysis. It asks whether the earlier post-segmentation block result survives local changes in the original MRI before re-estimating anatomy. This check uses only previously examined development cases.
- On the 11 unmodified originals the initial two-thread replay differed by at most 0.000000299 in probability and 0.000000064 in the raw signed map. An exact-map check stopped that run. Matching the original four CPU threads removed both differences entirely. X2 requires exact signed map equality before choosing any blocks. No model changed.
- The synthetic suite reached 157 passing tests. New checks cover logit reconstruction, unobserved slices, area weighting, paired decomposition, nested isolation, unchanged thresholds, hard spatial alignment, local edit containment, partial pairs and missing maps. Neither extension may select new network weights.

## 29 December 2026 · Reader verification and map interpretation

- Checked [three manufacturers and four DICOM representations](dicom-evidence.md) against independent reference file formats. All passed the relative geometry and contrast criteria. The Philips intensity conventions differ. The original and enhanced Philips series yielded identical native stacks within the reader. These are software tests only. No diagnosis, prediction or image export.
- Extended the independent intake screen for all 12 study releases and the separate public DICOM examples. Check provider aliases and missing classes at individual sites. These safeguards do not replace independent record linkage and clinical review.
- Specified an [independent numerical calculation and feature-centering experiment](centering.md) before calculating its real-image results. It tests whether a heatmap can change under a different representation of an identical score function. Two explicit gradient graphs on synthetic arrays agreed with the alternative formulas. No change to the original classifier or the deployed study visualization.

## 29 December 2026 · Michigan and numerical replay

- The [initial Michigan comparison](michigan-results.md) retained 112 of 282 T1 inputs. Among the 53 accepted post-period scans, the fixed score was higher on average in MCI than in CN. After adjustment for age, recorded sex and education code the interval included zero. High rejection rates restrict the interpretation. Separate processing of spatial disagreements is underway.
- X3 stopped at a training score exactly equal to its fitted decision threshold. One of 32 out-of-fold decisions differed when replayed one scan at a time. Documented [the stop and the X3B rerun](precision.md) before recalculating split-level results. No threshold, case, weight or stored decision changed. The software suite passed 172 tests including the new numerical checks.

## 29 December 2026 · Equivalent readouts and cutoff sensitivity

- [X3B](centering-results.md) reproduced all original calibration-batch logits exactly. The one changed training decision under single-volume calculation blocks map interpretation for the entire training split. All 11 historical validation decisions matched. Moving the reference from after averaging to the estimated foreground preserved logits to numerical precision, yet the mean overlap of the strongest positive regions was 0.620 across eight eligible comparisons. The other three lacked adequate original positive support. A uniform shift preserved rankings.
- Specified [X4](reference-fields.md) before extending this comparison to repeat scans and measured motion. Specified [U1](threshold-audit.md) before inspecting the nested results. It isolates sensitivity of a held-out decision to one calibration record at a time, with weights and logits fixed. Both are exploratory and leave the original endpoints in place.
- Added a separate verifier for repeated training of the 273 additional fits. A clean source checkout with a separately installed runtime is now retraining from the original processed inputs. All 176 tests passed, including rejection of altered histories and serializing NumPy-derived counts.

## 29 December 2026 · Paired training locked and transfer comparison planned

- Sealed all 141 additional [P2](paired-training.md) fits and 14 nested analyses with digest `98d377c04d33f3967c4c98dfd02d20b2c5152fc7ecd54fc77a51435784200d98` before generating assessment images. All 64 paired training views passed. A clean check of the first 72 repeated fits matched the weights and all training record values apart from time. The I1 fits are in progress.
- Completed [axial pooling comparisons](pooling-results.md). The original B minus A difference was −11.47 percentage points in the 32 nested participants, with an interval spanning zero. One pooling change gave entirely opposite, single-class results depending on calibration. The unchanged validation decisions were also checked by enumerating the empirical bootstrap distribution.
- Implemented the [calibration deletion study](threshold-audit.md) and [reference comparisons](reference-fields.md). The first [X4 results](reference-results.md) include the reused validation and ON-Harmony samples. All 183 software tests passed. The main motion reference comparison remains pending.
- Defined a separate [frozen transfer experiment](transfer.md) using a public encoder trained for brain age. It will test whether a pretrained representation improves discrimination beyond a matched random encoder and whether the scores track age. No additional labeled dementia subjects were obtained. The original study counts, selection rule and app are unchanged.

## 29 December 2026 · Transfer fits sealed before evaluation

- Verified the [authors’ SFCN release](transfer.md), original MIT notice, pinned weight file and state dimensions. The two inference paths gave identical terminal features on a small synthetic tensor. A full-size phantom passed both encoders, with all 137 foreground planes represented.
- The 32 training participants contributed 5,616 acquired planes. All 4,582 brain-bearing planes reached the finer grid. The largest relative tissue-mass discrepancy was below 0.000000002. This is a geometric check and says nothing about uniform sensitivity.
- Sealed all 33 additional deterministic heads under `0502b0b148893ee1530b2b5d0a79d0bd6517df63335aa0b63f3e532aeccc303c` before applying this encoder to validation. The 191-test suite passed, including orientation, boundary voxels, omitted folds, gradients, paired changes, missing scores and blocked advancement with constant scores. This extension does not count toward the original 363 model runs.

## 29 December 2026 · Transfer experiment on unaltered images

- [The frozen encoder](transfer-results.md) fell 16.02 percentage points below its random counterpart in nested balanced accuracy. K missed every control in both groups, and all 11 historical validation calls were AD. All 11 had enough positive heatmap support to display a top decile.
- Reinstalled the analysis environment separately and repeated the entire transfer experiment on unaltered scans from the same upstream inputs. All 43 feature archives, 33 fitted heads and the clean outcomes matched exactly. K cannot meet the stated advancement rule. Remaining stress and age analyses will be reported regardless of the outcome.

## 29 December 2026 · Additional ranking sensitivity analysis

- Defined [P3](paired-ranking.md) before running the additional fits. Each possible AD–CN pair will be compared with a single shared fitted ensemble per arm. This assesses ranking under a different training size. It cannot change the locked development classifications.
- Added synthetic tests for all 231 training partitions, the held-out score order, control scaling, invalid weights and histories, crossed resampling and ties. All 196 tests passed.

## 29 December 2026 · Locked anatomy comparison and reporting checks

- Completed all 66 [I1](structure-training.md) fits and locked their models, thresholds, calibration and analyses under `6fd3860ef5f34ea8d87e80df73522cf523ae897d07f554d4b187887ad30b5941`. Verified a separate copy of the digest before scoring any assessment data with these arms.
- All 103 Basel [age-reference](age-training.md) scans passed the required checks. Of 19,776 acquired planes, all 14,336 containing segmented brain reached the computational grid. No diagnosis was assigned. The reference supplies one anatomical direction per decade. It provides no clinical validation.
- Added a [descriptive audit](development-tables.md) of class denominators, calibration, ranking within and across folds, and demographic subgroup suppression. This report will follow the locked assessments. Added [source screening](data-eligibility.md) notes for two further cohorts. All 199 software tests passed.

## 29 December 2026 · Reference sensitivity protocol

- Defined [X5](reference-bounds.md) after the initial X4 observations, before computing the new bounds. It distinguishes a position that can change sign in isolation from a contrast that can reverse under one reference shared by all people. All limits apply only to the stated family of representations. The original display and score do not change.
- Added independent scalar checks of all 256 endpoint combinations on synthetic inputs, channel-by-channel sign and magnitude tests and a direct automatic differentiation check at an interior choice. Updated the separate Dallas test calculation to use scalar sums after platform matrix multiplication emitted warnings in test code. The statistical implementation is unchanged. All 204 tests passed with runtime warnings treated as errors.

## 29 December 2026 · Initial X5 results and verification

- The estimated fraction of the most highlighted tenth that could reverse sign averaged 74.4% on the 11 validation scans and 45.7% across the 20 repeat-study volunteers. Requiring both magnitudes to exceed 1% of peak reduced these to 14.2% and 20.8%. A single shared choice across all scans could not reverse the mean contrast with the remaining foreground in either sample. [Full account and denominators](reference-bounds-results.md).
- A separate NumPy forward calculation directly enumerated all 256 extreme choices at each originally selected position on the 11 scans. Both sign fractions matched exactly. The largest discrepancy between the two implementations for the shared lower and upper contrast limits was below 0.000007. The primary standard-condition motion sample remains separate.

## 29 December 2026 · Prospective intake regression tests

- Aligned the [prior-use rules](../../research/dementia_round3/source_history.py) for the prospective Round 3 code and the independent [preflight](data-eligibility.md). Explicitly included Harvard Dataverse 29352. The full prospective check also rejects historical exposure through secondary scans, including those outside the matching window.
- Retained one index visit for both date windows. Verified that an early MCI or ambiguous assessment cannot be replaced with a later AD visit. The MCI registry remains separate. The clinical protocol, original results, eligibility approvals and historical receipts have not changed. Any new execution must pin and review the updated code manifest.
- Checked CIMA-Q as another candidate. No new independent diagnostic data were used. All 323 tests in the full repository suite passed, plus 69 subtests. The run used synthetic fixtures and treated RuntimeWarning as an error. Three import-time SWIG deprecation notices were observed.

## 29 December 2026 · Age-matched 3D ranking plan

- Defined [P4](matched-ranking.md) before opening P3 pair results or adding any of the 144 P4 fits. It compares the 3D model to the regional classifier and other controls on the same excluded pairs. It also bounds the impact of age-matching choices using distinct participants.
- Verified the design counts using training metadata alone. Tested the optimization against exhaustive enumeration on synthetic inputs. The first floating-point bootstrap implementation raised arithmetic warnings on a constant fixture. The revision uses integer counts of doubled votes. All 330 repository tests and 69 subtests passed with runtime warnings treated as errors.
- Screened the GeNED.ar data description. Clinical authorization and separation of AD from mixed dementia would be needed. No independent AD evaluation was opened.

## 29 December 2026 · Core training complete and Cortex 1.2

- All 363 primary planned fits are complete. P1 contributed 90 fits, P2 added 141, I1 added 66 and G1 added 66. The G1 lock was archived at 03:42 UTC with SHA-256 `bdeaa2fa736fac3af4355d7aba9b54a51b6ffae3c4258a515c78bd7f16a8fc2d` before any G1 assessment or transfer scoring. Supplementary T1, P3, P4 and reproduction runs are outside this count. Multiple fits on the same participants cannot substitute for a larger cohort.
- [U1](threshold-results.md) changed model E's decision for four of 32 development participants under single calibration deletions. Independent enumeration of raw-score cutoffs confirmed the changes across all 11 models. The original rules remain unchanged.
- [Cortex 1.2](dicom-evidence.md) now compares three heatmaps at a fixed decision. Independent gradients, spatial alignment, assembled display values, regional shares and sign checks passed on two training-only fixtures, each tested in two lossless representations. Native WebKit and isolated Chromium checks passed. The whole repository passed 337 tests and 69 subtests with runtime warnings treated as errors. Three SWIG deprecation notices remain.
- Screened the Chinese BCAS and Indian LASI-DAD [resources](data-eligibility.md). Both require formal access. No independent clinical outcomes were opened.

## 29 December 2026 · Rehearsal of the proposed external comparison

- Constructed a [synthetic rehearsal](rehearsal.md) with two fictional sources for reserved calibration and two unequal fictional evaluation sites. It detects a reversal between pooled and site-weighted accuracy, accounts for failed predictions, checks matching and keeps MCI separate.
- Compared paired intervals against direct participant resampling. Verified rankings and average precision exhaustively for one seven-record example with three possible score levels. All 355 repository tests and 69 subtests passed with runtime warnings treated as errors. Three import-time SWIG deprecation notices remain.
- This exercises software only. It provides no evidence of performance in a new patient cohort. No training protocol, evaluation approval or clinical-use status changed.

## 29 December 2026 UTC · Original scans and complete-stack training

- Added [stand-alone reconstruction from the provider release](release-reconstruction.md). All 43 selected inputs matched both private development caches, including the historical split, clinical fields and decoded image arrays. The provider stream matched all 43 SHA-256 values directly, covering 389,216,573 bytes of eligible original files. Whole-archive verification is a separate check. The code never decodes a held-out scan.
- The [Korean data review](data-eligibility.md) distinguishes one large published K-ROAD subgroup with paired imaging from counts of MRI images in another source. No participant from those sources has entered this project.
- Specified [WHV-P5](slice-weighting.md) after the original pooling result. Compare complete axial encoders with tissue-area pooling and a constrained learned alternative. The reference experiments, anatomy assumptions, prior decisions and locked application remain unchanged. No P5 training or outcome comparison has occurred.
- The full local software run passed 361 tests and 69 subtests, including six source checks with invented data. Tests reject invalid source keys, wrong checksums, omitted groups and changed cache metadata, and check which archive members the reader opens.

## 29 December 2026 UTC · Complete axial weighting implementation

- Added [P5](slice-weighting.md) training, a separate seal, clinical evaluation, paired motion comparison and training reproduction, with the [protected workflow](../../cortex/README.md). The application still uses the original E ensemble.
- The implementation checks each position’s weight against estimated occupied area and reconstructs a fitted logit from per-plane contributions. Removing learned weighting tests dependence on that choice. No pooling weight is a disease map.
- All 375 tests and 69 subtests passed locally. The new numerical checks include complete support, an extreme attention vector, empty positions, reconstruction, numerical ties, alteration of omitted participants, registered failures, matched movement and changed checkpoint bytes.
- Separate disposable rehearsals used invented small volumes and two epochs on CPU and on Apple GPU. On each backend all 66 tiny fits completed, resumed without retraining, sealed, reloaded on CPU and passed the replay checks. Each rehearsal rejected a deliberately altered weight file. The P5 study fits remain separate and have no reported outcome yet.

## 29 December 2026 UTC · Complete archive, cutoff sensitivity and paired replication

- Matched the [full provider stream](release-reconstruction.md), including the published checksum for 5,280,797,009 bytes. The 43 eligible source files matched both protected development caches. We did not decode excluded scans.
- A second environment reproduced all 141 P2 fits, including all checkpoint bytes, training histories, out-of-fold predictions and calibration. Timing differed and was excluded from record comparisons. This is a rerun on the same physical machine and participants.
- No single or pair omission from the final E calibration group changed any of the 11 previously examined validation calls, including two errors. The [U2 report](cutoff-band-results.md) retains the initial failure at two CPU threads. Only the original four-thread setting reproduced all values exactly. This differs from the [earlier nested comparison](threshold-results.md).
- [Cortex 1.3](dicom-evidence.md) adds the optional cutoff check. Four worker tests with lossless input passed, including all 528 recalculations on each. Five synthetic interface states, the native viewer and a strengthened display restoration check passed. The first screenshot discrepancy remains documented.
- Specified [V2](anatomical-agreement.md) for a separate technical comparison to anatomical labels, added the atlas to the [prospective prior-use screen](data-eligibility.md) and recorded a 7 T source for possible future work. No atlas comparisons or diagnostic scores were used to choose this protocol.
- All 385 local tests and 69 subtests passed with runtime warnings treated as errors. Three SWIG deprecation warnings remain.

## 29 December 2026 UTC · Verification before the anatomical comparison

- Verified the pinned [CoBrALab atlas](anatomical-agreement.md), its original archive and the 15 label files. Independent HDF5 decoding checked 1,004,958,302 scaled T1 samples and 3,210,543,892 label voxels. Every label agreed exactly. The largest T1 difference was below 0.000006% of its file’s range.
- The ITK 5 MINC reader retains the source axes. Removed an extra in-development conversion before any anatomical inference. Both file orders and all 20 physical frames agreed with the independent calculation. Seven files used default directions, five required the documented legacy spacing check, and three had extra inferior planes. The clinical DICOM reader was unaffected.
- Both volume integrals agreed with explicit pairwise box comparisons on 2,000 simulated grids to within 0.0000000001 cubic millimetres. This tests arithmetic. It gives no result about agreement with anatomical tracings.
- Added a [separate recalculation](development-tables.md) of clinical condition tables and paired uncertainty intervals. The synthetic exercises include ties, failures, sparse pairs and rejection of altered counts and intervals. No new classifier was chosen.
- All 406 local tests and 69 subtests passed with runtime warnings treated as errors. Three SWIG import deprecations remain.

## 29 December 2026 UTC · Paired training and anatomical controls

- [P2 and I1 results](paired-results.md) are available. All 129 altered assessment inputs passed. F reduced mean absolute score movement by 0.00131 relative to E in nested development, but scores moved more under simulated motion. The prespecified internal rule supports a fresh test. Cortex continues to use E.
- I and J reached 84.0% nested balanced accuracy on originals. Every original and altered decision agreed in the 32-person sample. A 3D classifier added no observed correct classifications over the five-measurement model. J displayed positive AD fields even with no learned spatial classifier. All models still use neural segmentation.
- Consolidated 21 original-scan nested rows including the training selection rule, plus 20 historical validation rows. A separate implementation verified 80 study condition tables and 80 paired estimates with intervals for P2, I1 and the clinical part of G1. These counts include repeated calculations. No clinical test group has been opened.
- An [exact arithmetic audit](development-tables.md) verified all 32 balanced accuracy contrasts and 64 interval endpoints. It found three exact ties with tiny negative floating point representations in G1. The correction cannot change research prioritization, since G had greater mean absolute movement than F. External technical age measurements remain separate.
- All 417 local tests and 69 subtests passed with runtime warnings treated as errors, including seven reader tests for the separate application update. Three SWIG import deprecations remain. The new integer arithmetic tests include the exact interpolated limits from 108 explicitly expanded class-preserving resamples on a synthetic example.

## 29 December 2026 UTC · Cortex 1.4 and independent anatomical references

- The [DICOM series screen](series-review.md) prevents predictions on additional out-of-scope acquisitions. Coherent volumes with possible contrast injection or unsupported processing still allow MRI inspection. Projections and unverified concatenations can show the available original frames without constructing a volume.
- Verified [four new interface scenarios](dicom-evidence.md) at four widths, the 189-frame playback sequence, the native WebKit viewer, all three maps and old and new input safeguards. The packaged worker matched 1.3 on four authorized DICOM representations of two training scans. The model, cutoffs, cohort boundaries and results remain fixed. The full software suite passed 417 tests and 69 subtests with three SWIG import deprecation warnings.
- The [CoBrALab reference comparison](anatomical-results.md) retained five volunteers at each of two input resolutions. Mean bilateral Dice for hippocampus was 0.711 at 1 mm. The predicted mask covered 93.6% of expert-labeled volume but was 63.3% larger on average. The conventions and population differ, and all ten technical variants raised the scan-margin warning. None received a disease score. No atlas images or individual results are shared.
- Checked the [EADC–ADNI labeling project](https://www.hippocampal-protocol.net/SOPs/index.php) as an opportunity to extend testing to a more relevant age range. Public label availability cannot establish rights to the matching MRI. No imaging access, evaluation or submission took place.

## 29 December 2026 UTC · Technical exclusion and motion training

- A second local environment reproduced all 66 I1 fits. The [combined P2 and I1 check](../../cortex/study/repeat_training.py) matched 207 checkpoint files, full histories excluding elapsed time, outputs, calibrations and thresholds. With the 90 earlier P1 fits this accounts for 297 of the 363 planned core fits. This does not test transfer between machines or institutions.
- Added the [Michigan exclusion analysis](michigan-selection.md) during the coordinate study. The original analysis is known. This supplementary calculation is restricted to records with designated post-period images. It verifies both parent analyses before interpreting the effect of technical losses. No new disease scores are produced.
- Synthetic tests included direct enumeration of missing outcomes and independent least squares solutions. Two synthetic checks initially stopped on a matrix multiplication runtime warning. Explicit sums and separate regression checks now pass. An additional calculation verified 30,000 limits across 6,000 simulated contrasts against direct completions, including 5,527 first crossings and 473 with no crossing.
- The full local run passed 426 tests and 69 subtests with runtime warnings treated as errors. Three import-time SWIG deprecation warnings remain.
- Specified [P6](motion-training.md) to test an explicit within-person penalty against matched augmentation. No P6 training variant, fitted model or clinical result entered the design. The P2 and I1 results on the same development participants informed this new comparison. The measured motion comparison remains a technical study.

## 29 December 2026 UTC · Michigan sensitivity and motion study software

- Completed 242 additional processing attempts for 121 scans under two [coordinate conventions](michigan-sensitivity-results.md). In the designated period the original 53 scored people increased to 130 and 139 in the alternatives. Each yielded a smaller observed MCI minus control difference. The [missing-score analysis](michigan-selection.md) showed that all three contrasts could change sign if technical exclusions were unrestricted. An independent calculation checked all 15 unadjusted ranges. No failed scan received a score.
- Completed the [P6 implementation](../../cortex/README.md). The two simulations mix complete Fourier planes after a rigid transform. Constrained training compares an original-only model, equal-weight augmentation and an additional logit penalty. The technical comparison divides logit movement by between-person variation on standard acquisitions and recomputes both in each paired draw.
- In 144 synthetic fits the largest coefficient discrepancy between constrained optimization and a separate active-set solution was below 0.000000014. The full software run passed 445 tests and 69 subtests with runtime warnings treated as errors. Three import-time SWIG deprecations remain. New checks include full complex Fourier comparisons, all occupied positions, altered excluded inputs and labels, direct bootstrap calculations and constant scores. These synthetic results give no estimate of classifier benefit. P6 study training remains pending.

## 29 December 2026 UTC · One reference for an entire sample

- Defined [X6](reference-retention.md) before computing its results. This exploratory extension measures positive signal retained in the original highlighted area under a common change of reference. A single choice developed on the reused 11 will be fixed before applying it to scanner repeats and motion acquisitions. The research app and every disease score remain unchanged.
- Nine new synthetic tests passed, including a case where none of 256 extreme choices attains the minimum. A separate experiment compared 192 additional synthetic instances with a direct linear program. The largest discrepancy in attained ratio was below 0.00000015. Two stress tests with 500,000 and 900,000 artificial positions each met the 0.000001 numerical bound.
- A separate end-to-end rehearsal of the [motion-training protocol](motion-training.md) on invented inputs reproduced 33 deterministic fits and the clinical and paired-motion calculations, including rejection of a changed artifact. This is a software check only.

## 29 December 2026 UTC · Retained signal on separate scanner repeats

- The [shared-reference study](reference-retention-results.md) retained 34.5% of the original positive signal on the 11 historical validation scans when minimizing their mean. We froze the reference before its transfer to the ON-Harmony sample. On 147 eligible acquisitions from 20 volunteers, the average retained signal was 29.0% at the fixed choice and 28.9% using the simpler tissue alternative. No classification changed. The standard acquisition MR-ART measurement remains pending.
- A second calculation on all 49,961 selected historical grid positions, using the independent NumPy network and a direct dual program, gave a minimum within 0.00000006 of the first estimate. All 465 local tests and 69 subtests passed, including three new dual checks. Runtime warnings were treated as errors. Three SWIG import deprecations remain.
- Added [DELCODE](data-eligibility.md) to the list for feasibility review and documented the closure of CADDementia. No application, access or evaluation on either dataset.

## 29 December 2026 UTC · Check the MRI intervention controls

- Specified [additional X2 verification](native-verification.md) during the intervention runs and before examining their comparisons. It includes reprocessing all unedited scans, native voxel geometry, intensity changes standardized by the original tissue contrast and a separate calculation of the main uncertainty interval. Preserve all original results and failures.
- Nine synthetic tests verified small empirical distributions by explicit sequences, the 11-pair distribution against binomial percentiles, missing pairs, boundary ties, off-mask changes, labels and threshold consistency. The full repository passed 474 tests and 69 subtests with runtime warnings treated as errors. Three SWIG import deprecations remain. The synthetic checks give no evidence for or against localization.

## 29 December 2026 UTC · Which clinical samples can support a comparison?

- Reviewed ten public forms in the [DELCODE field catalog](delcode.md). Identified MRI acquisition and quality fields, education duration and three recorded demographic codes. Identical numbers can denote different clinical groups across forms. No automatic diagnosis mapping, data request or participant-level retrieval.
- Added a [feasibility bound](site-capacity.md) for the current per-site class requirements. Even a perfect score cannot meet the exact lower limit in a group of 16. Published counts do not establish eligibility or the distribution across sites. Coverage can strongly affect the probability of meeting these research targets. The calculations use hypothetical rates only.
- Compared the integer decisions with the original exact limits for all denominators through 1,000. An additional binomial calculation over 427,260 pairs of hypothetical group sizes agreed to within 0.000000000001. The repository suite passed 481 tests and 69 subtests, with runtime warnings treated as errors. Three SWIG import deprecations remain.

## 29 December 2026 UTC · All planned core fits reproduced

- The 66 G1 reruns completed the [same-machine reproduction](core-reproduction.md). Both the study verifiers and a second count of 726 distinct checkpoint files confirmed 363 byte-identical pairs. All 13,068 epoch pairs and 11,616 logit pairs matched. The same 32 training participants supplied the observations. Earlier calibration and numerical warnings remain in the record.
- The repository passed 486 tests and 69 subtests with runtime warnings treated as errors. The three SWIG import deprecations remain. Five new tests check schedules, file identity, changes in model records, incorrect splits and stale receipts.
- Started the [age-matched comparison](matched-ranking.md) with 144 additional 3D fits on 48 overlapping pairs. These are outside the 363 core fits.

## 29 December 2026 UTC · Original-image edits and a second development source

- [X2](native-results.md) completed all 66 original-MRI interventions and all 11 unchanged controls. The main signed contrast was 0.02908. With tissue labels, grid and scaling fixed it was 0.0000442. The absolute change contrast was −0.00227 with an interval spanning zero. Differences in edit strength, tissue estimates and matching limit interpretation. No evidence here establishes disease location.
- Located an open [BrainLat research release](brainlat-development.md) and verified the provider's center-code legend. Of 404 candidate AD or control participants with structural MRI, 249 come from centers with at least ten people in each group. The archive checks are underway. Reserved the entire family, related aliases and ReDLat from untouched testing.
- The full repository passed 486 tests and 69 subtests, including the expanded alias checks. Runtime warnings were errors. Three SWIG import deprecations remain. No independent clinical evaluation or change to the app model.

## 29 December 2026 UTC · Multicenter training plan and intake verification

- Reproduced the [public archive manifest](brainlat-screen.md) from independent retrievals of the tables and file listing. These agree on 404 people, 807 T1 entries and 16,287,014,852 archive bytes. Only one verified T1 per person may enter the pipeline. The remaining file and duplicate checks are in progress.
- Specified the [L1 cross-center comparison](center-training.md) with a planned denominator of 281, including 32 original training participants. Hold out an entire contributing group for each internal comparison. Train and calibrate using the remaining groups only. Keep acquisition failures visible. These results will be development evidence.
- The original 32 training tensors passed the three-axis support checks. In a synthetic trial, the alternative fixed mean-pooling path and CPU evaluation differed by less than 0.00000012 at initialization. This tests a computation, without establishing biological or clinical performance.
- All 501 tests and 69 subtests passed with runtime warnings treated as errors. Three SWIG import deprecations remain. The 15 new tests use synthetic archives, headers, assignments and geometric examples.

## 29 December 2026 UTC · Full archive screen and three-center implementation

- [Verified 404 session archives](center-intake.md). The 807 T1 entries represent 403 distinct pixel arrays. A duplicate image appeared under two different participant records. Both were quarantined. No exact match was found against 2,532 prior authorized scans.
- Of 249 records in the two selected BrainLat groups, 237 passed intake. Keep all failures in the comparison. Eleven controls in the original training group place the exact lower specificity limit below the 80% target even under perfect classification.
- Implemented [seven training subsets, four neural designs and six controls](center-execution.md), with independent center omission for fitting and calibration. Prespecified the [secondary analysis](center-sensitivity.md) before fitting. A disposable, synthetic end-to-end exercise checked 84 abbreviated neural fits, 42 controls and four sets of decision rules. The 281-person simulation covered missing data, collapse, paired uncertainty and age matching.
- A small count-product test exposed an accelerated numerical warning. Explicit weighted sums passed the repeated-participant check. The repository passed 528 tests and 69 subtests with runtime warnings treated as errors. Three SWIG import deprecations remain. These are software checks only.

## 29 December 2026 UTC · Verification of shared technical preprocessing

- Documented [lossless anatomy reuse](age-replay.md) between the two age analyses before either evaluation. This applies only to identical 1 mm input arrays. The original age cohort, score, quality, projection and source checks stay in force. All 129 deliberately altered inputs require independent reconstruction.
- Added checks on label equality, changed inputs, failure identity, missing receipts, restart and isolation from other study paths. All 537 tests and 69 subtests passed with runtime warnings treated as errors. Three SWIG import deprecations remain.
- In a separate source archive of the reviewed L1 commit, all 42 release and center training tests passed under a reinstalled Python environment. No clinical test, extra transfer of research files or change to the application.

## 29 December 2026 UTC · Independent 3D calculation and technical study code

- Implemented the [L1 secondary checks](center-review.md). The independent formula differentiates the local model’s bounded measurement terms and checks the full 3D attribution against automatic gradients. Deliberate removals of the learned terms retain the original fitted intercept and calibration.
- Completed the entire explanation calculation on 36 artificial inputs, including three failed cases. All 66 synthetic maps agreed with the separate calculation to within 0.00000000034 per voxel. Unsupported positive regions remained unavailable. These checks do not validate clinical localization.
- Verified the original 32 training and 96 altered inputs for the stress comparison and the 11 supported inputs among 15 separately designated MCI participants. No historical binary test scan was opened. The new training and evaluation results remain outstanding.
- The repository passed 561 tests and 69 subtests with runtime warnings treated as errors. The 24 additional tests cover score parity, held-out groups, failure counts, matching, the independent derivative, MCI restrictions and technical pairs. Three SWIG import deprecations remain.

## 29 December 2026 UTC · Original planes and release integrity

- Specified [L1S source-plane sensitivity](center-planes.md) and [L1D numerical copy checks](center-copies.md) before additional development fits. The first checks all stored axes with the calibrated AD score. The second extends the exact release audit to intensity transformations and changes in constant padding. A negative screen cannot certify independence.
- In a disposable replay the source observer preserved all 32 historical training tensors exactly, including checks on the original label digests, physical grids and tissue-bearing planes. It saves only private derivatives within the study directory.
- An end-to-end artificial trial used 36 synthetic records, three simulated exclusions and 84 single-epoch fits. Of 33 usable arrays, 27 had oblique geometry. All four models yielded scores. The largest scaled projection discrepancy was below 0.000000025. All six scheduled comparisons against the original single-axis implementation agreed. Rereading the entire analysis reproduced the summaries.
- Additional independent tests used direct voxel impulses for the three-axis calculation and exhaustive pixel correlations for the copy screen. They included quantization, ragged edge blocks, contrast inversion, padding shifts, reflections, oblique axes and altered files. The clinical test groups remain closed.
- The repository passed all 583 tests and 69 subtests, including 22 additional tests. Runtime warnings were treated as errors. Three SWIG import deprecations remain.

## 29 December 2026 UTC · Distinguish the displayed and measured anatomy

- Added the [L2 coordinate check](center-space.md) before BrainLat processing. The L1, L1S and L1D methods remain fixed. The new observer keeps a private 1 mm label field for measuring the effect of returning hard labels to the original MRI grid. A capture error interrupts recording separately from unsupported anatomy.
- A temporary run with 32 original training inputs, 24 synthetic arrays and one simulated failure preserved all denominators. The verified original training data gave zero differences across the two grids. The artificial arrays included 12 oblique frames. Two original training images also supported a separate feasibility check of the existing 68-area parcellation software. No parcel score model was evaluated.
- All 592 tests and 69 subtests passed with runtime warnings treated as errors. Three import deprecations remain. None of these tests establish anatomical accuracy or diagnostic performance.

## 29 December 2026 UTC · Numerical image comparisons and transformer protocol

- The [raw comparison](copy-results.md) screened 436 development records. Across 6,883 comparable pairs it recovered the already quarantined duplicate pair. An independent orientation and dimension tally agreed. No additional record met the numerical-copy criterion. The prepared-grid check remains separate.
- Prespecified [T2](transformer-study.md) after inspecting the published architecture and before BrainLat preprocessing. MONAI 1.3.2 with the authors’ settings supplied 216 spatial tokens without an extra class token in an initialization test. Compare the published first-output convention with explicit whole-grid pooling and four further readouts. BrainIAC is a separate academic research comparison. Do not distribute trained parameters or incorporate the system in a clinical workflow.
- Verified the authors’ public reference grid from the pinned header. The [adapted preparation](../../cortex/study/transformer_volume.py) uses the existing population reference and checks all foreground voxels. A verification initially rejected the public template because the check expected only three transformation rows. After checking the full homogeneous matrix and anatomical label digest, the template retained tissue across 155, 181 and 145 planes on its respective axes. The relative integration discrepancy was below 0.000000000001. No diagnosis or prediction on that template was required.
- All 601 tests and 69 subtests passed. Runtime warnings were errors. Three SWIG import deprecations remain. These tests cover synthetic transforms, reflected axes, altered reference labels, mismatched counts and a separate subcell integration calculation.

## 29 December 2026 UTC · Matched motion model and transformer verification

- [P6 clinical development results](motion-training-development.md) cover every planned condition. All 64 added training images passed preparation. The 33 fits, scaling, calibration and threshold calculations were locked under `2670d1cd90494ecd0857eace1ed6a266ca9565e4443c379b7c710c215bfd0199` and reproduced from another checkout before scoring. The independent recalculation checked 24 tables and 30 paired estimates.
- The logit penalty reduced the mean absolute shift under simulations by 0.00994 compared with augmentation alone. Clean nested balanced accuracy fell from 77.1% to 63.4% and the mean on altered inputs fell by 6.13 percentage points. The separate 11-person historical validation sample did not resolve this tradeoff. The rule for prioritizing R over Q has already failed. The scale-adjusted test with measured motion remains outstanding.
- Verified the [T2 research encoder](../../cortex/README.md) under a restricted loader. The first verification run stopped on optional tensor registrations in the environment. The isolated verifier now clears and restores those registrations around each read, rejects unknown objects before loading and verifies saved tensor identities. The 137 encoder tensors contain 88,340,736 parameters. For both pretrained and random models, the [functional implementation](../../cortex/study/transformer_encoder.py) matched all 12 layers and every final token exactly on the synthetic input. Reading the first spatial token differed from taking the mean. This test involves zero participants.
- All 612 tests and 69 subtests passed with runtime warnings treated as errors. Three SWIG import deprecations remain. No changes to the application or external test groups.

## 29 December 2026 UTC · Composition by center

- In a [design example](source-composition.md) the planned L1 class counts permit 59.84% pooled balanced accuracy with a rule using only center, even when each opposing pair is omitted from that rule. It gives 50% on same-center pairs. An independent expansion verified all 19,650 pair calculations. These are counts from a design, without disease predictions from images.
- Reviewed group, device and demographic coverage for two European sources. The EDSD diffusion table illustrates why an overall MRI count cannot establish adequate class sizes at several institutions. Its numbers cannot be transferred to the T1 roster. ARWiBo is a lead for lower-field imaging. Both require separate permissions. No requests or image access occurred.
- The five new tests passed, including exhaustive label rules, repeated device rows and all eligible two-group tables with cell sizes zero through three. No check changes the original training or cohort criteria.

## 29 December 2026 UTC · Transformer rehearsal

- Implemented [the T2 projection, six classifiers and paired comparisons](transformer-execution.md). All judgments about clinical groups remain pending. No T2 features have been extracted from participant scans.
- In an end-to-end software exercise, 36 simulated records included three earlier exclusions and one missing landmark. Both verified encoders processed the 32 usable volumes twice. All 42 fits, excluded-group scores and operating rules matched, and the comparison against the four earlier methods reproduced on the full and age-restricted populations. The earlier image fits in this simulation used one epoch. A separate simulation checked the full 10,000 resamples with the planned group sizes.
- The first rehearsals exposed insufficient simulated landmarks, an undersized simulated training class and a mismatch between a shortened rehearsal and the full resampling count. The workflow stopped in each case. Corrected the synthetic inputs and made the shortened test read the resampling count consistently. Added a regression test that still rejects a changed reference count. The research sample minimum, eligibility and 10,000 resamples remain fixed.
- All 645 tests and 69 subtests passed with runtime warnings treated as errors. Three SWIG import deprecations remain. The 144 age-matched P4 fits finished. The wider paired ranking comparison and its checks are still running.

## 29 December 2026 UTC · Local tissue and signal profiles

- The T2 source archive passed 48 tests in the separate environment. Verified the same 17 template landmarks and both encoder files there. No T2 participant projection has begun.
- Specified a [separate exploratory comparison](local-profiles.md) before extracting the new measurements or seeing any L1 or T2 participant prediction. It tests whether local, three-dimensional tissue and signal patterns add to simple volumes. One classifier also emphasizes same-center pairs close in age. The comparison retains the same eligible development participants, checks motion and repeatability, and tests whether two distinct maps can recover the same score.
- No new acquisition, application change, clinical test access or threshold selection. The original studies retain their separate comparisons and interpretation limits.

## 29 December 2026 UTC · Local profile rehearsal

- The [L3 implementation](local-execution.md) computes five directional measurements, 32 spatial summaries and 24 signal summaries. A direct, nonseparable calculation on artificial fields matched all 61 measurements. Tests also covered all 48 axis permutations and reflections. Changing ages, diagnoses and input features of one artificial group did not affect its excluded-group classifier or cutoff.
- An end-to-end rehearsal with 36 artificial records retained three technical failures. The other 33 supplied local fields. The separate replay reproduced all 28 local fits, profile values, reciprocal calibrations and omitted outputs. Both maps summed to the same raw logit with the intercept to within 0.00000000000001. Earlier reference fits were shortened to one epoch and the paired resampling to 127 draws for this software rehearsal.
- Separate artificial trials exercised 280 convex fits, including constant profiles and complete separation. The largest estimated remaining improvement was below 0.00000000003. The technical evaluator completed 10,000 draws on a synthetic 436-record schedule with missing visits and one unsupported image. These are numerical and software checks only.
- All 669 tests and 69 subtests passed with runtime warnings treated as errors. Three SWIG import deprecations remain. Participant feature extraction, analysis and independent technical comparisons are still pending.

## 29 December 2026 UTC · Independent ranking verification

- Added an [independent verifier](ranking-verification.md) before completing P3 or P4 reports. It can read the sealed outputs only after both original summaries and checkpoint replays exist. It checks each control by two other calculations, all bootstrap estimates by sampled-cell histograms and all maximum matchings by explicit enumeration. No change to any existing training or analysis code.
- With artificial votes on the planned graph it agreed exactly on bounds, averages and counts across 237,600 largest sets, including the 24 closest. Under the locked resampling seeds the five-year, two-year and exact-age designs had 0, 2 and 48 empty draws among 10,000 each. The exercise used training age and category fields, without participant predictions.
- An artificial 32-person comparison triggered matrix-product warnings in the original control arithmetic for 462 of 1,386 fits. Every rank was unchanged using explicit sums and a separate Newton optimizer. The largest absolute logit differences were below 0.000000000000002 and 0.000007, respectively. The actual study requires separate verification. Tests enforce failures on changed order, unrelated diagnostics or sufficiently large score changes even if the rank is unchanged.
- All 676 tests and 69 subtests passed. Runtime warnings were treated as errors except where the verifier explicitly collects matrix-product diagnostics and checks each affected result. Three SWIG import deprecations remain.

## 29 December 2026 UTC · Distinguishing a cutoff problem from a ranking failure

- Specified [L4](operating-limits.md) before three-center training or evaluation. It asks whether the observed order of the scores could ever meet both class targets. Only the original P1 ensemble shares a fitted scale across the two added centers. The diagnostic reports aggregate limits and does not return a different operating point.
- On synthetic data, direct counting agreed with the ordering bounds on all 65,536 pairs of four-person tables with three possible values and failures. These included ties at the boundary, missing classes among available scores and 18 examples with adequate separate decisions but incompatible centers. The integer calculation of the exact class requirement matched the reference interval implementation at the boundaries for class sizes 1 to 281.
- Rehearsed the reports with 281 artificial records, 10,000 resamples per group and the three analysis families. All 62 separate comparisons and the shared comparison ran without a proposed replacement threshold. The original protocols and app remain unchanged. No clinical result follows from these artificial tests.
- The complete test suite passed 689 tests and 128 subtests with runtime warnings treated as errors. Three SWIG import deprecations remain.

## 29 December 2026 UTC · A numerical discrepancy in the ranking audit

- Completed all 1,386 P3 and 144 P4 neural fits and their original CPU replays. Began the separate 66 P5 fits. The ranking controls emitted the matrix multiplication warnings previously seen in development.
- The [strict ranking verification](ranking-verification.md) stopped. A diagnostic check over all 1,386 controls identified one disagreement in the age-only comparator. The original and explicitly summed fits tied, while Newton returned a gap of about 2.22 × 10⁻¹⁶. No other rank differed. Both warning-producing groups, mask and background, had consistent votes.
- Added a [separate post hoc verification](age-rank-certificate.md) following that failure. Integer signs confirmed all original 231 age-only votes, including the equality forced by equal training means. This does not turn the failed numerical test into a pass. No earlier estimate, implementation or report changed. Complete rechecking of both experiments with this additional proof is pending.
- The 18 focused tests passed. Early artificial tests tried to use six people in the 32-person integration check and incorrectly expected the original optimizer to reach the precision of the comparison solver. We corrected the artificial roster and applied the original separate error criteria. Independent tests included all 2,187 seven-person age combinations on a three-value grid and 200 randomized examples at the study sizes.
- All 700 repository tests and 128 subtests passed with runtime warnings treated as errors apart from the explicit warning checks. Three SWIG import deprecations remain.

## 29 December 2026 UTC · Paired ranking results and the role of matching

- The separate post hoc verification reproduced the [failed strict check](age-rank-certificate.md) and confirmed all 231 original age-only rankings from exact integer signs. All other controls passed the original checks. All 1,530 neural checkpoints reproduced their omitted scores. A second calculation reproduced each resampling summary and all assignment counts and bounds. The earlier failed test remains part of the record.
- The [full results](paired-ranking-results.md) show 147 of 231 concordant comparisons for all 64 positions versus 169 for nine positions. All positions minus nine gave −9.5 percentage points. The middle 95% of participant resamples spanned −33.3 to +15.2. Individual seeds differed in direction. Among 237,600 sets of ten disjoint pairs matched on code and within five years, the difference ranged from −40 to +50 points.
- On the 48 eligible age and code matches, E and the separately fitted tissue regression each ranked the AD case higher 37 times. A post hoc [agreement check](../../cortex/study/ranking_agreement.py) found that they agreed throughout. Model A also ranked 37 pairs correctly and disagreed with E 14 times. These are repeated comparisons of the original 32 development participants. The results establish neither equivalence nor a clinical cutoff.
- All 704 repository tests and 128 subtests passed with runtime warnings treated as errors apart from explicit warning checks. Three SWIG import deprecations remain. No change to the application, weights, decision thresholds or clinical test access.

## 29 December 2026 UTC · Repeating and checking learned slice weighting

- All 66 additional P5 fits finished and matched a second training run in a separate checkout on the same machine. Every pair of checkpoint files matched byte for byte. Training histories, calibration and decision rules agreed after excluding timing and its effects on record hashes. The [development result](slice-weighting-results.md) keeps this comparison separate from the 363 core fits.
- Learned and tissue-area weighting gave identical decisions on both unaltered samples. Each mislabeled eight of 11 controls in nested development and every reused control under simulated motion. The prespecified rule for prioritizing attention fails. Measured head motion remains a separate technical assessment.
- A post hoc [independent calculation](../../cortex/study/weight_review.py) verified counts and score metrics from 688 recorded entries, the original 16 paired intervals and the calibrated scores from the new models’ three saved logits. A [complete distribution calculation](../../cortex/study/paired_finite.py) gave differences at two of 32 endpoints. The largest was 1.79 percentage points. Neither calculation changes the original report or its interpretation.
- All 718 tests and 128 subtests passed with runtime warnings treated as errors apart from explicit warning checks. Three SWIG dependency deprecations remain. No change to Cortex, its weights or cutoffs, or access to clinical test groups.

## 29 December 2026 UTC · Shape measurements across grids

- Specified [L5](grid-study.md) during input preparation and before the L1 or L2 comparisons. It uses only the L1 development denominator and the two fields saved for L2. The clinical studies and their data restrictions remain unchanged.
- The comparison will test whether adding six three-dimensional shape descriptors of the hippocampus and amygdala improves on five directional measurements when an entire group is excluded. A separate analysis tests whether emphasizing the larger of two losses during training reduces sensitivity to label resampling.
- Both fields derive from one segmentation. A consistent score across these two grids cannot establish true anatomy or reproducibility across scans. The procedure will retain all earlier failures and any missing measurements. No additional subject-level feature has been calculated for L5.

## 29 December 2026 UTC · CPU equivalence and worker checks

- Added a [dedicated execution option](cpu-runtime.md) for the remaining technical comparisons. It changes only the CPU memory allocator and worker waiting policy for the segmentation model. The graph, six CPU threads, floating-point format, inputs and scientific methods remain fixed. No running job or app was modified.
- Compared all ten possible tile layouts under both settings. All 33 channels matched byte for byte. Eight successive artificial inputs in one session also agreed. The public 189-slice template produced the same 1 mm estimates, native labels, projection grid and ten-channel tensor under both policies. No patient decision was made. A separate preliminary work-splitting option produced different output bytes and was rejected.
- Added verification receipts and an independent first-tile check of each new shape at each affected stage. All 731 tests and 128 subtests for this revision passed with runtime warnings treated as errors apart from explicit warning checks. Three SWIG import deprecations remain.

## 29 December 2026 UTC · Check shape and threshold handling from end to end

- Implemented the [L5 procedures](grid-execution.md) for 21 paired-grid fits. The same masks, study records and acquisition coordinates must agree with L2. Every assessment group stays out of fitting and calibration.
- A focused test initially expected no threshold crossings when the two score vectors were identical. Its artificial calibration sample could reach at most 87.5% sensitivity. The 90% rule therefore withheld the cutoff. Corrected that expectation and added a separate test for zero crossings with an available threshold. The fitting and reporting rules stayed unchanged.
- Rehearsed 36 entirely synthetic records, including three initial failures and one structure without sufficient support. Two abbreviated CPU runs agreed across 84 one-epoch neural fits, 42 controls, all omitted predictions and calibrations. Both reconstructions of the 21 shape study models and both calculations of the report matched. This was a software check in one checkout. No participant shape results informed it.
- All 764 tests and 128 subtests passed with runtime warnings treated as errors except for explicit warning tests. Three SWIG import deprecations remain. Participant analysis requires the copy screens, the original projection comparison, independent fitting verification and the prior development report.

## 29 December 2026 UTC · Packaged model and source orientation checks

- Specified an [orientation challenge](orientation-challenge.md) for the existing Cortex 1.4 package. It will test the 24 physically ordered axis conventions in four DICOM formats across 32 training arrays, with one representation for each choice of stored slice axis on every array.
- The engineering test uses the previously checked segmentation only after exact pixel recovery. It also requires a separate, exact replay of existing scores and maps on the eleven reused validation tensors. No new clinical data, training or independent accuracy analysis. This specification precedes the participant run.

## 29 December 2026 UTC · Rehearsal of the packaged orientation comparison

- Implemented the [orientation and resource checks](orientation-execution.md). The reader recovered every voxel, native frame, corner and orientation from 96 small synthetic combinations. An independent calculation using physical interval intersections checked sensitivity profiles on all three axes.
- The verified Cortex 1.4 runtime also completed four representative trials on an artificial asymmetric volume using the sealed model. The score, member outputs and signed field matched exactly. Three display maps agreed byte for byte in each representation. No clinical inference follows from such a fixture.
- The first manifest test used a temporary directory with an aliased parent path. Resolved that test path to match how the application finds its resources. The integrity requirements are unchanged. All 781 tests and 224 subtests passed with runtime warnings treated as errors apart from explicit warning checks. Three SWIG import deprecations remain.
- This milestone contains fixtures, software and methods only. The protected study comparison is separate.

## 29 December 2026 UTC · Packaged Cortex 1.4 orientation results and model card

- The [orientation challenge](orientation-results.md) passed in all 96 DICOM representations of 32 training volumes. All 288 displays reproduced their reference bytes and peaks. All 14,335 planes with estimated tissue across the three axes had measurable local intensity sensitivity. The original scores and signed fields matched exactly. The reconstructed input tensors differed by at most 0.000000004. These are repeated engineering measurements using verified segmentation.
- On the 11 reused validation inputs, the packaged model reproduced the three member outputs, scores, decisions and signed fields. No new clinical accuracy was measured. A separate calculation checked the study receipts, 96 assignments, counts, numerical discrepancies, calibration, confusion matrices and exact intervals.
- The [model card](model-card.md) documents the installed candidate and its known errors, model and data limits, behavior after changes to MRI, and the distinction between an influential region and a disease location. No clinical test was opened or model changed.
- Extended the [dataset review](data-eligibility.md) with Mayo and Ontario. The public records raise questions about visit-specific reference diagnoses, original imaging access, competing conditions and the role of MRI in selecting participants. No new participant data from either study.

## 29 December 2026 UTC · Separate fitting, uncertainty calibration and assessment groups

- Recorded [WHV-L6](uncertainty-transfer.md) before the three-group training runs. Use only already planned predictions from the single-group fits to evaluate a rule assigning one, both or neither source label. No additional classifier, change to the app, new participants or automatic clinical decisions.
- The usual within-class rank argument assumes comparable calibration and assessment examples. This is precisely what may fail across the groups. Report skipped and ambiguous cases as well as errors, and compare the two role assignments for each assessment group.
- Before implementing the study code, a small independent calculation enumerated all calibration splits for ordered artificial scores of lengths 2 through 14. All 2,821 tail counts on distinct scores matched the subset formula. All 8,463 checks with ties were bounded by the same reference. No observed participant predictions entered this calculation.

## 29 December 2026 UTC · Uncertainty assessment rehearsal

- Implemented the [uncertainty checks](uncertainty-execution.md). The five score methods, three allowances and six orderings produced 8,430 assignments from 281 artificial records per run. A separate Python standard-library implementation recovered 180 class summaries and 90 paired summaries, including interval and tail calculations.
- Exercised artificial score tables for identical and changed repeat fits, with the loading boundary simulated. Tests reject unexpected copies, omissions, altered receipt counts, changes to interval endpoints, ranks and role assignment. Constant scores led to complete ambiguity as expected. Perfect ranking did not erase artificial input failures.
- In an additional precision check, 10,009 artificial triplets gave identical means using explicit single-precision arithmetic and the L1 tensor implementation. All 806 tests and 248 subtests passed with runtime warnings promoted to errors except for explicit warning tests. Three SWIG import deprecations remain.
- No participant scores entered these tests. The data analysis depends on the verified L1 fits, a separate training repetition, the original assessment and both duplicate checks.

## 29 December 2026 UTC · Dallas verification before the score linkage

- [Independent checks](dallas-verification.md) of the measurement files alone reproduced 949 structural, 499 amyloid and 32 tau links across visits. No MRI predictions entered this source check.
- A separate simulation of 957 artificial records reproduced six exposure analyses, four within-person comparisons, 45 anatomical volume comparisons and the specified 10,000-draw resampling calculations. The checks include direct refitting after deleting one row for each HC3 standard error, and ties in the paired rank bootstrap.
- All 823 tests and 248 subtests passed with runtime warnings promoted to errors except for explicit warning tests. Three import deprecations came from SWIG bindings. The original MRI-only scoring job was still running. No association with actual model scores is reported here.

## 29 December 2026 UTC · Technical age and transfer verification

- Added [separate checks](technical-verification.md) for G1 and T1. The age checks use weighted ranks and resampling counts. The decision check preserves the original arithmetic and separately evaluates accuracy comparisons using ratios of integers.
- Rehearsed paired resampling, missing scores, calibration roles and both verification commands with artificial files. The test covered both technical analysis groups and their nested subset, plus 32 condition tables per study and 30 and 40 paired contrasts respectively. It rejected a changed entry.
- All 838 tests and 254 subtests passed with runtime warnings promoted to errors except for explicit warning tests. Three SWIG import deprecations remain. No new measured age or stress result is reported.

## 29 December 2026 UTC · Motion verification ahead of the paired analyses

- Added [checks for the four motion comparisons](motion-verification.md). They keep score failures, missing acquisitions and failed registrations separate, and check score changes, map comparisons and participant resampling.
- Two calculations agreed in a rehearsal with 436 artificial records and 10,000 resamples per estimable comparison. The checks rejected six deliberately changed denominators. All eleven locked models also ran on the same artificial input. These exercises contain no volunteer result.
- All 849 tests and 290 subtests passed with runtime warnings promoted to errors except for explicit warning tests. Three SWIG import deprecations remain. The original study reports and their checks still require the real acquisition processing.

## 29 December 2026 UTC · Cross-center combination plan

- Recorded the [L7 exploratory comparison](combined-model.md) during preprocessing, before L1 fitting. It asks whether learning to combine five whole-volume outputs can improve the weakest omitted-group result over a simple average. It includes individual-model controls and a separate repetition.
- Reviewed the existing group masks, training-only calibration and denominators, plus the mapping between the proposed inputs and the earlier L1 and L3 methods. This update contains no implementation or results. The original clinical study remains separate.

## 29 December 2026 UTC · Testing the combination procedure

- Implemented [L7 training, comparison and arithmetic checks](combined-execution.md). Changing excluded labels, eligibility and outputs left the corresponding training weights and cutoffs unchanged in a simulation. Separate optimizers agreed across 802 fitted objectives on 401 artificial input tables, including highly correlated columns.
- Ran both repetitions with synthetic base outputs at 281 records and 10,000 paired draws. A second calculation reproduced summary estimates, intervals, contribution deletions and decisions. Software checks rejected five altered or absent training or intake records and eight report changes.
- All 876 tests and 298 subtests passed with runtime warnings promoted to errors outside explicit warning tests. Three SWIG import deprecations remain. This update reports software verification only. Center preprocessing was still underway.

## 29 December 2026 UTC · Sensitivity to missing MRI scores

- During preparation we found enough scan rejections to make the planned sensitivity criterion unreachable in at least two training rotations. The acquisition screens, failure denominators and target remain fixed.
- Documented the exploratory [availability and ranking analysis](center-availability.md) before any L1 fitting. It distinguishes intake rejection, image quality and missing decision rules. It will quantify how much an observed ranking comparison can depend on the omitted pairs.

## 29 December 2026 UTC · Checking missing-score calculations

- Implemented the [availability analysis](availability-execution.md). Its checks include 256 patterns of tied or missing scores, exhaustive placements in small samples, and every sensitivity denominator from one through 281.
- Rehearsed the complete calculation on artificial records with both identical and different score repetitions. Verified the two rank calculations, stage counts, model comparison, decision availability and repeat reporting against the reference assessment.
- All 889 tests and 310 subtests passed with runtime warnings promoted to errors outside explicit warning tests. The three SWIG import deprecations remain. These are software checks during preparation, before fitting L1.

## 29 December 2026 UTC · Clinical reference review

- Compared the [released group definitions](clinical-reference.md) against the study registry, source reports and data notices. The Besga age criterion and sharing statement need reconciliation with the release. The BrainLat assessment schedule is documented at the study level. Individual dates and independence of the reference assessment remain uncertain.
- Checked the source identifiers, published criteria, MRI interval and development age range. Preserved the original assignments and all evaluation restrictions. No outcome, model or threshold changed.

## 29 December 2026 UTC · Second calculation of three-center results

- Added a [separate arithmetic check](center-verification.md) before model fitting. It checks training exclusions, calibration, decision rules, failure counts, subgroup suppression, resampling and the prioritization decision.
- A rehearsal on 281 artificial records reproduced all 5,014 estimates and intervals, including undefined results, over 10,000 resamples. It checked 36 seed rankings and 40 calibration attempts. The four constant-score examples had no fitted calibration. The largest verified excess loss bound for the fitted calibrations was below 0.0000000001.
- All 902 tests and 323 subtests passed with runtime warnings promoted to errors outside explicit warning tests. Three SWIG import deprecations remain. The results above concern simulated records. The development scans were still in preparation.

## 29 December 2026 UTC · Investigating the margin warning

- The initial scan rejection counts motivated [L8](boundary-study.md). It will locate existing margin warnings and test whether the area rule reacts to known losses from fixed tissue masks. The same person contributes multiple simulated crops.
- Reviewed how the source-grid area check, coordinate frames and label archive work. This addition preserves every existing exclusion and decision rule. The simulation cannot certify whether actual MRI acquisitions are complete.

## 29 December 2026 UTC · Verifying the margin experiment

- Implemented the [L8 analysis and verification](boundary-execution.md). The recorded margin must be reproducible with the unchanged segmentation and source geometry screen. Excluded records receive no classification.
- On 36 artificial arrays near the threshold, the independent calculation agreed with the original quality function on all 24 warnings and all 12 passes. Rechecked 216 fixed-mask cuts. A narrow artificial extension could be removed without triggering the area rule. These artificial fields cannot estimate warning rates in a population.
- All 914 tests and 331 subtests passed with runtime warnings promoted to errors outside explicit warning tests. The three SWIG import deprecations remain. The planned measurements on real fields follow separately.

## 29 December 2026 UTC · Three-center coverage and geometry

- Verified [258 eligible inputs from 281 planned records](center-coverage.md). The common inputs retained every one of the 48,315 source planes with tissue labels. Across 33,153 pairs of accepted inputs the numerical copy screen raised no new flags.
- The 133 usable AD inputs cannot supply the 135 correct calls required for the full calibration sample. The same limitation affects two of the three training rotations. We will preserve the missing primary comparison and label the alternative rules separately. No classifier outcomes were used for this finding.
- Compared every eligible native label field with its 1 mm representation. A separate calculation checked the grid summaries. The first 28 [local tissue fits](local-execution.md) reproduced exactly from another source tree, including excluded-group outputs and cutoffs. The main network fits and transformer measurements were still in progress.

## 29 December 2026 UTC · Verifying the explanation analyses

- Added [a second calculation](center-influence.md) for native-plane summaries and omitted-center map comparisons. It requires intact model, observation and input records. It cannot establish whether the model has learned clinically useful anatomy.
- In artificial rehearsals, rechecked 3,300 native-axis profiles and reconstructed 336 descriptive and 736 model performance summaries from synthetic observations. Tests detect changed scores, components, directions, exclusions, gradients, uncertainty limits and unavailable decisions.
- The full suite passed 928 tests and 339 subtests. Three SWIG import deprecations remain. L1 training was still underway. No clinical result or new training decision follows from these checks.

## 29 December 2026 UTC · Rechecking stress, MCI and volunteer pairs

- Added [checks of four secondary L1 analyses](center-replay.md) before their execution. Rebuild altered-image comparisons, preserve MCI as a descriptive group and count one average per volunteer when measuring scanner or motion drift.
- A separate artificial rehearsal checked 90 stress summaries, four MCI comparisons and 102 summaries for each technical sample at 10,000 resamples. These are software tests. The records and their results are invented.
- The full suite passed 943 tests and 350 subtests with three SWIG import deprecations. The main L1 fitting, transformer extraction, longitudinal and real-motion processing jobs were ongoing.

## 29 December 2026 UTC · Checking L3, L5 and T2 comparisons

- Added [a second calculation](extension-verification.md) for the three sets of supervised readouts. Check which people can enter each fit, calibration, raw prediction and restricted analysis. Reconstruct the comparison intervals and verify the advancement criteria.
- An initial artificial rehearsal reconstructed 3,680 local, 4,490 shape and 6,900 transformer summaries with 10,000 resamples per comparison. The simulated constant predictor precluded a joint analysis of calibrated scores. These figures describe the exercise only.
- The full suite passed 953 tests and 363 subtests with three SWIG import deprecations. The T2 feature replay and main neural training continued. Neither a fresh clinical test nor a change to the model in Cortex followed.

## 29 December 2026 UTC · A possible independent source and case mix

- Read public [J-ADNI documentation](jadni.md). Verified 1,039 field entries in 32 tables. The public AD and control totals could supply at most eight centers with both classes large enough even under perfect allocation and classification. Two allowable errors per class reduce that ceiling to four centers. Two methods agreed on the minimum correct count for every sample size from 1 to 154. No controlled data were accessed.
- Specified [six case-mix scenarios](case-mix.md) for the original P1 cutoff after intake, before study predictions on the two new groups. Preserve no-call outcomes separately from both kinds of incorrect calls. Three arbitrary proportions illustrate dependence on case mix. Clinical prevalence and utility are unknown.
- The full suite passed 964 tests and 377 subtests with three SWIG import deprecations. Direct binomial summation and the main calculator agreed for 3,366 artificial estimates or undefined values. No independent clinical reference was accessed.

## 29 December 2026 UTC · Repeating the T2 encoder calculation

- The [second feature run](transformer-execution.md) matched all 281 records in a separate environment. Both runs accepted the same 258 inputs and retained all 23 prior exclusions. All 258 target images and pooled representations were distinct. This does not rule out shared people or pretraining exposure.
- Support counts across the three original axes were 48,315, 53,965 and 44,960, matching the corresponding counts of planes containing estimated tissue. These are three views of the same volumes. Keeping the full field required enlargement on 215 inputs, by as much as 16.13%. Maximum relative conservation error was below 4 × 10⁻¹⁵.
- After the replay, we trained six readouts across seven training combinations. A separate run reproduced all 42 fits, their omitted-center scores and decision rules exactly. BrainIAC remains frozen. Refer to the [use conditions](transformer-study.md) and the [BrainLat development allocation and attribution](brainlat-development.md). Neither result establishes that a region affects a prediction or that a model improves on Cortex.

## 29 December 2026 UTC · Age and sex matching and a potential DICOM source

- Recorded the [L10 design](matched-demographics.md) during the three-center training run. Compare scores in disjoint pairs and report both extremes when several assignments match the same number of people at the same minimum age gap. Keep intake failures in the main pool. Recheck with a separate flow algorithm.
- Exhaustively enumerated assignments under all 512 availability patterns in a three-by-three example. Two implementations agreed on the optimum and both extremes. Three larger artificial exercises covered 648 endpoints across six designs. These checks use no actual model results.
- The [AIBL review](aibl.md) considers raw DICOM paired with separate clinical tables, including the risk of selection by PET and MRI availability. The access routes, field definitions and actual scan-to-diagnosis linkage require confirmation before use. No request or agreement was submitted.

## 29 December 2026 UTC · Locking the first three-center models

- Completed the first 84 L1 neural fits and 42 control fits. Sealed the predictions for excluded groups, calibration rules and model receipts. A second run in a separate environment is underway. No classification results from the two BrainLat groups have been reviewed.
- Recorded [a comparison of local resolution](temporal-detail.md) before those results. Keep the full-volume path unchanged and compare fine and coarse maps of the same estimated tissue around the two hippocampi. Neither model is part of the installed application.
- Reviewed two [Korean resources](korean-cohorts.md), including control selection by imaging, demographic documentation and registry denominators. Exact binomial counting and inversion agreed on the minimum class counts for zero through four errors. The counts refer to a hypothetical allocation with no participant access.

## 29 December 2026 UTC · Implementing the paired resolution study

- Added the [L11 extraction, training and verification code](temporal-execution.md). Compare two fields centered on the hippocampi at two spatial scales. In both cases the full-volume component keeps all of the original tissue planes.
- Sixteen synthetic tests and 43 subtests passed. A separate short GPU exercise using artificial inputs reproduced the same weights and training history. Confirmed the same order, displacements, initialization and dropout masks for the two resolutions.
- The first L1 clinical calculation and its independent check have now run. The L1 training repetition and L11 input verification are in progress. These studies concern development groups. No clinical test or model replacement followed.

## 29 December 2026 UTC · Checking local detail in the whole-brain experiment

- Verified both local fields on all 258 supported [development inputs](center-coverage.md). Fourteen of 516 fields truncated a small part of the estimated target. The [technical account](temporal-execution.md) retains the truncations and all 23 upstream failures.
- Added the paired analysis, six placement changes, signed local maps and an independent recalculation for L11. In two artificial samples both implementations reproduced all 1,344 summaries per sample using 10,000 draws.
- The original whole-brain training repetition is still underway. The local models have no reported clinical performance. No changes to the application model or access to any clinical test group.

## 29 December 2026 UTC · What changed the score on the original slices?

- Within the [three-center study](center-coverage.md), the original-plane check covers 281 records, including 258 accepted inputs. An independent summary check verified 1,032 model and volume combinations, 3,096 original-axis profiles and 64 summaries. A second implementation recomputed the first-axis measurements on 29 of the same scans.
- On the stored axis, 21,510 of 48,315 tissue planes exceeded the intensity derivative cutoff for the nine-position model, all 48,315 for the all-axial and spatially weighted models, and 48,303 for the 3D anatomy model E. This is a local intensity calculation with anatomy held fixed. It does not rank the models by clinical performance.
- Specified [a follow-up on the 12 remaining planes](weak-planes.md) after those counts. Preserve the original criterion, separate logit from calibrated score and check finite changes, including rounding and a within-scan comparison. No data from a new cohort or new choices of model or cutoff.

## 29 December 2026 UTC · Finite changes and routine MRI sources

- Implemented the [weak-response analysis and replay](weak-verification.md). Seven synthetic tests with 51 subtests passed, including sign, orientation, projection, precision and saturated-score checks. The development analysis is running.
- Reviewed [two clinical resources in the United Kingdom](clinical-scanners.md) for technical and workflow evaluation. An absent diagnosis cannot define a control. The Scottish comparison used scans more than a year before diagnosis. Its published flow requires a clarification of 100 studies or people. Neither source was accessed at the participant level.

## 29 December 2026 UTC · Cortex 1.5 and the unchanged P1 classifier

- Hardened the [local study reader](series-review.md) for conflicting identifiers, split acquisitions, contrast and repeated or blank frames. The application still allows appropriate original-frame review. Fixed the current-frame indication while hidden. Rechecked all 189 positions, four import routes, three references, playback and clearing.
- [Worker checks](dicom-evidence.md) on two training inputs with two encodings each reproduced the earlier reports. All 96 orientation trials plus 11 earlier validation tensors matched the [previous numerical results](orientation-results.md). Updated the positive artificial input and kept its earlier repeated planes as a rejection test. The full local suite through the L11 reporting change passed 1,006 tests and 497 subtests. Three upstream binding deprecation warnings remained.
- Added results for the unchanged pilot in [two development groups](model-card.md), including false alarms, missed cases and unavailable scans. No model, operating threshold or clinical test population changed. The new inspection rules require independent evaluation on routine clinical exports.

## 29 December 2026 UTC · Testing the highlighted parts of one scan

- Completed the first three-center map checks on 516 model and scan combinations. The independent program verified 336 descriptive and 736 ablation summaries using 10,000 draws. Both models supported the block experiment on only 82 of 258 available scans. A valid map need not support every analysis. Repeat training remains underway.
- Recorded [a separate P1 map check](map-intervention.md) before implementing it. Compare highlighted, low-ranked and random areas with the amount of change held equal across sets. Keep the MRI intensity and anatomical measurements distinct. Preserve the current score and show when a comparison is unavailable.
- The released research app remains 1.5. This study will use only the original 32 training inputs, 11 reused validation inputs and authorized technical examples. It does not reopen clinical tests or train a new classifier.

## 29 December 2026 UTC · All 48,315 source plane responses rechecked

- [The targeted plane study](weak-response-results.md) found positive derivatives on all 48,315 planes before and after calibration. Twelve remained below the required score activity. Their small artificial intensity changes left the working-precision outputs unchanged. So did the changes to their above-floor matches.
- The independent replay verified 102 ensemble evaluations on 17 unique selected planes after a correction to the order of arithmetic in one exact receipt check. No study cutoff, parameter or prior result changed.

## 29 December 2026 UTC · Testing limited scan coverage

- Verified all 1,614 original faces and [4,644 controlled cuts](boundary-results.md) on frozen estimates. All cuts triggered the area rule. They use related observations from 258 accepted scans.
- Recorded [a separate challenge](coverage-replay.md) to rerun tissue estimation on 32 clean training acquisitions and 96 matched pairs of shortened and zero-padded copies. Keep model inference disabled, and keep the original acceptance rule unchanged.

## 29 December 2026 UTC · Comparing matched edits on the P1 grid

- The [experiment with equal amounts of change](map-intervention-results.md) checked all 2,322 altered-input scores with a second implementation. The original validation highlights produced an average additional drop of 4.277 points on a 100-point scale. Changing estimated anatomy alone gave 4.270 points. Changing normalized intensity alone gave 0.0066 points.
- A different reference for the same score reduced the combined difference to 0.088 points. Match quality was imperfect. The inputs are artificial and all 11 validation cases have been inspected before. Keep these limits alongside the result. No change to the app's prediction or the clinical evaluation protocol.

## 29 December 2026 UTC · Running the paired coverage check

- Started the [full image preparation comparison](coverage-replay-execution.md). Each training acquisition contributes one intact image and three paired tests of limited coverage. All versions start with MRI pixels. The segmenter has no access to the reference tissue labels.
- The independent geometry and label comparison runs locally before the changed arrays are released. Neither a cropped image nor its zero-padded copy is sent to the disease model. The existing scan screen remains unchanged.

## 29 December 2026 UTC · Repeat acquisition after a motion concern

- The [D2 protocol](reacquisition.md) covers ten people in the 56–89 age range with a repeat acquisition during the same visit. D1 continues to use run 1 exclusively. We recorded D2 before retrieving run 2. The planned technical comparison concerns availability, score changes, estimated volumes and explanation stability.
- Earlier [scanner](repeatability.md) and [motion](motion.md) checks remain separate. Motion-triggered repeat acquisitions cannot estimate reliability for everyone, and a repeat is not a reference diagnosis.

## 29 December 2026 UTC · Cortex 1.6

- Added **Test this map** to the same workspace as the DICOM reader, original frames and 3D view. Compare the score response after changes to normalized signal, estimated anatomy or both. The matches are approximate and the edited inputs are artificial. See the [method](map-intervention.md) and [aggregate results](map-intervention-results.md).
- The [application tests](dicom-evidence.md) confirmed 216 edits on four representations of two training scans. The [storage tests](orientation-results.md) reproduced every result from 96 orientation trials. Neither comparison adds new participants.
- The classifier, calibration and decision rule remain frozen. The [model card](model-card.md) distinguishes these engineering checks from missed cases, false alarms and scans the app cannot score. The restricted clinical evaluation remains unopened.

## 29 December 2026 UTC · Three-group training and repeat

- [Full results](center-results.md) cover 281 planned development participants. Each group supplied an assessment that excluded it from training and calibration. The primary comparison of nine versus all axial positions had no overall decision estimate. Even perfect detection among the scored participants could not meet the 90% calibration requirement in two folds.
- With the separately specified balanced cutoff, the 3D model with estimated anatomy reached 70.9% balanced accuracy versus 54.1% for the all-position axial model. Regional volumes alone gave a similar ranking to the 3D model. These comparisons are exploratory and conditional on these groups.
- All 84 neural fits, 3,024 epoch records, stored scores and calibrations matched in a second execution. No model met the requirements for a strong performance claim. The application, calibration and independent test remain unchanged.

## 29 December 2026 UTC · Limits of a cutoff and data for field testing

- The [operating analysis](operating-results.md) found that changing only the cutoff of the original app could reach 71.0% at best for the weakest class rate across Bogotá and Santiago. This is a retrospective ceiling, calculated using outcomes. No new cutoff was selected.
- The same report gives six hypothetical referral settings and ranges across equally good age and sex matches. Independent calculations verified the extremes of all 108 matched comparisons. Clarified that the L1 denominator describes records because exact participant identity remains uncertain.
- Reviewed the [South London and Maudsley Image Bank](south-london.md) for future technical and demographic testing. The aggregate sequence counts require reconciliation and the no-diagnosis reference group cannot establish normal cognition. No request, access or patient-level processing took place.

## 29 December 2026 UTC · What might spatial detail add?

- The [three-group analysis](center-results.md) found similar rankings with 3D plus anatomy and with tissue measurements alone. We recorded [a follow-up](neighborhood-study.md) to test local neighborhoods against an order-independent calculation on the same full-scan grid, with a third comparison removing direct MRI intensity. The known development results motivated the question. Keep every previous analysis and cutoff unchanged.
- The [HABS-HD review](habs-hd.md) checked published Release 6 totals and what two marginal counts of T1-derived measurements can establish. Neither broad dementia labels nor regional measurements establish the number of eligible MRI and AD assessment pairs. No records were requested.

## 29 December 2026 UTC · Whole-scan neighborhood inputs

- Added [reproducible training and scoring](neighborhood-training.md) for the matched neighborhood study. Seven regression offsets reproduced. Of 281 development records, 258 retained input tensors and 23 kept their original failure status.
- The original coverage receipts accounted for 48,315 tissue-bearing planes among 75,552 acquired planes on these accepted inputs. The next block average preserved tissue support along each grid axis and the eight tissue fractions. All nine pooling denominators were positive on each accepted input. Coverage does not imply equal influence or that an incomplete acquisition is complete.

## 29 December 2026 UTC · Checking the added 3D signal

- Added [independent prediction, position and stability checks](neighborhood-training.md#independent-spatial-checks-and-interpretation) for both executions of the neighborhood experiment. The saved field represents the neural correction only. Summing it requires adding the intercept and regional offset to recover the full logit.
- The artificial checks include a reversed oblique grid, a deliberately damaged field, a missing tissue denominator, a rounded probability exactly at the cutoff and unpaired or unavailable acquisitions. They test the calculation. No clinical accuracy estimate follows from these tests.

## 29 December 2026 UTC · Fine and coarse local information

- The [two-resolution results](temporal-results.md) compare matched local tissue fields alongside a frozen whole-brain model. Both versions improved average ranking relative to V alone. The fine-minus-coarse AUROC difference was 0.0026 (95% interval −0.0011 to 0.0091). The fine model failed the [research advancement rule](temporal-detail.md).
- The repeat reproduced all 42 sets of weights and 1,512 epoch records. A second calculation verified 21,672 network outputs, 1,032 signed fields and 2,688 statistical summaries. The clinical test remains closed and the application is unchanged.

## 29 December 2026 UTC · Model dependence and map support

- The [three-group map and edit results](center-effect-results.md) include 258 usable scans. The model with local weighting emphasized the intended tissue. Its mean AUROC was 0.8033 with that feature and 0.8471 after removing it from the fitted score. This is a development observation with fixed coefficients.
- Both models supported visible maps on all 258 scans. The locally weighted model had insufficient positive support for the top-tenth overlap on all 258. The separate block edit comparison was possible for both models on 82. We retained the missing measurements. The application model and the independent study remain unchanged.

## 29 December 2026 UTC · Additional models, failure and uncertainty

- The [model comparisons](candidate-results.md) cover three whole-scan representations and a five-member combination. All 91 additional readouts reproduced. The independent checks covered 17,370 summaries. The local ranking model achieved 74.3% balanced accuracy at the secondary balanced rule. Its primary three-group comparison was unavailable. The guarded combination did not improve the weakest group.
- The [uncertainty checks](ambiguity-results.md) show that the order of the axial models could reverse under arbitrary assignments for the missing records. Model E retained a higher rank than B at both extremes in this sample. Across 12 class and group combinations the prediction set study returned the source label alone on average for 41.3% of planned records. No model, threshold or policy advanced into Cortex.

## 29 December 2026 UTC · Separate sampling variation from missing scores

- Added a [retrospective resampling study](rank-resampling.md) after reading the missing-rank endpoints. It asks how the endpoints change when records receive different weights. Previously reported estimates and the original five contrasts remain fixed.
- The synthetic check verified 625 small tables by exhaustive enumeration. With 281 artificial records the programs reproduced 150 interval summaries, 100 conditional variances and 50 sign tables. No access to additional clinical records or change to Cortex.

## 29 December 2026 UTC · Resampling the ranking bounds

- In the [paired resampling results](rank-resampling-results.md) the lowest possible 3D E minus all-axial B ranking difference on all planned records was 0.0599. Its central 95% interval across resamples ran from −0.0167 to 0.1405. The positive endpoint for these records does not establish a positive difference at a new site.
- A second calculation verified all 150 intervals, 100 exact conditional variances and 50 sets of sign counts. The training and clinical evaluation rules remain unchanged.

## 29 December 2026 UTC · Second anatomical reference

- Defined the [paired anatomical study](paired-anatomy.md) before registering the images or measuring agreement. The 20 people are eligible only for an anatomical measurement check.
- Added release and center aliases to the prior-use screen for future qualification. The screen cannot establish independent subjects or study approval.

## 29 December 2026 UTC · Input checks for same-day anatomical measurements

- Added the [private offline intake and segmentation workflow](paired-anatomy-execution.md). It links each T1 to the specified field and run, checks physical coordinates and pixels using two readers, and keeps failed segmentations in the audit.
- Synthetic tests cover ambiguous exports, swapped files, replay changes, axis order, units, origin shifts and reversals. No classification or clinical threshold is part of this check.

## 31 December 2026 UTC · Independent reconstruction of the neighborhood input

- The original serial reconstruction stopped on three single-precision differences in 84,541,440 values. The [rounding investigation](neighborhood-rounding.md) records the discrepancy and how the explicit eight-offset calculation now reproduces the frozen summation order.
- Kept strict array equality, retained the serial calculation as an additional diagnostic and added tests for two distinct midpoint cases and a deliberate input alteration. No model was refit or reselected for this correction.

## 31 December 2026 UTC · Paired magnetic field measurements

- Implemented the [second anatomical comparison](paired-anatomy-execution.md). Rigid alignment uses image intensities alone. Preserve direct and reverse fits, incomplete coverage and estimates under six fixed offsets.
- Independently count corresponding voxels by lookup and recompute intervals from resampling frequencies. Full-cohort bounds retain any observed side of an incomplete image pair. No clinical inference or change to the supplied viewer is part of this study.

## 31 December 2026 UTC · A different dementia at the same centers

- Recorded the [competing dementia analysis](competing-dementia.md) after reviewing the public inventory, before retrieving or scoring the FTD scans. The fixed design tests whether the existing two-group research classifier could be misleading on a third group.
- Keep all 115 planned records outside training and the binary comparisons. No change to the installed model, MCI analysis or independent evaluation.

## 31 December 2026 UTC · Checking an out-of-scope prediction

- Added the [local workflow and independent verification](competing-execution.md) for the competing dementia challenge. The research software retains rejected scans and compares predictions with the original rule.
- Tested missing demographics, duplicated records, score ties and failures. The interval check compares the simulation and convolution with a separate integer calculation. This milestone contains methods and synthetic tests only.

## 31 December 2026 UTC · Training for performance in the weakest group

- Recorded the [adaptive weighting experiment](group-risk.md) before any such fit. It changes which training errors receive the most weight while retaining the original 3D models, inputs, exposure and comparison groups.
- Specify both repeat training and acquisition checks. A change in this training objective cannot recover excluded scans or establish performance in an independent hospital.

## 31 December 2026 UTC · Matched starting points for adaptive training

- Added the [adaptive fit and history checks](group-training.md). The first epoch is tested against the original run, before any group-specific update. A separate calculation reconstructs weights and losses.
- Tests include incomplete groups, deliberate changes to saved histories and a check that changing excluded people's data leaves synthetic fitted weights unchanged. No research performance results are reported in this update.

## 31 December 2026 UTC · Source conflict under review

- An exact image match across incompatible source assignments triggered the planned hold before any competing-dementia classification. This affects interpretation of the earlier three-group development records. The installed pilot used a separate training source.
- Recorded a [release-wide numerical check and refit plan](release-integrity.md) before expanding the audit. Preserve original results, quarantine every affected record in the separate analysis, and withhold any clinical claim. No attempt to determine identity or a correct diagnosis is part of this work.

## 31 December 2026 UTC · Whole-volume context and comparison checks

- The [neighborhood analysis](neighborhood-results.md) reproduced 34,056 network outputs and 3,200 reported estimates across two runs. Local context failed the required improvement in ranking. The [source conflict](release-integrity.md) limits interpretation even though these calculations reproduced.
- Added [separate transfer and technical checks](group-evaluation.md) for the adaptive training experiment. The clinical comparison retains rejected images in both class denominators and recomputes each model's worst rate inside each resample.

## 31 December 2026 UTC · Check the full T1 release

- Added a [reproducible inventory and comparison](release-comparison.md). The remaining 68 sessions are for numerical integrity checks only. Segmentation and predictions are excluded for that group.
- The release-wide review now requires a second reconstruction of the file list, array digests and pair matches. A disagreement keeps the revised study on hold.

## 31 December 2026 UTC · Preserve denominators in the revised comparison

- The [revised competing dementia procedure](competing-execution.md) requires the release-wide check. It verifies the old totals, masks disputed inputs and never assigns them a prediction.
- The [refit procedure](reconciled-training.md) repeats all neural and regional comparisons twice. An omitted source is also a check on the training process. When exclusions affect only omitted records, the fit must reproduce its original training history and weights.

## 31 December 2026 UTC · Assess the revised models under the same rules

- Added the [paired assessment, map and acquisition checks](reconciled-evaluation.md). Compare all eligible inputs and every failure at the original planned positions. Missing decision rules remain unavailable.
- The map test compares high-activation regions with low-activation and randomized controls, separately for intensity and all input channels. A second calculation uses the repeated weights. These are research checks of model behavior.

## 31 December 2026 UTC · A resolution check before model input

- Specified a [technical study of stored spacing](portable-resolution.md) using public acquisition descriptions and T1 headers from a volunteer study. Examine whether the first geometry rule can distinguish coarse acquisitions from fine ones. Use artificial arrays and stop before segmentation. No clinical endpoint is involved.

## 31 December 2026 UTC · Investigate similar scans separately

- The [first release-wide check](release-comparison.md) did not satisfy exact agreement. Additional closely matching images appear outside the planned study groups. This discovery keeps the revised analysis on hold.
- Recorded an [additional review](release-flags.md) with another full search, different numerical checks and explicit stop conditions for any new overlap with a planned record.

## 31 December 2026 UTC · Cross-check release flags

- Added the [second search and verification procedure](release-review.md). It compares every flag with the initial report and requires the additional matches to be outside the analysis populations.
- The revised clinical calculations now require the separate review receipt and verify both the planned assignments and the exclusions. These checks do not establish independent clinical validity.

## 31 December 2026 UTC · Separate slice thickness from spacing

- A 64-plane synthetic series with 1 mm between centers and a nominal 5 mm thickness reached the anatomy stage in 1.6. New [reader and display rules](series-resolution.md) keep readable thick series available for inspection and withhold classification. Use the original 1.6 release for 1.6 replication.
- The viewer describes a model preference, displays the score in points and explains the unresolved issue in development data. No weights, calibration, threshold or historical result changed. The reader, geometry and codec checks passed 52 tests with 132 subtests. Packaging and release checks are separate.

## 31 December 2026 UTC · Header review across three protocols

- Two implementations agreed on [108 structural T1 headers](portable-results.md). All 97 coarse acquisitions stopped before resampling and all 11 finer ones reached the first step. We counted sessions because the number of low-field directories differed from the reported volunteer total.
- This technical result uses no labels, participant intensities, segmentation or classifier. Header checks cannot establish completeness or clinical suitability.

## 31 December 2026 UTC · Verification beyond a simulated file

- Prespecified the [scanner phantom comparison](phantom-input.md) after checking the original directory and before downloading the example DICOM objects. The experiment assesses import, physical geometry, ordering and incomplete series.
- Reviewed [additional European resources](european-access.md) for linked demographic, clinical and imaging information. Original scan availability and permitted linkage need confirmation before either resource can be used.

## 31 December 2026 UTC · Independent scanner decoding

- Completed the [nonhuman DICOM comparison](phantom-results.md). Reordering preserved all 80 decisions. Two GDCM reading modes confirmed the geometry and all 79,691,776 decoded values in 17 inspection-only stacks. The reader refused all 34 damaged exports.
- Retained 35 series refusals, including 29 for a negative identity-removal flag. No header was overridden. There was no clinical evaluation or model execution.

## 31 December 2026 UTC · Reviewing full and trimmed images

- The two numerical searches agreed. A further check stopped because the verifier interpreted a missing flag as a missing measurement. The [clarification](release-margin.md) describes the difference and retains the original threshold, exclusions and stop conditions.
- On a local check of the disputed numerical pattern, integer arithmetic confirmed that identical outer padding explains the threshold crossing. No identity or diagnosis can be resolved from this calculation. The complete review must still pass before any revised training.

## 31 December 2026 UTC · A specific cortical input

- Set out [one paired test of temporal cortical volume share](cortical-study.md) before generating the participant inputs for this comparison. Both neural models retain the whole scan. Match training, calibration and coverage. Keep the additional anatomical controls separate.
- The public template reproduced the previously stored 68-region field exactly on the local CPU. This is a software check. The revised release verification must pass before any participant analysis.

## 31 December 2026 UTC · Integrity review completed

- Repeated the [release inventory, numerical checks and quarantine](release-findings.md). Both searches agreed on nine disjoint pairs. All 18 records remain excluded. The source label conflict is unresolved.
- Kept both failed verification attempts and the original research results. The revised study rosters and previous model receipt passed their checks. The next comparisons keep the original failure-aware denominators.

## 31 December 2026 UTC · Matching the neural training runs

- Added the [paired cortical training implementation](cortical-training.md) and an independent calculation of training exposures, objective values and control-model optima. The input audit and second run remain required before score comparison.

## 31 December 2026 UTC · Preserving the comparison

- All 42 first-pass [adaptive fits](group-training.md) completed with matching first epochs. A separate calculation checked 222,912 training exposures. They include repeated epochs and are not independent people. The second installation is repeating the historical experiment on its original, disputed roster solely for reproducibility. The [revised roster](release-findings.md) excludes conflicts.
- Added [explicit cortical scoring, signed maps and independent checks](cortical-evaluation.md). The additional field requires a complete reconstruction. No prediction can be made from a regional measurement alone in either whole-volume arm.

## 31 December 2026 UTC · Empty margins can hide missing anatomy

- Completed the [paired preparation replay](coverage-replay-results.md) and separate check. All 96 shortened inputs stopped. All 96 matched inputs with zero padding passed. No altered input received a disease score. The descriptive candidate flagged all 96 padded versions and none of the 32 intact training images.
- Defined a [different-scanner and low-noise experiment](coverage-transfer.md) before generating the new measurements. The results cannot change the original intake criteria.

## 31 December 2026 UTC · Planning for missing results at clinical sites

- Reviewed [Amsterdam, Swedish and Ontario clinical sources](clinical-access-checks.md), including the limits of each reference assessment and access route. Checked the four illustrative per-class error limits by a separate exact binomial sum. No individual data were requested or added.

## 31 December 2026 UTC · Distinguishing correct series selection from a displayed result

- Added a [first-attempt workflow rehearsal](arrival-study.md). Its incomplete-reference bounds matched literal enumeration in 1,296 synthetic scenarios. The workflow retains unresolved ratings, missing attempts, wrong choices and hospitals without exports.
- Selected every option under every order of three artificial Enhanced MR objects. All 12 unsuitable choices stopped before anatomy. The menu could not distinguish them from the third option by sequence, plane count or dimensions alone. No clinical images or scores entered these checks.

## 31 December 2026 UTC · Stored orientations and preliminary series review

- Verified [all 96 orientation challenges](orientation-results.md) and the 11 earlier validation records with Cortex 1.7 build 11. The scores and signed fields reproduced. Repeating earlier inputs adds no independent clinical evidence.
- Added [preliminary warnings and privacy blocking](series-menu.md) for mixed uploads in the 1.8 candidate. Checked 80 calibration series from 2,412 objects in both file orders. Every previously marked privacy refusal was signalled. The user still selects a series. Each selection goes through the unchanged full reader.
- Verified that a simulated prior score disappears before selection. Tested keyboard and pointer use at five widths. The candidate still requires the separate packaged checks before local release.

## 31 December 2026 UTC · Checking demographic denominators before acquisition

- Compared published enrollment, diagnosis and imaging counts for the [Shanghai Memory Study and BioFIND](clinical-denominators.md). The first has demographic totals to reconcile. The second could support a separate MCI study subject to authorization and scan checks. Neither contributes training or test data.

## 31 December 2026 UTC · Read earlier results in context

- Added a [guide to the study](README.md) and a source notice to twelve earlier reports covering the original three-group intake, checks and performance. Compared each file with its archived version before publication. The numerical accounts beneath the notices are unchanged. The [source conflict](release-findings.md) remains unresolved.

## 31 December 2026 UTC · Scan size and a secondary study lead

- Recorded the [separate volume memory study](volume-memory.md) after identifying four compact-field failures among 40 images. The original measurements remain separate.
- Reviewed [Brain/MINDS aging](brain-minds.md) for a possible DICOM and mild cognitive impairment study. Population wording and the available demographic fields require clarification. No access was requested.

## 31 December 2026 UTC · Paired anatomical measurements

- Completed the [3 T and 7 T comparison](paired-anatomy-results.md) and verified 864 sets of voxel counts and 63 aggregate measurements. Four inputs exceeded the original processing limits. The 16 paired measurements concern anatomy in young adults. The estimated hippocampal volumes were larger than the manual tracings on average.
- Added [separate rolling-buffer software](volume-memory-execution.md) for the size-limit study. The original masks, comparisons and local app remain unchanged.

## 31 December 2026 UTC · Training emphasis and scanner comparisons

- Reported the [original group weighting comparison](group-results.md). All 42 new neural fits reproduced. The minimum rate for E stayed at 45.5%, and its mean balanced accuracy decreased slightly. These are provisional research estimates. We kept the original source assignments in this study.
- The normalized difference in movement across scanners was 0.0063 for adaptive minus fixed E. Recounted the scanner pairs, reference spread, ratios and paired intervals. Corrected [a description of repeated scans on one scanner](group-evaluation.md) and added synthetic cases with and without an initial score. The numerical procedure and decision criteria did not change.
