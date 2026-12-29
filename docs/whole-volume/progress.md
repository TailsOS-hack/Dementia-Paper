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
