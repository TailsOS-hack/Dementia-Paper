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
