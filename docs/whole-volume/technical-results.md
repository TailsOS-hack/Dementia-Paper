# Independent technical checks

These experiments assess measurement behavior. Neither establishes accuracy for Alzheimer's dementia, normal cognition or MCI. No technical image entered the original classification model or changed its threshold. Details and sources are in the [scanner protocol](repeatability.md) and [motion protocol](motion.md). All intervals are 95% participant-bootstrap percentile intervals from 10,000 draws. Each draw carries the same person's acquisitions together. Bootstrap intervals at a boundary can be degenerate.

## WHV-R1 · scanner repeatability

ON-Harmony included 165 acquisitions in 20 volunteers aged 19 to 50. Of these, 147 passed. The other 18 failed the field-of-view check when estimated tissue reached the scan margin. All retained scores were below the locked threshold of 0.5349, with a range of 0.0450 to 0.4851. Lack of threshold changes in a young cohort is weak evidence for robustness in the intended age and disease groups.

| Comparison | Scheduled | Scored | Usable score pairs | People with pairs | Mean within-person median absolute score difference (95% interval) |
|---|---:|---:|---:|---:|---:|
| Across scanners | 120 | 109 | 247 / 300 | 20 | 0.0155 (0.0125 to 0.0186) |
| Same scanner | 54 | 47 | 111 / 135 | 8 | 0.0136 (0.0064 to 0.0226) |

One baseline acquisition per repeat volunteer contributes to both rows. Eleven volunteers had complete data across six scanners. The first-session coverage ranged from 60% to 100% across hardware groups. Within the eight people with both comparisons the mean paired difference in score variation was −0.0013 (−0.0076 to 0.0041). There is no clearly resolved scanner penalty in that comparison.

**Map quality.** All 127 registration attempts passed the mask-overlap rule. In paired participants the mean change in median signed rank agreement, across minus within scanner, was −0.0225 (−0.0327 to −0.0132). The unpaired summaries were 0.954 and 0.974. Each accepted scan had some positive AD support. However, 137 of 147 lacked positive values over a full tenth of the mask. None of the 247 cross-scanner pairs supported the prespecified positive-top-decile Dice calculation. Too few repeat volunteers contributed to estimate within-scanner Dice reliably. Do not substitute zero, a different target or an absolute-value map for this undefined endpoint. The displayed positive maps alone would hide this limitation.

## WHV-Q1 · experimental scan-quality model

The [original decision criteria](motion.md) were published before the first fit. This independent monitor uses central image blocks and has no access to dementia labels, diagnoses or clinical predictions. All 294 development scans belonged to 100 people. The fixed five-fold out-of-fold threshold for the 48-feature model was 0.4008460. The independent edge-only reference used 0.2817581. The private quality manifest was sealed as `c6e48abd540204b48d935faaec9b8dfde175a426c98b55f8771a98cb93228b3c`. The later Copenhagen ratings and images were processed only after that lock.

| Cohort and monitor | People | Images | Severe sensitivity | Other-image specificity | Balanced accuracy (95% interval) | AUROC (95% interval) |
|---|---:|---:|---:|---:|---|---|
| MR-ART development, full | 100 | 294 | 90.2% | 87.0% | 88.6% (85.0–92.1) | 0.950 (0.925–0.972) |
| MR-ART held out, full | 48 | 142 | 89.2% | 87.0% | 88.1% (83.2–92.9) | 0.971 (0.951–0.988) |
| MR-ART held out, edge | 48 | 142 | 89.2% | 66.2% | 77.7% (71.3–84.0) | 0.870 (0.819–0.920) |
| Copenhagen, full | 22 | 66 | 100.0% | 70.0% | 85.0% (78.6–92.3) | 0.973 (0.938–0.996) |
| Copenhagen, edge | 22 | 66 | 83.3% | 70.0% | 76.7% (67.1–86.1) | 0.846 (0.736–0.946) |

All acquisitions yielded quality indices. The held-out comparison included 65 severe and 77 other images. Sensitivity was 89.2% (81.7–95.7) and specificity 87.0% (79.8–94.2). In Copenhagen, all 36 neuroradiologist-rated severe images were flagged. Specificity on the 30 remaining images was 70.0% (57.1–84.6). The bootstrap cannot estimate uncertainty beyond the observed perfect sensitivity. All three readers supplied ratings. The median-reader endpoint yielded 100% sensitivity and 67.7% specificity. Rank correlations of the index with each observer's quality grade ranged from −0.906 to −0.860. Higher grades on this scale denote better quality, opposite to MR-ART. These instruments, ages and acquisition settings differ.

**Decision.** Both best-grade false-alarm rates were under 10%. The full model met the predeclared criteria internally and missed the minimum 75% specificity in Copenhagen. A high ranking measure did not yield an adequate decision rule. Do not change the cutoff using the transfer data. Cortex offers manual review and no automated quality warning. No image was removed from the separate motion study on the basis of this experiment.

**Data audit.** The exact byte and canonical pixel screen covered 1,308 source images across the seven components, including 436 MR-ART and 66 Copenhagen acquisitions. No exact matches were found. Repeated acquisitions remain deliberately linked. File-level checks cannot verify identities across releases.
