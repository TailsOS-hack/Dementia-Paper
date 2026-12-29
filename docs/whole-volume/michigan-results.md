# Secondary MCI analysis in Michigan

**WHV-M2 · first analysis.** Followed the [Michigan plan](mind.md) on [Michigan Neural Distinctiveness v1.0.4](https://doi.org/10.18112/openneuro.ds007857.v1.0.4). Credit to Polk, Gagnon and Simmonite and to [Gagnon et al.](https://doi.org/10.1186/s12883-019-1294-6). This study compares research scores by provider-assigned cognitive group. It does not evaluate Alzheimer’s disease accuracy, diagnose MCI or measure subsequent decline.

## Who contributed to the comparison

Of 302 roster entries, 289 had a CN or MCI designation. The designated session supplied one T1 for 282 people. Technical checks rejected 137 for discrepant spatial coordinates and 33 for tissue at the image margin. The remaining 112 of 282 (39.7%) passed and yielded scores and explanations. All 16,155 segmented planes in the 17,472 acquired planes reached the volume grid on those 112. No rejected image contributes a score.

| Sample | Accepted CN | Accepted MCI | Mean E, CN | Mean E, MCI | MCI minus CN (95% interval) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Post-upgrade period, focal | 40 / 158 | 13 / 49 | 0.328 | 0.462 | +0.134 (+0.019 to +0.256) |
| All periods, sensitivity | 99 / 232 | 13 / 50 | 0.346 | 0.462 | +0.116 (+0.007 to +0.231) |

The rows overlap. Intervals resample people within each group 10,000 times. The upgrade label concerns the functional acquisition period. It does not establish a structural scanner change. Among CN records the post-minus-pre difference was −0.030 (−0.087 to +0.027). Acceptance in CN was 59/74 before the upgrade and 40/158 afterward. There was no pre-period MCI group for a parallel comparison.

## Why the contrast remains uncertain

The post-period estimate adjusting for age, recorded sex and education code was +0.114 (HC3 interval −0.037 to +0.264, 53 people). The data are compatible with a small negative difference as well as a positive one after those adjustments. Fewer than three in ten designated post-period images contributed in **either** group. None of these intervals accounts for systematic exclusion, cross-cohort shift or study selection. The [coordinate sensitivity analysis](michigan-coordinates.md) concerns an additional source of uncertainty. It cannot validate either transform.

The mean within-tissue rank correlation of E’s signed maps under added intensity noise with tissue channels held fixed exceeded 0.9999 in both post-period groups. In contrast, the mean signed-map rank correlation between D and E was negative in both groups (CN −0.195, MCI −0.155). On average, 72.7% and 58.9% of unmasked positive E signal lay outside the comparison foreground. The displayed overlay masks this signal. Noise stability alone says little about whether the highlighted anatomy is specific or faithful.

No demographic subgroup accuracy, predictions for individuals, images or maps are released. The [method](mind.md) lists the recorded variables and prespecified analyses. Small cells are suppressed.
