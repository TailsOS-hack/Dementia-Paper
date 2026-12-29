# Michigan · When scan availability changes the comparison

**Secondary MCI research.** The [original analysis](michigan-results.md) remains the reference. The [coordinate check](michigan-coordinates.md) and [exclusion analysis](michigan-selection.md) are exploratory. All three use the same people and E model. No new diagnosis, clinical performance evaluation, MCI threshold or assessment of future decline is implied.

## Two spatial conventions

Of 282 selected scans, 137 had discordant scanner and aligned coordinates. We retained 121 for a separate calculation under both conventions, yielding 242 processing attempts. The other 16 exceeded the predefined displacement limit or differed in axis direction. We left the original 145 concordant cases unchanged.

Across all periods the strict analysis scored 112 people. Scanner space yielded 189 and aligned space 198. The latter two had 77 and 68 margin failures, respectively, in addition to the 16 technical exclusions. Every scored scan had measured support at every estimated brain-bearing source plane. No source header was rewritten.

The focal period had 49 MCI and 158 control participants with a selected image. The upgrade designation concerns the functional acquisition period. The columns give contrasts in the model’s AD score, MCI minus controls. A score is a model output on a 0 to 1 scale.

| Convention | Scored MCI | Scored controls | Score difference (95% interval) | Adjusted n | Adjusted difference (95% interval) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Strict | 13 | 40 | +0.134 (+0.019 to +0.256) | 53 | +0.114 (−0.037 to +0.264) |
| Scanner | 33 | 97 | +0.114 (+0.043 to +0.185) | 129 | +0.078 (+0.008 to +0.148) |
| Aligned | 35 | 104 | +0.103 (+0.038 to +0.170) | 138 | +0.070 (+0.006 to +0.135) |

The first interval resamples people within groups 10,000 times. Adjustment uses age, recorded sex and the education code with an HC3 interval. The analyses overlap. The post hoc intervals condition on passage through the technical checks. Their exclusion of zero in some rows cannot establish a group effect in the full cohort.

- In the 77 additional scans with a score under both conventions the mean absolute difference was 0.03572 (95% interval 0.03231 to 0.03923). Aligned minus scanner scores averaged +0.03571 (0.03230 to 0.03923). The fraction changing class was 1.3% (0 to 3.9%). These are paired processing differences in research scores. No class is assessed as correct.
- Among the 130 post-period people scored by both alternatives, including unchanged original scans, the group difference was +0.114 in scanner coordinates and +0.110 in aligned coordinates. The latter estimate shifted to +0.103 after including all accepted aligned scans.
- Relative to the original sample, adding the new scanner-space results increased the MCI mean by 0.0027 and the control mean by 0.0231. Under the aligned procedure the corresponding changes were 0.0165 and 0.0472. The group contrast shrank in both comparisons.
- Including the earlier functional acquisition period gave unadjusted differences of +0.111 (+0.043 to +0.179) for scanner space and +0.109 (+0.047 to +0.174) for aligned space. The pre-period group alone cannot support an MCI comparison.

## Which conclusions require a missingness assumption?

We asked how uncertain the difference would be **if every technically excluded participant could have provided a usable equivalent scan**. We did not score any failed image. The sensitivity parameter d limits how far each excluded group's unknown mean could lie from its own observed group mean. Each group may move in a different direction. Means are limited to the 0 to 1 score range. The ranges below use the original 207 participants with designated post-period images.

| Limit d | Strict | Scanner | Aligned |
| --- | ---: | ---: | ---: |
| 0 | +0.134 | +0.114 | +0.103 |
| 0.05 | +0.060 to +0.208 | +0.078 to +0.149 | +0.072 to +0.135 |
| 0.10 | −0.014 to +0.282 | +0.042 to +0.185 | +0.041 to +0.166 |
| 0.20 | −0.162 to +0.430 | −0.029 to +0.256 | −0.022 to +0.229 |
| 1, unrestricted | −0.707 to +0.774 | −0.289 to +0.424 | −0.247 to +0.381 |

The smallest d allowing zero was 0.0906 under the original rule, 0.1596 for scanner space and 0.1648 for aligned space. If excluded participants instead shared one unknown mean across both groups, the ranges were +0.027 to +0.040, +0.038 to +0.097 and +0.039 to +0.095. This last restriction is unverified. The score difference need not remain positive without it or another restriction.

Holding the 206 complete demographic records fixed, unrestricted completions yielded adjusted coefficient ranges of −0.733 to +0.781, −0.320 to +0.416 and −0.279 to +0.375 respectively. These are ranges of possible values for the observed sample under assumptions, distinct from sampling intervals. They do not represent predictions for excluded people.

A separate calculation rebuilt the 15 unadjusted ranges and located the first possible ties by bisection. Both parent analyses, the ordering, method identities, eligibility and denominators were checked before interpretation. No individual results or maps accompany these tables. The two alternatives improve yield, yet neither establishes the correct physical coordinates. The original reader and study rules are unchanged.

Source credit goes to Polk, Gagnon and Simmonite, [Michigan Neural Distinctiveness v1.0.4](https://doi.org/10.18112/openneuro.ds007857.v1.0.4), and [Gagnon et al.](https://doi.org/10.1186/s12883-019-1294-6). See the [bounded-outcome method](https://doi.org/10.1016/S0304-4076(97)00077-8) for background.
