# What changes when the original MRI is blurred?

**WHV-X2, exploratory.** [Protocol](native-occlusion.md) · [verification plan](native-verification.md) · [implementation](../../cortex/study/native_occlusion.py) · [verification code](../../cortex/study/native_verification.py)

The E ensemble's score moved in different directions after blurring the highlighted and control areas. There was no clear evidence that the highlighted areas produced larger **absolute** changes. Most of the difference in direction disappeared when we held the anatomical processing fixed. Blur changes tissue estimates well beyond the edited pixels. These results cannot validate a map of disease location.

## Paired results

All 11 historical development validation participants had a usable fixed AD target. All 66 edited images were processed in both paths. Each row below compares the highlight with one control on those same 11 people. Signed drop is the original AD score minus the score after blur. The contrast in absolute change takes the magnitude **before** subtracting the control. Entries are mean differences in score units with 95% percentile intervals from 10,000 paired resamples.

| Blur SD | Control | Signed drop, fresh processing | Absolute change, fresh processing | Signed drop, original labels, scale and grid |
|---|---|---:|---:|---:|
| 3 mm | Random | 0.02908 [0.01035, 0.04596] | −0.00227 [−0.01796, 0.01361] | 0.0000442 [0.0000231, 0.0000616] |
| 3 mm | Low support | 0.04206 [0.01471, 0.07368] | −0.01114 [−0.04707, 0.01672] | 0.0000341 [0.0000193, 0.0000466] |
| 1.5 mm | Random | 0.01496 [0.00688, 0.02336] | −0.00608 [−0.01515, 0.00250] | 0.0000121 [0.0000065, 0.0000171] |
| 1.5 mm | Low support | 0.01728 [0.00249, 0.03622] | −0.00954 [−0.02865, 0.00513] | 0.0000089 [0.0000046, 0.0000128] |

For the 3 mm random contrast the median signed difference was 0.03196. The mean was positive after dropping any one pair. Enumerating all 352,716 multiplicity patterns covering 285,311,670,611 ordered resamples gave limits [0.01063, 0.04608]. This checks the simulation for one contrast conditional on the observed people and matches. It does not address uncertainty from choosing the matches, refitting or sampling new sites.

## What the edits changed

At 3 mm the mean signed drops for highlighted, random and low-support areas were 0.02034, −0.00874 and −0.02172 respectively. Threshold crossings occurred only after control edits with fresh processing. The paired main effect for fresh processing minus the fixed path was 0.02903 [0.01031, 0.04593]. For the highlighted areas the mean absolute regional and spatial logit changes were 0.13971 and 0.00215. The fixed path removes the regional shift by construction. Several steps differ between the paths, so the difference cannot be attributed to segmentation alone.

| 3 mm edit | Selected tissue | Taper-weighted fraction | Standardized change | Changed labels inside | Changed labels outside | Outside share of all changes | Mean volume shift |
|---|---:|---:|---:|---:|---:|---:|---:|
| Highlight | 9.98% | 9.14% | 0.01784 | 15.28% | 2.53% | 59.61% | −4.57 mL |
| Random | 10.29% | 8.82% | 0.01492 | 21.72% | 4.11% | 62.35% | −7.54 mL |
| Low support | 10.26% | 9.27% | 0.01629 | 27.70% | 3.41% | 51.88% | −7.95 mL |

The inside and outside percentages each use their own region within the union of the original and new foreground as denominator. Only selected original foreground was edited. Changed voxel fractions agreed with selected fractions to within 0.001 percentage point. The mean dominant-tissue mismatch was 16.87% of matched blocks for either control. The highlighted edits were stronger by 0.00292 [0.00241, 0.00342] relative to random and 0.00155 [0.00118, 0.00196] relative to low support, measured as absolute intensity change per foreground voxel divided by the white matter to fluid contrast. At 1.5 mm these differences were 0.00118 [0.00087, 0.00147] and −0.00020 [−0.00048, 0.00011]. Equal nominal volume does not make edits equally strong.

## Verification

Reprocessing the 11 untouched images recovered the starting anatomy, model inputs and decisions. Independent nearest-grid assignment agreed throughout 48,193,641 foreground comparisons across three masks. These include 648,999 comparisons where a different nearest-neighbor tie convention could change mask membership. All 66 intervention arrays and fixed-label checks passed. Maximum discrepancies in the score checks were below 0.00000008. A separate calculation recovered all 176 recorded summaries to within 0.000000000000002. The 66 altered segmentations were each computed once. The verification reran the untouched segmentations, regenerated the edits and checked the records.
