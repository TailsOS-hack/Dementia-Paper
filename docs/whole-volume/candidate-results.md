# Three ways of representing a whole scan and one test of combining models

> **Provisional results · 31 December 2026.** A [subsequent check](release-findings.md) found the same image under conflicting diagnoses in the source release. This report retains the original development assignments. The [revised analysis](reconciled-evaluation.md) excludes disputed images.

**Development results · 29 December 2026 UTC.** We asked whether a pretrained transformer, local tissue measurements or shape summaries provided useful information beyond simpler regional measurements. We then tested whether a combination could improve performance in the weakest group. **No approach passed its conditions for advancement.** The studies used the same 281 planned records as the [three-group comparison](center-results.md). All 23 failed inputs stayed in the denominator where a decision was needed. The [installed model](model-card.md) remains unchanged.

## Which comparisons were possible?

We assessed each contributing group in turn, keeping it out of model fitting and calibration. The three primary contrasts for the representation studies were Stable minus V, Pair minus J and Form minus Volume. Each asked about balanced accuracy at a cutoff chosen to reach at least 90% sensitivity in the training groups. **All three overall estimates were unavailable.** In two of three rotations even a positive flag on every available AD record could not meet this requirement. See the [availability calculation](center-coverage.md). The later combination study had its own question and fixed rule.

We report additional measures under the original plans. Within each group AUROC uses raw scores on available records. The age column restricts AD and control pairs to a gap of at most three years. A person can occur in many pairs. Brier is the mean squared difference between a calibrated score and the source label, among available scores. All columns give equal weight to each of the three groups.

| Study and model | AUROC (95% interval) | Within 3 years | Brier | Balanced (%) | Zero (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| T2 · First | 0.763 (0.686 to 0.830) | 0.766 | 0.206 | 60.9 | 61.0 |
| T2 · Mean | 0.763 (0.686 to 0.830) | 0.757 | 0.206 | 59.9 | 60.9 |
| T2 · Random | 0.563 (0.472 to 0.651) | 0.575 | 0.270 | 49.8 | 48.3 |
| T2 · Terms | 0.845 (0.774 to 0.906) | 0.821 | 0.166 | 67.0 | 70.5 |
| T2 · Joint | 0.835 (0.765 to 0.894) | 0.811 | 0.169 | 63.0 | 68.4 |
| T2 · Stable | 0.833 (0.763 to 0.894) | 0.806 | 0.179 | 65.8 | 70.7 |
| L3 · Grid | 0.845 (0.774 to 0.906) | 0.821 | 0.166 | 67.0 | 70.5 |
| L3 · Shape | 0.838 (0.768 to 0.897) | 0.817 | 0.170 | 65.7 | 70.1 |
| L3 · Signal | 0.848 (0.781 to 0.903) | 0.829 | 0.184 | 71.0 | 71.7 |
| L3 · Pair | 0.852 (0.785 to 0.906) | 0.830 | 0.180 | 74.3 | 72.2 |
| L5 · Volume | 0.845 (0.774 to 0.906) | 0.821 | 0.166 | 67.0 | 70.5 |
| L5 · Form | 0.817 (0.740 to 0.883) | 0.803 | 0.180 | 69.7 | 71.2 |
| L5 · Guard | 0.818 (0.741 to 0.884) | 0.806 | 0.179 | 69.7 | 70.9 |

The last two columns give balanced accuracy (BA). Balanced uses a cutoff maximizing calibration BA. Zero flags a raw logit at or above zero. Both count unavailable decisions against the relevant class. The three five-measurement controls Terms, Grid and Volume reproduce J's AUROC and secondary BA values in each group. They are separate fits. Their group Brier losses differed from J by less than 0.00000003.

### Which cases were missed and which controls were flagged?

The following counts combine all three groups at their **secondary balanced rules**. Each planned record contributes once to the counts. The earlier means give equal weight to groups. A missed AD case here has an available score below the cutoff. A false alarm is a control flagged as AD. Unavailable records count separately.

| Model | Correct AD | Missed AD | AD unavailable | Correct CN | False alarms | CN unavailable |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Stable | 126 | 7 | 17 | 44 | 81 | 6 |
| Pair | 93 | 40 | 17 | 108 | 17 | 6 |
| Guard | 112 | 21 | 17 | 82 | 43 | 6 |

All models faced the same 107 AD records and 75 controls in Santiago. With this rule, Stable flagged almost all scored controls in that group. Pair correctly cleared 63 controls but flagged only 61 of the 107 planned AD records. In Bogotá it flagged 13 of 22 AD records and correctly cleared 37 of 45 controls. The apparent trade-off could reflect how scores shift between groups. No cutoff was changed using these outcomes.

## What did the added information change?

**[T2 · frozen transformer](transformer-study.md).** The field around the brain had to expand on 215 of 258 accepted scans to include all estimated tissue. In a fixed 96³ grid, expansion makes each cell larger. The maximum expansion was 16.1%. Averaging all 216 pretrained tokens improved mean AUROC against the same pooling of randomly initialized features by 0.200 (0.109 to 0.292). Compared with taking just the first output token, the difference was 0.000 (−0.009 to 0.009). Both summaries followed attention to the full input. First does not mean a single MRI slice.

Joint added global and locally weighted transformer features to five directional terms. Stable also penalized differences in average training scores across centers within each class. Stable minus Terms in mean AUROC was −0.012 (−0.028 to 0.004). The encoder was frozen. Its pretraining overlap with these participants is unresolved. See [input and model verification](transformer-execution.md) and the [BrainIAC publication](https://doi.org/10.1038/s41593-026-02202-6).

**[L3 · local tissue and intensity](local-profiles.md).** Grid used five directional measurements. Shape added neighborhood tissue fractions and Signal added local intensity summaries. Pair also learned to order AD and control records from the same group, weighting close ages more. Pair minus J gave 0.006 (−0.019 to 0.031) in mean AUROC and 7.2 (2.0 to 12.7) points in secondary BA. Pair minus the refitted 3D network E gave 0.009 (−0.017 to 0.035) in AUROC and 3.4 (−2.4 to 9.4) points in secondary BA. A gain over one control at one operating rule cannot substitute for the unavailable primary result.

For all 258 Pair predictions the same logit could be recovered from two sets of local contributions plus the same intercept, within an absolute error of 0.000000000001. Their mean signed rank correlation was 0.899, but the mean Dice overlap of the strongest positive tenth was 0.540. Each contribution map allocates a training mean differently. These [exact sums](local-execution.md) are distinct from the 3D gradient maps in Cortex. Neither method establishes a disease location.

**[L5 · 3D shape on two grids](grid-study.md).** Form added shape to five regional measurements. On the native grid, Form minus Volume gave −0.028 (−0.056 to −0.006) in AUROC. Guard also trained against the less favorable of two representations. For the two BrainLat groups the mean absolute change between grids fell by 0.111 points per 100 (95% interval 0.077 to 0.147) relative to Form. Both grids use the same estimated anatomy. This is a test of resampling, separate from acquiring another scan. The [grid experiment](grid-execution.md) did not establish a gain in accuracy.

## Does combining models help the weakest group?

The [L7 comparison](combined-model.md) used five members. B sees every axial position. E combines 3D features and regional measurements. V adds a local term and changes the training objective. J uses five directional measurements. Pair uses tissue, intensity and ordering. We limited the range of each raw input before combining predictions. Equal averaged them. Average fitted nonnegative weights and an intercept, balancing the loss over groups and classes. Guarded gave greater influence to large training losses.

| Model | Mean BA (%) | Lowest group BA (%) | Lowest class rate (%) | Mean AUROC |
| --- | ---: | ---: | ---: | ---: |
| B | 56.5 | 49.6 | 27.3 | 0.682 |
| E | 69.6 | 68.0 | 45.5 | 0.843 |
| V | 70.3 | 64.3 | 45.5 | 0.803 |
| J | 70.5 | 68.4 | 45.5 | 0.845 |
| Pair | 72.2 | 70.7 | 54.5 | 0.852 |
| Equal | 72.5 | 70.3 | 45.5 | 0.840 |
| Average | 69.6 | 67.9 | 45.5 | 0.845 |
| Guarded | 66.9 | 65.8 | 36.4 | 0.850 |

This comparison uses zero as the fixed raw cutoff. The lowest class rate is the minimum of the three sensitivities and three specificities. The lowest group BA is the minimum of three within-group BAs. Relative to Equal, Guarded changed the **lowest group BA** by −4.5 (−13.6 to 0.0) percentage points. We recomputed the minimum within each draw. A different group can determine it each time. All three combinations could emit both labels, but Guarded missed the required improvement. The separate [execution record](combined-execution.md) gives the fitting and verification details.

## Repetition and limits

Across T2, L3 and L5 the 42, 28 and 21 fitted readouts, respectively, reproduced on repetition. An [independent calculation](extension-verification.md) checked all 17,370 summary estimates and drift measurements, including unavailable results. We separately verified the 258 supported transformer projections. The L7 summary agreed between the two sets of input models. This tests repeatability on the same system. It does not add independent samples.

The 95% intervals use 10,000 paired draws within group and source diagnosis. They condition on the fitted models and these three contributing groups. They do not account for selecting new sites, new training samples or the many comparisons we made. Clinical or technical performance in an unseen hospital remains unknown. No clinical test was opened.

Data sources include [Besga and colleagues](https://doi.org/10.5281/zenodo.3935636) and [BrainLat](https://doi.org/10.1038/s41597-023-02806-8) via [FOMO260K](https://doi.org/10.1038/s41597-026-07688-0). Retain the [noncommercial collection terms](https://creativecommons.org/licenses/by-nc-sa/4.0/). No images, weights, individual scores or maps are shared.
