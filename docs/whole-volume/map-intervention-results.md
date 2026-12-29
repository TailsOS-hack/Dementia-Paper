# What changed when we blurred the highlights?

**WHV-E3 · Exploratory development results, 29 December 2026 UTC.** This [map experiment](map-intervention.md) used the unchanged [P1 research model](model-card.md). We blurred copies of the same inputs. Each copy changed either normalized MRI signal, the nine estimated anatomy channels or both. We kept the original prediction target fixed. No source image, classification or map was replaced. The 32 training cases were in sample. The other 11 cases had been used in previous validation analyses.

## What we compared

For each map we used blocks covering about one tenth of estimated tissue. We paired the highlighted blocks with low-ranked blocks and four sets of randomly chosen alternatives matched as closely as possible for dominant tissue and occupancy. We equalized the **sum of absolute changes** separately for signal and for anatomy across the six sets. This does not make the edits biologically equivalent.

The table shows **mean drops** in the score for the originally displayed class, on a 0 to 100 scale. A negative drop means the score rose. The difference is the highlighted drop minus the mean of the four random sets, paired within each person. The interval shows the 2.5th and 97.5th percentiles across 10,000 participant resamples. These intervals describe these fixed fits and cohorts. They exclude refitting, source selection and the choice of experiment.

| Set and map reference | Highlighted | Low-ranked | Random mean | Difference (interval) | Larger drop in highlights |
| --- | ---: | ---: | ---: | ---: | ---: |
| Training · original | 4.440 | −0.001 | 0.506 | 3.934 (3.252 to 4.675) | 32 of 32 |
| Training · foreground | 3.994 | −1.776 | 1.173 | 2.821 (2.109 to 3.549) | 29 of 32 |
| Training · tissue | 0.321 | −1.460 | −0.206 | 0.527 (−0.562 to 1.636) | 15 of 32 |
| Reused validation · original | 4.164 | −0.240 | −0.113 | 4.277 (3.745 to 5.029) | 11 of 11 |
| Reused validation · foreground | 3.847 | −0.987 | 0.573 | 3.274 (2.397 to 4.194) | 11 of 11 |
| Reused validation · tissue | 0.174 | −0.356 | 0.086 | 0.088 (−1.152 to 1.353) | 5 of 11 |

The table uses both channel groups. The [three references](reference-fields.md) explain the same prediction. Their highlighted locations and the amounts changed can differ. Training and validation results are displayed separately. No participant was missing from these comparisons.

## Which part of the input mattered?

The next table reports paired differences in the same score units. Positive values indicate a greater mean drop for highlighted blocks. The last column describes how often a highlighted block and a random match disagreed about which tissue was most abundant, averaged across blocks and matches within a person and then across people.

| Set and reference | Signal alone | Anatomy alone | Both | Dominant tissue differed |
| --- | ---: | ---: | ---: | ---: |
| Training · original | 0.0086 | 3.9251 | 3.9341 | 20.13% |
| Training · foreground | 0.0164 | 2.8042 | 2.8214 | 17.77% |
| Training · tissue | −0.0037 | 0.5309 | 0.5272 | 12.47% |
| Reused validation · original | 0.0066 | 4.2702 | 4.2773 | 19.84% |
| Reused validation · foreground | 0.0130 | 3.2602 | 3.2741 | 16.86% |
| Reused validation · tissue | 0.0010 | 0.0870 | 0.0877 | 11.56% |

For the original validation map the 4.277-point difference was almost entirely reproduced by changing the estimated anatomy inputs alone. The signal-only interval ran from 0.0048 to 0.0083 points. This manipulation held anatomy fixed, so it bypassed any change in anatomy estimation that a different MRI signal could cause. The groups have different units. The separate effects need not add up to the combined effect.

The model can rely on features common to one tissue type even where the highlight itself adds little. Incomplete matching, atypical edited inputs, the coarse model grid and dependence on the map reference limit this evidence. The experiment does not identify a disease location, certify diagnostic validity or prove an effect of removing biological tissue.

## Verification

The [study program](../../cortex/study/intervention_study.py) completed 129 map comparisons and 2,322 altered-input evaluations. The [second implementation](../../cortex/study/intervention_check.py) reproduced their scores exactly from the frozen parameters. It rechecked the selected blocks, the amount of change, all 270 mean and median summaries and their resampled intervals, and all 11 archived validation fields. A separately differentiated readout differed from the fields by at most 5.06 × 10⁻⁸ in native attribution units. The original prediction always remained unchanged.

To reproduce with the verified, authorized private P1 study directory and pinned environment, run the following from the repository root.

```sh
umask 077
python -B -Werror::RuntimeWarning -m cortex.study.intervention_study "$STUDY"
python -B -Werror::RuntimeWarning -m cortex.study.intervention_check "$STUDY"
```

Keep the resulting directory private. It contains case-level effects, block locations and identity checks. The synthetic tests need no scans or model weights. The live application also requires a visible map after projection back to scan space. This study evaluated the model grid.
