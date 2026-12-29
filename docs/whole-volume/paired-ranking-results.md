# What changes when the same model scores both people?

**Exploratory development results, 29 December 2026 UTC.** In 231 comparisons, averaging all 64 axial positions ranked the person with Alzheimer’s dementia (AD) higher 147 times, compared with 169 for the nine-position model. The difference was −9.5 percentage points. The middle 95% of participant resamples ranged from −33.3 to +15.2 points. The result varied in direction across individual seeds.

Among the 48 comparisons matched on age within five years and on recorded gender code, a 3D model and a simpler tissue regression agreed on the order in every pair. The nine-position model had the same mean concordance but disagreed with them 14 times. All findings concern the same 32 training participants. Different pairings do not supply new people.

A strict numerical check stopped on a disagreement in the age-only comparator. An exact calculation confirmed the original tie. The [verification details](#verification) cover both checks. No score was replaced.

## Holding out a case and a control together

In [P3](paired-ranking.md) we trained on 20 AD cases and 10 controls, then compared the two omitted people with the same fitted model. We did this for all 231 case–control pairs. We averaged the raw neural logits from three fits before ranking. A tie counts for half. Each of the six logistic controls was refitted on every training subset. No threshold, calibration or historical validation participant entered this experiment.

The table gives concordance in percent. Brackets show the 2.5th and 97.5th percentiles from 10,000 resamples of participants within diagnosis, crossing case and control multiplicities. Omit one gives the range after removing all comparisons involving each person in turn. Neither calculation refits the estimators. Models share much of their training data. The ranges understate some sources of uncertainty.

The last three columns come from the original four-fold evaluation. Of 231 pairs, 57 shared a held-out fold and 174 involved different folds. Their scores came from different fits in the latter subset. Changes also reflect training size, composition and the method of combining scores. These are separate comparisons of rankings, with no change to the [balanced accuracy results](pooling-results.md).

| Model | AD higher | Tied | Control higher | Pairs scored together | Omit one | Four-fold pooled | Within fold | Across folds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Nine positions (A) | 169 | 0 | 62 | 73.2 [52.4 to 90.9] | 70.5 to 78.6 | 56.3% | 68.4% | 52.3% |
| All 64 positions (B) | 147 | 0 | 84 | 63.6 [41.6 to 84.4] | 60.0 to 69.0 | 47.2% | 61.4% | 42.5% |
| Eight fractions | 183 | 0 | 48 | 79.2 [59.7 to 94.8] | 77.6 to 84.8 | 75.3% | 82.5% | 73.0% |
| Age | 90 | 21 | 120 | 43.5 [22.3 to 66.5] | 38.6 to 47.9 | 37.0% | 46.5% | 33.9% |
| Age and code | 44 | 11 | 176 | 21.4 [10.2 to 33.8] | 19.0 to 23.6 | 34.2% | 36.8% | 33.3% |
| Mask | 111 | 0 | 120 | 48.1 [25.1 to 71.4] | 43.3 to 52.9 | 45.9% | 38.6% | 48.3% |
| Background | 148 | 0 | 83 | 64.1 [43.3 to 83.5] | 61.0 to 69.0 | 63.6% | 64.9% | 63.2% |
| Acquisition | 137 | 0 | 94 | 59.3 [36.8 to 80.5] | 55.7 to 64.8 | 45.9% | 56.1% | 42.5% |

The all-position model B earned more credit than A in 30 comparisons, less in 52 and equal credit in 149. The B minus A difference was **-9.5 percentage points** [-33.3 to 15.2]. With one person omitted the difference ranged from -16.7 to -4.3 points.

| Model or contrast | Seed 101 | Seed 307 | Seed 809 | Pairs with seed disagreement |
| --- | ---: | ---: | ---: | ---: |
| A | 71.0 | 50.6 | 69.3 | 100 |
| B | 63.6 | 62.3 | 63.2 | 18 |
| B minus A | -7.4 | 11.7 | -6.1 | — |

Individual seed entries are percentages for A and B and percentage points for their difference. Disagreement means that the three individual fits did not all give the same rank or tie. Averages of individual seed concordances can differ from the concordance of the ensemble.

## Restricting age and recorded code

[P4](matched-ranking.md) compares people with the same source gender code and a specified maximum age difference. We do not know how the numeric codes were labeled. The widest set has 48 eligible pairs from 20 people with AD and 10 controls. A person with more matches contributes more comparisons. The three analyses below use the original five-year, two-year and exact-age limits.

The 3D network E uses the full scan and eight tissue fractions. The eight-fraction comparator is a logistic regression refitted separately. E regional and E spatial give the corresponding terms of the already fitted ensemble, with the other term removed only for scoring. All contrast values subtract the second quantity on the same comparisons. Data in these tables are concordance percentages for models and percentage points for contrasts.

### Repeated participants

Brackets give participant-resampling percentiles as in P3. In P4 a draw can have no eligible comparisons. The five-year, two-year and exact-age analyses respectively omitted 0, 2 and 48 of the 10,000 draws. Within each resample we divided by the number of eligible pairs including repeats.

| Model or paired contrast | Within five years | Within two years | Same age |
| --- | ---: | ---: | ---: |
| Full 3D (E) | 77.1 [51.1 to 100.0] | 76.9 [42.9 to 100.0] | 72.7 [23.1 to 100.0] |
| E regional term | 77.1 [51.1 to 100.0] | 76.9 [42.9 to 100.0] | 72.7 [23.1 to 100.0] |
| E spatial term | 47.9 [18.2 to 79.1] | 42.3 [4.8 to 84.2] | 27.3 [0.0 to 80.0] |
| Nine positions (A) | 77.1 [51.1 to 95.6] | 80.8 [46.2 to 100.0] | 81.8 [25.0 to 100.0] |
| All 64 positions (B) | 64.6 [34.1 to 90.9] | 65.4 [26.3 to 95.0] | 54.5 [0.0 to 100.0] |
| Eight fractions | 77.1 [51.1 to 100.0] | 76.9 [42.9 to 100.0] | 72.7 [23.1 to 100.0] |
| Age | 46.9 [25.0 to 68.8] | 51.9 [25.0 to 77.7] | 50.0 [50.0 to 50.0] |
| Age and code | 46.9 [25.0 to 68.8] | 51.9 [25.0 to 77.7] | 50.0 [50.0 to 50.0] |
| Mask | 37.5 [10.7 to 70.0] | 34.6 [3.1 to 73.9] | 27.3 [0.0 to 85.7] |
| Background | 52.1 [23.8 to 82.0] | 53.8 [16.1 to 91.7] | 45.5 [0.0 to 100.0] |
| Acquisition | 58.3 [28.8 to 85.3] | 53.8 [14.8 to 88.2] | 36.4 [0.0 to 90.9] |
| E less eight fractions | 0.0 [0.0 to 0.0] | 0.0 [0.0 to 0.0] | 0.0 [0.0 to 0.0] |
| E less regional term | 0.0 [0.0 to 0.0] | 0.0 [0.0 to 0.0] | 0.0 [0.0 to 0.0] |
| B less A | -12.5 [-52.3 to 26.5] | -15.4 [-68.0 to 35.7] | -27.3 [-100.0 to 66.7] |
| E less A | 0.0 [-29.8 to 31.5] | -3.8 [-42.9 to 30.8] | -9.1 [-66.7 to 44.4] |
| E less B | 12.5 [-28.8 to 54.2] | 11.5 [-35.3 to 61.9] | 18.2 [-41.8 to 80.0] |

### Equal means, different decisions about the order

Four methods ranked the case higher in the same number of pairs. At the five-year limit, none of the 48 comparisons tied in any of the six methods below. We added an [agreement check](../../cortex/study/ranking_agreement.py) after observing the equal means. It reconstructs the 48 comparisons from their original held-out models and verifies each mean. The disagreement count compares which member of a pair ranked higher. It does not compare diagnostic calls at a cutoff.

| Model | Case higher | Control higher | Different ordering from E |
| --- | ---: | ---: | ---: |
| Full 3D model (E) | 37 | 11 | 0 |
| Regional term of E | 37 | 11 | 0 |
| Separate tissue regression | 37 | 11 | 0 |
| Spatial term of E | 23 | 25 | 26 |
| Nine positions (A) | 37 | 11 | 14 |
| All positions (B) | 31 | 17 | 24 |

E, its regional term and the tissue regression agreed on every pair. By contrast, E and A had the same concordance while disagreeing on 14 pairs. This explains why their mean difference was zero with a wide resampling range. Complete agreement here cannot establish equivalence in another sample. To repeat the agreement check on the same verified restricted inputs, run `python -Werror::RuntimeWarning -m cortex.study.ranking_agreement "$STUDY"` after the age-only check.

### One use per person

For each age limit we considered every assignment that paired the largest possible number of people without reuse. Among these we also considered all assignments that minimized the sum of absolute age differences. Each entry is the mean over assignments followed by the **smallest and largest attainable values**. These ranges describe the choice of matches. They carry no sampling confidence level. Each contrast was calculated on the same pairs for both models before finding its limits.

| Age limit | Eligible pairs | Maximum pairs | All largest | Closest | Minimum total gap in years |
| --- | ---: | ---: | ---: | ---: | ---: |
| 5 | 48 | 10 | 237,600 | 24 | 9 |
| 2 | 26 | 9 | 480 | 8 | 2 |
| 0 | 11 | 7 | 8 | 8 | 0 |

#### All largest assignments

| Model or paired contrast | Within five years | Within two years | Same age |
| --- | ---: | ---: | ---: |
| Full 3D (E) | 83.0 [70.0 to 100.0] | 85.0 [77.8 to 100.0] | 78.6 [71.4 to 85.7] |
| E regional term | 83.0 [70.0 to 100.0] | 85.0 [77.8 to 100.0] | 78.6 [71.4 to 85.7] |
| E spatial term | 51.3 [30.0 to 80.0] | 44.4 [33.3 to 55.6] | 28.6 [14.3 to 42.9] |
| Nine positions (A) | 69.1 [40.0 to 90.0] | 88.9 [77.8 to 100.0] | 85.7 [85.7 to 85.7] |
| All 64 positions (B) | 64.1 [40.0 to 90.0] | 59.4 [44.4 to 77.8] | 57.1 [57.1 to 57.1] |
| Eight fractions | 83.0 [70.0 to 100.0] | 85.0 [77.8 to 100.0] | 78.6 [71.4 to 85.7] |
| Age | 44.8 [15.0 to 80.0] | 47.2 [33.3 to 61.1] | 50.0 [50.0 to 50.0] |
| Age and code | 44.8 [15.0 to 80.0] | 47.2 [33.3 to 61.1] | 50.0 [50.0 to 50.0] |
| Mask | 38.8 [20.0 to 60.0] | 38.3 [22.2 to 55.6] | 35.7 [28.6 to 42.9] |
| Background | 58.4 [40.0 to 90.0] | 60.6 [44.4 to 77.8] | 50.0 [42.9 to 57.1] |
| Acquisition | 51.5 [30.0 to 70.0] | 43.3 [33.3 to 55.6] | 35.7 [28.6 to 42.9] |
| E less eight fractions | 0.0 [0.0 to 0.0] | 0.0 [0.0 to 0.0] | 0.0 [0.0 to 0.0] |
| E less regional term | 0.0 [0.0 to 0.0] | 0.0 [0.0 to 0.0] | 0.0 [0.0 to 0.0] |
| B less A | -4.9 [-40.0 to 50.0] | -29.4 [-55.6 to 0.0] | -28.6 [-28.6 to -28.6] |
| E less A | 14.0 [-10.0 to 50.0] | -3.9 [-22.2 to 22.2] | -7.1 [-14.3 to 0.0] |
| E less B | 18.9 [-20.0 to 60.0] | 25.6 [0.0 to 55.6] | 21.4 [14.3 to 28.6] |

#### Closest among the largest

| Model or paired contrast | Within five years | Within two years | Same age |
| --- | ---: | ---: | ---: |
| Full 3D (E) | 80.0 [80.0 to 80.0] | 77.8 [77.8 to 77.8] | 78.6 [71.4 to 85.7] |
| E regional term | 80.0 [80.0 to 80.0] | 77.8 [77.8 to 77.8] | 78.6 [71.4 to 85.7] |
| E spatial term | 45.0 [40.0 to 50.0] | 38.9 [33.3 to 44.4] | 28.6 [14.3 to 42.9] |
| Nine positions (A) | 63.3 [60.0 to 70.0] | 77.8 [77.8 to 77.8] | 85.7 [85.7 to 85.7] |
| All 64 positions (B) | 51.7 [40.0 to 60.0] | 50.0 [44.4 to 55.6] | 57.1 [57.1 to 57.1] |
| Eight fractions | 80.0 [80.0 to 80.0] | 77.8 [77.8 to 77.8] | 78.6 [71.4 to 85.7] |
| Age | 35.0 [35.0 to 35.0] | 38.9 [38.9 to 38.9] | 50.0 [50.0 to 50.0] |
| Age and code | 35.0 [35.0 to 35.0] | 38.9 [38.9 to 38.9] | 50.0 [50.0 to 50.0] |
| Mask | 30.0 [30.0 to 30.0] | 33.3 [33.3 to 33.3] | 35.7 [28.6 to 42.9] |
| Background | 50.0 [50.0 to 50.0] | 55.6 [55.6 to 55.6] | 50.0 [42.9 to 57.1] |
| Acquisition | 45.0 [40.0 to 50.0] | 38.9 [33.3 to 44.4] | 35.7 [28.6 to 42.9] |
| E less eight fractions | 0.0 [0.0 to 0.0] | 0.0 [0.0 to 0.0] | 0.0 [0.0 to 0.0] |
| E less regional term | 0.0 [0.0 to 0.0] | 0.0 [0.0 to 0.0] | 0.0 [0.0 to 0.0] |
| B less A | -11.7 [-20.0 to 0.0] | -27.8 [-33.3 to -22.2] | -28.6 [-28.6 to -28.6] |
| E less A | 16.7 [10.0 to 20.0] | 0.0 [0.0 to 0.0] | -7.1 [-14.3 to 0.0] |
| E less B | 28.3 [20.0 to 40.0] | 27.8 [22.2 to 33.3] | 21.4 [14.3 to 28.6] |

Because the two exact-age assignment sets coincide, their entries repeat. Age-only and age-plus-code scores tied for every exact match. Changing the age limit changes which people can contribute. Small numbers and residual differences limit interpretation even when all assignments agree.

## Verification

All 1,386 axial and 144 additional 3D checkpoints reproduced both omitted scores exactly on CPU. The [follow-up calculation](age-rank-certificate.md) used the [original verification routines](ranking-verification.md) to rebuild the assignments from omissions, confirm all summaries and recompute the 3D terms in double precision. The largest absolute discrepancy for a reconstructed logit was 2.16e-06. Direct enumeration and dynamic programming agreed on every assignment count, mean and bound.

During a new evaluation of the original control routines, 462 of 1,386 fits emitted matrix multiplication warnings. The counts of emitted warnings were divide by zero (16,218), invalid value (16,218), overflow (16,218). We repeated the controls with explicit summation and with a separate Newton solver. For the two checks the largest absolute logit differences divided by the greater of one and the absolute original logit were 3.68e-10 and 7.89e-06. The explicit calculation agreed on every rank. The warning counts describe one verification run on this machine. The calculation cannot rule out every software or design error.

The original strict check **failed**. In one age-only comparison the Newton solver returned a gap of 2.22e-16 instead of an exact tie. Its ordering agreed in the other 1,385 comparisons. The ages in that training split had exactly equal class means, so the mathematically correct slope is zero. The [separate post hoc check](age-rank-certificate.md) reproduced the disagreement and confirmed all 231 original age-only votes by integer arithmetic. The original age-only concordance was 43.506%, compared with 43.290% for the raw Newton calculation. All tables use the original age-only result. The disagreement concerns a comparison excluded by the matching criteria. It does not change any model vote in the principal contrasts.

No scan, pair membership, individual logit, participant-level variable or fitted parameter accompanies these aggregate tables. The original 32 training participants supplied all observations. The paired evaluations do not authorize a change in the application or establish clinical performance.
