# WHV-U2 · Recalibrating the actual research model

**Result, 29 December 2026 UTC.** None of the eleven reused validation decisions changed when omitting any one or two of the 32 calibration records. This includes two validation errors. The result says that changing this particular part of the calculation could not correct either error. It provides no assurance about a new scan.

## Which cutoff changed?

We kept the final E ensemble, raw out-of-fold calibration predictions and the eleven validation logits fixed. We recalculated the coefficients and cutoff after each omission. The [method](cutoff-band.md) was recorded before running this analysis, after seeing the separate [U1 results](threshold-results.md). Participants omitted from recalibration could still contribute to model fitting.

| Records omitted | Recalibrations | Decisions checked | Changes toward AD | Changes toward CN | Within 0.000001 of cutoff |
|---|---:|---:|---:|---:|---:|
| One | 32 | 352 | 0 | 0 | 0 |
| Two | 496 | 5,456 | 0 | 0 | 0 |

All 528 recalibrations converged. The estimates are dependent, with eleven distinct inputs. There were no exact ties. Original decisions, raw-score comparisons, the minimum omission size permitting a change, and the combinatorial counts all agreed. An additional direct count of the empirical sensitivity constraint independently reproduced the fitted cutoff bounds and both numbers of decision changes.

For this particular split, at least 90% empirical sensitivity puts the original cutoff at the third lowest of 21 positive calibration scores. The lowest possible cutoff after two omissions is the second lowest original score. The highest is the fourth lowest. Both the model and the calibration sample size differed from U1. That experiment used 24 inner records per fold. Removing one affected four of 32 nested decisions. Neither result generalizes to the other design.

## Exact replay and numerical sensitivity

The first execution used two CPU threads and stopped at an exact-equality check against the original four-thread validation run. It produced no deletion estimate. Restoring the original thread count reproduced every calibration and validation logit and every original decision. We retained exact equality as a requirement and kept the failure in the record. A separate local diagnostic repeated the predictions at different thread counts. No fitted weight or cutoff changed.

| CPU threads | Changed member logits / 33 | Largest logit difference | Changed scores / 11 | Largest score difference | Changed classes |
|---|---:|---:|---:|---:|---:|
| 4 | 0 | 0 | 0 | 0 | 0 |
| 2 | 15 | 0.000002623 | 4 | 0.000000299 | 0 |
| 1 | 18 | 0.000002623 | 4 | 0.000000299 | 0 |
| 6 | 9 | 0.000002385 | 3 | 0.000000239 | 0 |
| 4, repeated | 0 | 0 | 0 | 0 | 0 |

Differences are absolute, relative to the original data. Nonzero maxima are rounded up to nine decimal places. The check requiring both differences at most 0.000001 failed at one, two and six threads. These settings are unsuitable for exact replication even though all calls and omission findings agreed. The original out-of-fold batches reproduced exactly in all five runs. See the [diagnostic script](../../cortex/study/cutoff_threads.py). The [previous boundary failure](precision.md) involved a training score and remains a separate limitation.

## In the research app

With a verified local descriptor, the app compares the mean member logit with the fitted limits. At a possible numerical boundary it withholds the sensitivity judgment. It marks the smallest tested number of omissions under which the class can change. It leaves the decision and maps untouched. Without verified bounds it omits the check. Member omission in the same panel uses a different calculation that holds the cutoff fixed.

No individual prediction, source record, bound or network is supplied here. See the [recalibration audit](../../cortex/study/cutoff_band.py), [application logic](../../cortex/cutoff.py) and [synthetic checks](../../tests/whole_volume/test_cutoff_band.py).
