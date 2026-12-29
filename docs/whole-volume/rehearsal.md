# A rehearsal for the proposed hospital comparison

**Entirely synthetic.** This is a software test. It contains no MRI, model inference, delivered dataset or estimate of this project's performance. It cannot validate an institution or authorize a real study. The exercise has no path for reading user data, changing a trained model or releasing a study.

## What a pooled analysis can miss

Consider two fictional hospitals of very different sizes. Both have equal numbers from each diagnostic group. A and B are invented outputs standing in for nine axial positions and the full axial stack, respectively. Labels and score patterns are chosen to make the direction reverse.

| Invented comparison | Eligible binary records | A balanced accuracy | B balanced accuracy | B minus A |
|---|---:|---:|---:|---:|
| Larger hospital | 200 | 70.0% | 90.0% | +20 points |
| Smaller hospital | 40 | 90.0% | 50.0% | −40 points |
| Pooled participants | 240 | 73.3% | 83.3% | +10 points |
| Hospitals weighted equally | 240 | 80.0% | 70.0% | −10 points |

A second trap arises because B returns a score for only 24 of 40 eligible records at the smaller hospital. It gets 20 right. Counting only the returned scores makes this look like 83.3% correct, while the [protocol](protocol.md) uses 20 of 40. Unusable scans count against the primary result. Failures, abstentions and wrong-class predictions remain separate in the table.

## What the program checks

Run `python -m cortex.study.rehearsal` with no arguments. The [generator](../../cortex/study/rehearsal.py) constructs a simulated roster and placeholder review digests in memory. The fixed comparison here is a prospective design check. The existing [Round 3 evaluation](../../research/dementia_round3/statistics.py) retains its original purpose and execution controls.

1. Use two fictional development institutions for a reserved calibration partition and two different institutions for evaluation. Process repeated series and dates with the [custodian preflight](data-eligibility.md). Link exactly one result per eligible person, matching site, institution, role, source and selected series. Reject missing or additional results, duplicate people and clinical fields in model outputs.
2. Apply the existing [logistic calibration](../../research/dementia_round3/calibration.py) to each arm on the reserved simulated records. Retain failures in the operating-point denominator. Reject a failed, non-increasing or infeasible calibration. Use the resulting fixed coefficients and thresholds for both analysis windows.
3. Estimate the paired difference within site and diagnosis. Retain each hospital with the same weight and use 10,000 paired resamples conditional on those sites. Compare with a separate sampling of individual records in the test suite. Repeat the exercise on the same index visits within 90 days, without selecting a replacement scan. A missing site or diagnosis stratum makes the comparison unavailable. The flag for fewer than ten members in a stratum is an illustrative warning only.
4. Include confusion counts, failures, abstentions, coverage and exact binomial intervals. On accepted scores, report midrank ROC area, average precision at distinct thresholds, Brier score, calibration mean error, the intercept with unit slope, free intercept and slope, and five equal-width bins with exact intervals. Clip only for log odds. Mark free coefficients unavailable for constant scores, separation, one class or numerical failure. The coefficients in these tables are descriptive. Never use evaluation data to update predictions.
5. Tabulate age group, sex, education, source group, scanner, field strength, protocol and quality within each site. Preserve missing values separately. The categories are fictional and carry no cross-site meaning. No demographic comparison in this exercise establishes fairness.
6. Keep all 12 simulated MCI records out of the binary evaluation. Summarize score distributions, coverage, paired changes, above-cutoff fractions among scored records and availability of a fictional fixed-AD map statistic. These records do not have binary accuracy or conversion outcomes.

For the [metric tests](../../tests/whole_volume/test_validation_metrics.py), 2,187 tied score configurations were compared with literal rankings and precision calculations. The [end-to-end tests](../../tests/whole_volume/test_rehearsal.py) also check incorrect joins, leakage, denominator changes and reuse of calibration in a narrower assessment window. The command prints synthetic aggregate checks only.

## What remains before a real comparison

An independent custodian must verify rights, review documents, cross-source linkage, diagnostic criteria and imaging suitability. Finalize the endpoint, subgroup definitions, failure rules, disclosure review, power and multiplicity plan before the study is locked. A real analysis must connect to the approved registry and frozen outputs under the existing release controls. Review any derived tables, including small cells and reconstructible counts, inside the permitted environment. See [Riley et al. on external validation](https://doi.org/10.1136/bmj-2023-074820) and [STARD-AI](https://doi.org/10.1038/s41591-025-03953-8).
