# WHV-L9 · what happens when the case mix changes?

**Planning exercise fixed on 29 December 2026 UTC.** We specified this illustration after [intake and coverage](center-coverage.md), while L1 fitting was underway and before the P1 results for these two groups. Earlier pilot scores and failure counts are known. The question concerns the existing research application. No new model, threshold, clinical dataset, clinical validation or use in care is involved.

## Three possible outputs

Take the [unchanged P1 E model](model-card.md) at its original cutoff. Use only the full Bogotá and Santiago development groups, separately, from the independently recounted [L1 comparison](center-verification.md). Exclude Besga, the source of the fit. Include all 249 planned records across these two groups. Ignore the age-restricted analysis, alternative cutoffs and other models. Stop on disagreement with the locked group counts, number of technical failures per class or model cutoff.

For each of the two source labels, count a call favoring AD, a call favoring the control group and **no call**. A failure remains an error for the original complete-process performance criterion. It produces neither an AD nor a control call. The [three-outcome approach](https://www.bmj.com/content/345/bmj.e6717) and [STARD guidance on indeterminate and missing results](https://www.bmj.com/content/351/bmj.h5527) motivate the separate accounting.

## Hypothetical workloads

Reweight each group to three **arbitrary** AD fractions, 5%, 20% and 50%, among 1,000 attempts with only these two source labels. Multiply the AD row proportions by the number assumed to carry the AD label, and the control row proportions by the remaining number. Keep fractional counts until display. Report all six cells, total correct, incorrect calls and no calls. Also report the share with the corresponding label among AD calls and among control calls. An empty call category has an undefined predictive value. Never count an unavailable result as a negative call.

For example, if no control has an AD call, all observed AD calls may correspond to AD. A zero count in a small control sample does not rule out errors. For all twelve conditional cell probabilities, calculate two-sided [exact binomial limits](https://doi.org/10.1093/biomet/26.4.404) with individual error probability 0.05/12 and intersect each with the bounds implied by the other two probabilities in its row summing to one minus that probability. Combine lower and upper ends monotonically for counts. For a predictive fraction, pair the lower matching count with the upper mismatching count at the lower end and reverse at the upper end. Restrict this calculation to defined fractions.

The union bound gives simultaneous coverage of at least 95% for these functions **if** the within-class samples are independent draws of people from fixed populations, a fixed classifier and the conditional probabilities apply. No independence between cells or scenarios is required. Report conservative bounds, without significance tests. Check the exact endpoints independently by inversion of binomial tails. Verify the six-cell identity and the predictive fractions against rational arithmetic.

## Limits

These scenarios impose unchanged probabilities within each source label. Differences in severity, age, referral, acquisition, rejection, clinical alternatives and center mix could change the conditional rates themselves. [Empirical evidence on such variation](https://pmc.ncbi.nlm.nih.gov/articles/PMC3735771/) cautions against transferring them. There is no assumed clinical prevalence, utility threshold, treatment or action. The illustration omits MCI and all alternative causes, provides no personalized risks and cannot predict real-world workload. Application users cannot enter patient information here.

The two source populations were selected for development. Reference labels are unadjudicated and duplicated data had to be quarantined. Confidence limits are conditional illustrations. They do not cover unknown dependence, sampling bias, reference error, case-mix shift, missing groups or model selection. Do not choose a threshold or a deployment site with these results.

## Reproducing the calculation

After the main L1 summary and its audit, run `python -m cortex.study.case_mix PRIVATE_ROOT` from the checkout with the study environment. The [calculator](../../cortex/study/case_mix.py) uses the study lock and count tables, without accessing any scans or running a classifier. It requires the same P1 cutoff, source hashes and recheck as the clinical analysis. A repeat must match the private file `center-training/results/case-mix.json`. All vectors are ordered lower bound, central estimate, upper bound. Only predictive fractions are on a zero-to-one scale. An unavailable fraction is stored as null. Run [artificial cases](../../tests/whole_volume/test_case_mix.py) to check empty outputs, perfect apparent results, drift and conservative limits.
