# WHV-L14 · How much do missing records and resampling affect the same ranking?

**Exploratory addition, 29 December 2026 UTC.** We have already reviewed the [center results](center-results.md), the [effect of missing records](ambiguity-results.md), other development analyses and the signs of the endpoints below. We added this check to avoid interpreting a range for one observed dataset as evidence of precision. It is a retrospective analysis of frozen outputs. It cannot serve as another replication or change an eligibility rule, threshold, method or result in an earlier study.

## Keep the two questions distinct

1. For these particular records, could any order of the missing scores reverse the ranking? Use the sharp endpoints in [L1Q](center-availability.md). Retain its exclusion of any constraints on the relationship between the two models’ missing scores.
2. How much would each endpoint vary if records in the original sample appeared with different frequencies? Resample **records** independently within each contributing source and diagnosis. Carry the same selected record, its score or failure and the other models’ results together. Run separately for all planned records and for those passing intake. No record from any other analysis can enter. This exercise cannot resolve possible shared identities or institutions.

Use the five L1Q differences, in order B minus A, E minus B, V minus E, V minus R and V minus J. The axial comparison B minus A is the original coverage question. E minus B changes input features and architecture. All contrasts use raw scores, half weight for ties and equal weight for the three within-source differences. A clinical cutoff is unnecessary for ranking. Keep the respective group and class sizes fixed. For each denominator and group regenerate the 10,000 paired draws from [the original method](../../cortex/study/center_statistics.py), seeds 85791 to 85793 in Besga, Bogotá and Santiago order. The planned denominator must reproduce L1's observed-pair interval to numerical precision. Rebuild every L1Q point endpoint for both runs and both denominators.

[Zeng, Adams and Bodenham](https://arxiv.org/abs/2403.15327) discuss rank bounds under arbitrary missingness. [DeLong and colleagues](https://pubmed.ncbi.nlm.nih.gov/3203132/) explain why a comparison of ROC areas on the same people must preserve pairing. The following check derives its variance directly from sampling with replacement. We use neither paper's hypothesis test.

## Scores and endpoints

Let H be a table with one row per AD record and one column per control. If both were scored, enter the difference in win credits for the two models on that pair. The programs share a common missingness pattern. For each unavailable pair enter −1 for the lower endpoint and +1 for the upper endpoint. For a single model the best ordering assigns unobserved AD scores above all measured scores and unobserved control scores below all measured scores. The opposite assignments attain the worst ordering. This proves the two endpoint means can each be attained. For the difference we allow the models opposite assignments.

Reweight the table mean by the row and column multiplicities for each draw. For comparison also compute the mean using available pairs alone, leaving it undefined for a draw with no available pair. The endpoint calculations remain defined even without observed pairs. Average each result across groups with equal weights, then take the 2.5th and 97.5th percentiles **separately for each quantity** using linear interpolation. Retain the number of available draws. Do not drop an entire source for a missing conditional rank. Keep fractions internally on a scale of −1 to 1.

A positive value of the lower endpoint in a draw means that all completions of that draw give a positive difference. A negative upper endpoint forces the reverse direction. Count both events and the draws that permit zero or either direction. Here a bracket containing zero can span a gap between attainable ranks. Use exact integer numerators to decide the sign. The frequencies are properties of resampling this dataset. They are not probabilities that one model is better, p-values, clinical success criteria or confidence levels for a population parameter.

## Independent check on resampling variation

For either endpoint subtract the overall mean of H from each row mean to obtain r. Define c analogously from column means. Let D be the remaining interaction after removing the mean and these two centered effects from H. It has zero row and column means. For m AD records and n controls the variance over all independent, equal-probability, within-class resamples of size m and n is

~~~text
mean(r²) / m  +  mean(c²) / n  +  mean(D²) / (m n).
~~~

The resampled row and column means are independent. Their centered effects are uncorrelated with the interaction by conditioning on either index. Two interaction terms at different resampled positions have covariance zero even if they share a row or column position, since conditioning on the shared index leaves a zero conditional mean. The m n identical-position products supply the final term. All means in the formula use the empirical denominators, without a degrees-of-freedom correction. Sum the three group variances and divide by nine for the equal-weight mean.

Calculate these conditional standard deviations and compare with those from the 10,000 draws. Independently reconstruct the exact variance by counting the second moments of two terms with coincident or distinct sampling positions. Check small matrices including tied values by exhaustive enumeration. Rebuild the endpoint distribution using explicit extreme score placements, ordered ranks and a separate calculation of the percentile interpolation. Require agreement of every aggregate, draw count and integer sign count. Preserve small Monte Carlo discrepancies between exact and sampled standard deviations. They are different quantities.

## Limits

The endpoint ranges measure the effect of arbitrary missing scores at fixed observed values. The percentile intervals describe sampling variability of each endpoint under this resampling scheme. They are **not** simultaneous confidence limits on all latent performance differences. The classifier, training records, sites, imaging process, access patterns and diagnosis labels are conditioned on. Uncertainty in those components, repeated analyses, source dependence and dataset selection are outside the calculation. An unreadable or duplicated scan may have no meaningful hypothetical score. No patient-level ranks, identifiers, matrices or individual outputs are to be published.

## Reproduction

Use the private study root with both L1 receipts, the locked report, the independent audit and the L1Q summary. The two commands require the identical pair of frozen executions used in this work. No image needs a new inference run.

~~~sh
umask 077
python -Werror::RuntimeWarning -m cortex.study.rank_endpoint_report "$STUDY"
python -Werror::RuntimeWarning -m cortex.study.rank_endpoint_audit "$STUDY"
~~~

The first calculation uses [row and column multiplicities](../../cortex/study/rank_resampling.py). The [second](../../cortex/study/rank_endpoint_audit.py) reconstructs the raw ensemble scores, orders cases relative to sorted controls and computes second moments by separating shared sampling positions. Both use the same frozen inputs and the same NumPy random number generator. This is numerical verification within one team. It cannot provide independent clinical replication.

[Tests with small examples](../../tests/whole_volume/test_rank_resampling.py) include an exact check of all 625 two-by-two tables of twice-credit differences. The [artificial 281-record rehearsal](../../tests/whole_volume/rank_rehearsal.py) ran all comparisons on 10,000 draws per denominator, including the earlier conditional ranking estimates. It reproduced 150 interval summaries, 100 exact variance checks and 50 tables of sign counts. No clinical performance follows from these artificial examples.
