# Can a different cutoff fix the misses?

> **Provisional results · 31 December 2026.** A [subsequent check](release-findings.md) found the same image under conflicting diagnoses in the source release. This report retains the original development assignments. The [revised analysis](reconciled-evaluation.md) excludes disputed images.

**Exploratory development evidence · 29 December 2026 UTC.** Three secondary analyses of the [three-group study](center-results.md) ask how the cutoff, the proportion of AD in the sample and the choice of matched controls affect the results. Every analysis uses the same development records. No cutoff or model in Cortex has changed.

## WHV-L4 · Limits of changing a cutoff

The installed Cortex model, P1, was fitted on the original Besga development training group. It was assessed here on Bogotá and Santiago. Of 129 AD records, 78 were flagged, 34 were missed and 17 received no score. Of 120 controls, 99 were cleared, 15 were flagged and six received no score.

Our [cutoff analysis](operating-limits.md) asks how high the **lowest** of the two sensitivities and two specificities can go on these fixed scores. Each missing result counts against the corresponding rate. For a single group take the lower of its two rates. The following values are percentages.

| Group | Original cutoff | Best shared cutoff | Separate cutoffs | Coverage ceiling |
| --- | ---: | ---: | ---: | ---: |
| Bogotá | 54.5 | 73.3 | 73.3 | 100.0 |
| Santiago | 61.7 | 71.0 | 71.0 | 84.1 |
| Both groups | 54.5 | 71.0 | 71.0 | 84.1 |

Even with hindsight, these scores could reach at most 71.0% for the weakest rate across both groups. Allowing different cutoffs did not raise that ceiling. Even a perfect ordering of the available scans could reach at most 84.1% because 17 of 107 AD records in Santiago lacked an output. A goal of 85% for both classes in each group was impossible under this workflow. These are sample limits calculated using the outcomes. They offer no estimate of the benefit of changing a cutoff on new patients.

## WHV-L9 · Hypothetical referrals

The [case mix exercise](case-mix.md) keeps the original cutoff. Imagine 1,000 attempted examinations. Suppose the AD fraction were 5%, 20% or 50% and every other person belonged to the cognitively normal group. We applied each source’s observed rates separately. The fractions are hypothetical. Counts are expected numbers and can differ from 1,000 after rounding.

| Source | AD labels | AD flagged | AD missed | Controls cleared | False alarms | No output | AD among flags (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Bogotá | 50 | 27.3 | 22.7 | 760.0 | 190.0 | 0.0 | 12.6 (3.0 to 40.2) |
| Bogotá | 200 | 109.1 | 90.9 | 640.0 | 160.0 | 0.0 | 40.5 (12.7 to 76.2) |
| Bogotá | 500 | 272.7 | 227.3 | 400.0 | 100.0 | 0.0 | 73.2 (36.8 to 92.7) |
| Santiago | 50 | 30.8 | 11.2 | 798.0 | 76.0 | 83.9 | 28.9 (10.6 to 69.1) |
| Santiago | 200 | 123.4 | 44.9 | 672.0 | 64.0 | 95.8 | 65.8 (36.0 to 91.4) |
| Santiago | 500 | 308.4 | 112.1 | 420.0 | 40.0 | 119.4 | 88.5 (69.3 to 97.7) |

The missed and false alarm columns require a decision. The no-output column includes both labels. Parentheses give limits from simultaneous 95% bounds on twelve underlying class-specific rates using exact binomial limits with a Bonferroni adjustment. The calculation presumes independent records within each class, a fixed number in each class and unchanged operating characteristics. It omits changes in other diagnoses, scanner mix, assessment and referral. Predictive fractions among flagged records do not provide a personal risk.

## WHV-L10 · What if the paired participants change?

We [matched AD and control records](matched-demographics.md) within each group by recorded sex and age within three years. In Santiago we also repeated the analysis requiring the same manufacturer and magnetic field. We used each record at most once per design. First maximize the number of pairs, then minimize their total age gap. We calculated the minimum and maximum performance over all tied solutions, including the paired difference on a common set of pairs. Two independent algorithms agreed on all 108 ranges.

In each pair an AD score above its control earns one point. Ties earn half. A missing score earns zero in a planned pair. We repeated matching after excluding failed scans, which can change the participants. Columns after the age gap give numbers per 100 pairs. P1 is the unchanged application model. Models A, B and E use the three-group training design. A uses nine positions, B uses every axial position and E is the full 3D model with estimated anatomy.

| Pair set | Pairs | Gap (years) | Both scored | P1 | E | B minus A | E minus B |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Bogotá, planned or usable | 19 | 16 | 100.0 | 63.2 to 89.5 | 63.2 to 89.5 | −10.5 to 10.5 | −26.3 to 15.8 |
| Santiago, planned | 75 | 102 | 72.0 to 81.3 | 49.3 to 80.0 | 52.0 to 80.0 | −42.7 to 21.3 | −12.0 to 58.7 |
| Santiago, usable | 64 | 88 | 100.0 | 76.6 to 98.4 | 76.6 to 98.4 | −42.2 to 14.1 | 0.0 to 62.5 |
| Santiago, scanner, planned | 60 | 64 | 70.0 to 75.0 | 55.0 to 71.7 | 56.7 to 70.0 | −31.7 to 3.3 | 5.0 to 41.7 |
| Santiago, scanner, usable | 50 | 53 | 100.0 | 78.0 to 96.0 | 86.0 to 94.0 | −36.0 to 2.0 | 14.0 to 48.0 |

A versus B changed direction with the choice of partners in every design. E consistently ranked better than B only in the two comparisons that also required scanner matching. People eligible for these pairs can differ from the rest of the group. These ranges measure the effect of pairing choices on a fixed sample. They exclude sampling and training uncertainty. They do not show that the scanner caused the performance difference.

[Control definitions](clinical-reference.md) · [Data sources and permissions](brainlat-development.md) · [Independent study](protocol.md)

Source credit goes to [Besga and colleagues](https://doi.org/10.5281/zenodo.3935636) and the BrainLat study by [Prado and colleagues](https://doi.org/10.1038/s41597-023-02806-8) via [Cerri and colleagues](https://doi.org/10.1038/s41597-026-07688-0). We retain [noncommercial collection conditions](https://creativecommons.org/licenses/by-nc-sa/4.0/). No individual pairings, source images or model weights are included.
