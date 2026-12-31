# When scans fail or two labels remain plausible

> **Provisional results · 31 December 2026.** A [subsequent check](release-findings.md) found the same image under conflicting diagnoses in the source release. This report retains the original development assignments. The [revised analysis](reconciled-evaluation.md) excludes disputed images.

**Exploratory development results, 29 December 2026 UTC.** An unavailable scan and an ambiguous score present different problems. The first comparison examined the dependence of a ranking on the scans we could process. The second asked how often a set of possible labels stayed useful in a different group. We did not change a threshold, reinterpret a failed scan as a control or open an independent test.

## How much of the ranking could the missing scans change?

All 23 records that lacked a prediction came from the Santiago group. Its 107 AD and 75 control records can form 8,025 pairs. Intake failures removed 969 pairs. The later coverage check removed another 846. The remaining 90 AD and 69 controls supplied 6,210 observed pairs. These are combinations of records with extensive reuse.

Assume the observed scores stay fixed. Imagine that the missing scores can take any order, with the extremes opposing one another in the two models. We calculated how far the difference in area under the receiver operating characteristic curve (AUROC) could move. The [range calculation](center-availability.md) gives equal weight to the three within-group differences.

| Difference | Observed | All planned | Passed intake |
| --- | ---: | ---: | ---: |
| B minus A | −0.0554 | −0.1203 to 0.0305 | −0.0898 to −0.0099 |
| E minus B | 0.1601 | 0.0599 to 0.2106 | 0.1070 to 0.1869 |
| V minus E | −0.0393 | −0.1087 to 0.0421 | −0.0760 to 0.0039 |
| V minus J | −0.0419 | −0.1113 to 0.0394 | −0.0787 to 0.0012 |
| V minus R | −0.0358 | −0.1056 to 0.0452 | −0.0728 to 0.0071 |

A uses nine axial positions. B uses all positions. E combines 3D features and estimated tissue fractions. V also weights a local feature term and changes the training procedure. J uses five directional measurements and R uses eight tissue fractions. The [comparison report](center-results.md) gives the clinical denominators.

The lower observed ranking with all axial positions could reverse under some extreme orderings of the missing comparisons. When we limited the question to scans that passed intake, the difference stayed negative. In both analyses E ranked above B even at the endpoint least favorable to E. This last comparison changes both the input channels and the architecture.

These ranges describe **possible orders of the observed sample**. They exclude sampling uncertainty. Models can make correlated errors, and an invalid or duplicate record might have no meaningful score. We did not assign a score or create synthetic anatomy for a rejected record. The two training executions gave the same results in the [independent checks](availability-execution.md).

## Does a prediction set remain useful across groups?

We used the [class-specific prediction set rule](uncertainty-transfer.md) with model V and a nominal 10% omission allowance. One group trained the model. The second group provided a separate reference distribution for each label. We used these distributions to determine which labels were compatible with a new score in the third group. The six possible assignments give 12 class-specific summaries. Each record was assessed twice with the other two groups exchanging roles. These are repeated comparisons on the same records.

| Across 12 class and assignment combinations | Mean | Denominator in each row |
| --- | ---: | --- |
| Source label included, alone or with another label | 85.4% | Scored |
| Exactly one label returned | 55.6% | Planned |
| Just the source label returned | 41.3% | Planned |
| Incorrect among unique answers | 29.9% | One label returned |

The lowest inclusion in a single comparison was 63.6%. A rule returning both labels every time could reach 100% inclusion among scored records while making no unique decisions. Correct answers alone therefore matter. Of 281 records, 82 received just the source label both times and 11 received just the opposite label both times. No technical failure counted as a prediction set.

### Calibration uncertainty

A shared reference sample can make errors move together. Under a hypothetical exchangeable assignment of calibration and assessment positions within each class, the smallest upper-tail probability for omission counts was 0.027. Multiplying by 12 gave 0.323. This is a diagnostic for that assumption. The observed rates provide no guarantee of inclusion at another hospital. The [verification](uncertainty-execution.md) reproduced the counts from both executions. The application has no such operating policy.

We used development data from [Besga and colleagues](https://doi.org/10.5281/zenodo.3935636) and [BrainLat](https://doi.org/10.1038/s41597-023-02806-8) via [FOMO260K](https://doi.org/10.1038/s41597-026-07688-0). Retain the [noncommercial collection terms](https://creativecommons.org/licenses/by-nc-sa/4.0/). All results are aggregate. No scans, linkage data, individual predictions, model files or maps are shared.
