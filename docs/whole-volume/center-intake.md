# WHV-L1 · archive audit and attainable precision

> **Scope update · 31 December 2026.** This initial review covered the original development selection. A [later comparison across the larger release](release-findings.md) found the same image under conflicting diagnoses. Use the [revised exclusion rules](release-integrity.md) when interpreting these counts.

**29 December 2026 UTC.** The [intake](brainlat-screen.md) and [allocation](brainlat-development.md) were fixed before verifying the complete image set. This report precedes fitting any BrainLat model. Use for noncommercial research with attribution to [Prado et al.](https://doi.org/10.1038/s41597-023-02806-8) and [Cerri et al.](https://doi.org/10.1038/s41597-026-07688-0). Only the PT010 component of the [pinned distribution](https://huggingface.co/datasets/FOMO-MRI/FOMO260K/tree/2a317d7e545b5afd55fb80f33b295775d998b85b/PT010_BrainLat) was used. No historical clinical test image was processed.

## Three distinct counts

| Check | Result |
|---|---|
| Package integrity | 404 of 404 AD or control session archives and 807 T1 file entries passed verification. The archive sizes sum to 16,287,014,852 bytes. |
| Within-record copies | 403 archives contained two byte-identical compressed T1 files. One had a single T1. We retained one cleaned image per released record and verified all 404 offline. |
| Across-record duplication | The 404 files represented **403 distinct canonical pixel arrays**. Two different source records shared identical T1 data and had conflicting metadata. Quarantine both. |
| Earlier study comparison | No exact file or canonical pixel match against the 2,532 earlier authorized acquisitions. Cross-enrollment and transformed duplicates remain possible. |
| Coordinates | Both frames were coded in 327 records. The remaining 77 had one coded transform with a matching decoded counterpart. All passed the specified frame agreement and unit checks. |
| Planned comparison | The two centers meeting both class minima contributed 249 records. The other 155 remain outside model development and assessment in L1. |
| Intake exclusions | Two records from the same duplicate cluster, nine unsupported real-component acquisitions and one spacing failure. These categories did not overlap. |
| Eligible for anatomy processing | **237 of 249** new records. The 32 pilot training inputs form a third group. The maximum eligible total is 269 of 281 before anatomy and coverage checks. |

The spacing failure was a boundary case. Its largest decoded spacing exceeded the 2 mm limit by approximately one millionth of a millimeter. A rounding difference is plausible. Applying the unchanged rule avoids a discretionary exception. The quarantined pair demonstrates why both the participant mapping and the underlying images need checking. This is a finding in the accessed derivative. It does not establish where a metadata discrepancy arose. Do not try to infer which record, if either, is correct.

The headline denominator counts released records, not a verified number of unique people. Both unmatched records remain failures in the fixed comparison. They contribute neither a training image nor a score. The ordinary within-class resampling analysis treats each declared participant as a unit. Interpret its precision cautiously. Neither quarantined record can contribute to conditional score or ranking measures. Anatomical, contrast and coverage checks may further reduce eligibility.

## What this design can establish

One proposed criterion in the [training plan](center-training.md) cannot be attained here. The original development center has eleven controls. Even eleven correct calls in eleven have a two-sided exact 95% lower specificity limit of **71.51%**. For a perfect count of n, the lower limit is 0.025 to the power 1/n. Reaching 80% requires at least seventeen with no errors. With one error at least 26 are required, and with two at least 34. These are arithmetic minima, not powered recruitment targets. The [independent design](site-capacity.md) needs a separate sample-size assessment.

Keep this criterion intact. A comparative result that motivates further work cannot qualify a model for clinical deployment. Evidence still requires adjudication, new acquisition sites, a linked participant registry, scanner and demographic coverage, sufficiently precise prospective evaluation and oversight. The model tested inside Cortex is unchanged. See [fitting and reproducibility](center-execution.md) and [secondary checks](center-sensitivity.md).
