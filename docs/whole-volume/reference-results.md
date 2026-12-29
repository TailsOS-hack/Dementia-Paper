# How a spatial reference changes the apparent explanation

**WHV-X4 · development and repeat-scan results.** This [extension](reference-fields.md) follows a [failed all-case replay and split-level follow-up](centering-results.md). It compares equivalent readouts of a frozen model. These first two samples were previously inspected. Neither is the principal standard-condition MR-ART analysis.

## What was preserved

On the 11 historical validation cases, the new automatic differentiation paths reproduced the independently calculated mean foreground overlap of 0.620. Original stored scores and maps replayed exactly. The largest absolute change in logit between the alternative double-precision readouts was below 0.000000001. Multiplication and inverse rescaling of individual channels changed the signed field by less than 10⁻¹⁵. Each recentered channel’s integrated projection recovered its own centered term when the common derivative was factored out. The change in ranking therefore depends on which features were centered at the explained layer. It cannot be explained by positive rescaling alone.

## What moved

| Comparison with original | Foreground reference | Tissue-specific reference |
| --- | ---: | ---: |
| Historical validation, mean signed rank (11 people) | 0.855 | 0.114 |
| Historical validation, positive AD decile overlap (8 people) | 0.620 | 0.268 |
| Historical validation, predicted-class decile overlap (11 people) | 0.726 | 0.390 |
| ON-Harmony, mean signed rank (20 people) | 0.876 | 0.805 |
| ON-Harmony, predicted-class decile overlap (20 people) | 0.943 | 0.740 |

On historical validation, the 95% person-bootstrap intervals for predicted-class overlap were 0.649 to 0.811 and 0.251 to 0.539. For fixed AD overlap they were 0.598 to 0.643 and 0.157 to 0.385. The target changes with the prediction in the predicted-class analysis, so the two rows answer different questions. Three original maps could not fill a positive AD decile.

The [ON-Harmony study](repeatability.md) retained 147 of 165 acquisitions in 20 volunteers. No E prediction crossed the threshold. Only 10 original fields supported a full positive AD decile, clustered in too few people to report meaningful overlap publicly. All 147 scans supplied signed ranks and predicted-class deciles. With repeats averaged within person, the 95% intervals were 0.872 to 0.880 and 0.739 to 0.843 for rank, and 0.936 to 0.950 and 0.721 to 0.758 for predicted-class overlap. The same scans were used on each side of a comparison. No between-scanner registration enters these particular numbers.

A map spread over its corresponding tissue can look anatomically precise by design. The comparisons do not say which locations are clinically meaningful. No reference was chosen to replace the study display. No clinical masks, individual fields or model parameters are released.
