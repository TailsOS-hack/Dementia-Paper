# Can a candidate source support a study across institutions?

**Planning analysis only.** These calculations use published totals and hypothetical probabilities. No individual data, diagnostic labels, imaging access or evidence of model performance enter. The [independent protocol](protocol.md) retains its clinical and statistical requirements. Passing them would still require separate assessment of clinical value and safety.

## When a study is too small even with perfect predictions

The [original rule](../../research/dementia_round3/statistics.py) requires both sensitivity and specificity of at least 85%, with their individual two-sided exact 95% lower limits at least 80% at every participating evaluation institution. Failures and abstentions after intake remain incorrect. For n eligible people in a given class at a site, k is the smallest number correctly classified meeting both requirements. At the perfect count the lower limit is 0.025 raised to the power 1/n. Consequently **at least 17 in each class at each institution** are necessary. This minimum requires perfect results and is inadequate as a recruitment target.

| Eligible per class at one site | 16 | 17 | 25 | 30 | 50 | 63 | 100 | 200 | 300 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Minimum correct | Impossible | 17 | 25 | 29 | 46 | 57 | 89 | 172 | 255 |
| Maximum errors including failures | — | 0 | 0 | 1 | 4 | 6 | 11 | 28 | 45 |

We [compute the boundary](../../cortex/study/site_capacity.py) using integers. The [Clopper–Pearson](https://doi.org/10.1093/biomet/26.4.404) lower limit is at least 0.8 when the binomial tail at p = 4/5 from the observed number correct upward is at most 1/40. The clinical requirement on the point estimate is checked separately. A whole additional success may be required when n grows by one, so meeting these criteria need not become more likely with every additional observation.

## Bounding what a proposed cohort could demonstrate

As a worked example, take at most **126 AD and 236 control participants**. These are the [published baseline totals](https://doi.org/10.1016/j.compbiomed.2025.110829) for the DELCODE clinical categories used here. We do not know how many are eligible at each acquisition institution. This illustration assumes no additional sources or visits and no cross-category reassignment. MCI and other groups stay separate. Even if every baseline AD participant qualified, ten independent evaluation sites could not each have 17 AD participants.

Suppose the probability of returning a score is at most c and the chance of a correct decision among scored people is at most r, separately in each class and site. The probability of success over all eligible people is then at most c × r. Assume that the number correct in each fixed class and site follows a binomial distribution with that rate or lower. This requires independent people and a common probability within each class at each site. The following are upper bounds for passing the class-specific requirements, rounded to the nearest 0.01 percentage points. The full protocol also requires a paired gain and a positive lower confidence limit.

| Hypothetical r | Coverage c | Success ceiling | Bound without independence across groups | Bound with independence across groups |
| ---: | ---: | ---: | ---: | ---: |
| 85% | 100% | 85.0% | 15.92% | 0.19% |
| 90% | 100% | 90.0% | 57.26% | 23.85% |
| 90% | 98% | 88.2% | 39.20% | 6.66% |
| 90% | 95% | 85.5% | 18.65% | 0.37% |
| 95% | 100% | 95.0% | 96.53% | 93.10% |
| 95% | 95% | 90.25% | 59.88% | 27.37% |

Here each group is one class at one institution. Neither column is a lower bound, a guarantee or a measured pass probability for DELCODE. Both assume fixed evaluation institutions and rosters chosen independently of predictions. The more optimistic accuracy assumptions are illustrations only. In particular, the calculation does not estimate the performance of Cortex, which has not been evaluated on these data.

### Derivation

Write S(n) for the probability that a binomial count at rate c × r reaches k(n). Set S(n) to zero when no k qualifies. Define B(t) as the largest S(n) over n from zero to t. For any two predetermined institutions with at most t participants of one class in total, at least one has at most floor(t/2) such people. Their joint chance of passing for that class cannot exceed B(floor(t/2)). Take the smaller of the AD and control bounds. This needs no independence between the four groups, but the binomial marginal assumptions still apply.

With independence across all groups, the chance of both institutions passing in a class is at most the largest product B(i) × B(t−i) over all i. Multiply the resulting AD and control bounds. Requiring further institutions to pass can only reduce the probability relative to these necessary two-site events. Allowing any sizes up to the maxima is intentional. It handles discrete jumps and provides a ceiling. **Never remove eligible people, search for favorable institutions or change cutoffs after scoring.**

### Checks and next step

Run `python -m cortex.study.site_capacity` to see all 12 scenarios. We verified the boundaries against the original exact-interval routine for n from 1 to 1,000. Direct enumeration of 427,260 hypothetical pairs of class counts across scenarios and classes, using independent binomial survival probabilities, agreed within 0.000000000001. All participants could still be used in a differently scoped study with a justified analysis.

Obtain the actual blinded class-by-institution counts and assess joint power with the paired comparison, anticipated failures, class-specific discordances and site heterogeneity. See the [scenario code](../../cortex/study/power.py). The feasibility ceiling does not replace that work. A restricted hospital sample can also support technical reliability analyses if rights and study approvals allow.
