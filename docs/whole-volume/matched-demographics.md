# WHV-L10 · comparing scores in disjoint age and sex matched pairs

**Additional exploratory check, 29 December 2026 UTC.** Specified while training the three-center models. The release distributions, availability failures and earlier pilot results were known. No classification results on either BrainLat group informed this specification. Retain every [original comparison and denominator](center-training.md). This check cannot rank candidates for deployment.

## Why match people only once?

The [existing age analysis](center-sensitivity.md) gives each eligible AD and control combination equal weight. A person close in age to many members of the other class can contribute repeatedly. We also want to ask a narrower question. Among people who can be paired without reusing anyone, does the MRI put the participant with the AD label above the control of the same recorded sex and a similar age? Several pairings could be equally good on demographics but give different conclusions.

Use the idea of optimal pairing from [Rosenbaum](https://doi.org/10.1080/01621459.1989.10478868) and sensitivity to matching choices from [Morucci and Rudin](https://arxiv.org/abs/2009.02776). The endpoint, criteria and checks here are study choices. This analysis assesses ordering of recorded groups and makes no causal claim.

## Design before reading scores

1. Work separately within the [Bogotá and Santiago development groups](brainlat-development.md). Their released ages are whole years and their sex field has two recorded values. Exclude Besga because it lacks a verified corresponding sex field. Do not infer sex from another code. Exclude all historic validation, external testing, MCI, volunteer and other records.
2. Start with everyone assigned to the group, including intake and margin failures. Allow only opposite-class pairs of the same recorded sex, at most three years apart. A person may appear at most once. Maximize the number of pairs. Among all assignments of that size minimize the sum of absolute age gaps. No scan quality, model output, image availability or diagnosis severity may enter either objective.
3. Repeat the design in Santiago with exact agreement on both recorded scanner manufacturer and field strength. The corresponding information for Bogotá is absent. Never match two unknown scanner labels as a known scanner. Matching these two fields cannot control for coil, protocol, individual machine, site workflow or changes over time.
4. As a sensitivity check, form new optimal pairs under the same rules among only the usable inputs. These pairs can have different members. This asks about discrimination conditional on eligibility. It does not repair the failures. Do not combine these results with those from the planned groups.

## How to score every equally good design

Compare held-out raw scores from A, B, E, V, R, J, Q and T, and the unchanged application model P1. Use only L1 models trained without the entire contributing center. Use T on the same available scans as the MRI models. P1 training used neither group. Confirm identities against the locked result and its independent audit. Do not use all-center refits. A raw score is not a personal risk.

Award one point if both scores are available and the participant with AD ranks higher. Award half a point for a tie. A pair containing an unavailable result earns zero in the full pathway. The unit is a planned pair. Also report the proportion of pairs with two scores. This composite counts successful comparisons. It differs from ordinary AUROC and from a decision at a threshold.

For each design, compute the lowest and highest proportion over **all** matchings with the maximum size and minimum total age gap. Use unrounded scores for ties. For the main B minus A comparison, bound the difference directly on shared pairs. Do the same for E minus B, V minus E, V minus R, V minus J, V minus Q, V minus T and V minus P1. Subtracting endpoints from separate matchings can give impossible differences. Report both limits even when they agree. A direction is invariant to these choices only if both limits have that strict sign. Do not choose a favored pairing.

## Arithmetic and limits

Double all points to make them integral. Enforce the priorities by making a one-year age difference outweigh any possible change in the last objective and one lost pair outweigh the entire age and score range. Verify size, age gap and both extremes. Require an independent calculation on the final data, exhaustive enumeration on small artificial examples, and invariance to reordering and exchanging the two model names. Do not store the selected pair identities.

Summarize each design as one pool. Require at least ten pairs to present score ranges. Apply the existing disclosure rules and never publish a pairing, a small demographic cell or a scanner-stratum result. These are bounds over design choices on one fixed sample. They exclude uncertainty from sampling, data quality, refitting or choosing another caliper. They cannot demonstrate parity of errors by sex or support an independent clinical claim.

## Reproduction

The [first calculation](../../cortex/study/matched_demographics.py) uses rectangular linear assignment with a zero-cost alternative for each row. Let m be the smaller class count. Set the weight on one year to 4m + 1 and reward each matched pair by 3m times that weight plus 4m + 1. Even the largest possible change in signed doubled points cannot outweigh a year. One lost pair costs more than any improvement in years and points combined. Ineligible edges cost more than remaining unmatched. The [second implementation](../../cortex/study/matching_audit.py) builds the graph again, augments until no additional pair is feasible and uses ordered integer costs of years and points on residual paths. It shares the verified inputs and independently computes the extrema.

Run these commands from the checkout in the local study environment. The first command uses only artificial values. The others require private [training and repeat receipts](center-execution.md), the audited L1 clinical report, the original P1 model and the existing private work directory. Run them only after both repeated training and the [second clinical calculation](center-verification.md). Require agreement of the two reconstructions of each raw input. Compare all six pools with the new order reversed and require exact agreement with the flow solution.

```sh
python -Werror::RuntimeWarning -m unittest discover -s tests/whole_volume -p 'test_matched_demographics.py'
python -Werror::RuntimeWarning -m cortex.study.matched_demographics "$STUDY"
python -Werror::RuntimeWarning -m cortex.study.matching_audit "$STUDY"
```

Divide the stored doubled minima and maxima by twice the number of pairs. Do not subtract separately optimized scores. Use aggregate outputs only after both receipts agree.
