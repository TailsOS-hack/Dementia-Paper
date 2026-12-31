# Can the workflow select a suitable series?

**Proposed technical assessment, 31 December 2026 UTC.** Cortex is research software. The present exercise uses invented records and constructed DICOM objects. This plan describes how an authorized group could later evaluate a frozen build offline with clinical readers. It has no clinical results. It is separate from the [paired diagnostic study](protocol.md) and its [synthetic rehearsal](rehearsal.md).

## Two samples, two questions

1. At each institution, record a prospectively defined sequence of eligible research referrals. Include the first planned export for each linked person once. Count missing exports, unreadable studies, wrong series, stopped processing, operator decisions, missing observations and timeouts. Report earlier recruitment, exclusions, missing consent and exports that could not be de-identified separately with permission. Never import an unauthorized scan to obtain a denominator.
2. In a separate challenge sample, deliberately vary scanner, protocol, series mixtures, compression, motion, truncation, misleading names, enhancement and archive structure. Keep challenge cases distinct from consecutive referrals. Their frequency cannot estimate a clinical event rate.

Record referral site and acquisition institution separately. Avoid overlapping people across sites, samples, development, calibration and previous evaluations. Use a custodian-created opaque person key and one manifest entry per expected series. Compare the manifest with the original export independently of what the reader recognized. An empty export contributes to referral counts. It cannot establish that no suitable imaging was acquired. Preserve an institution with zero exports.

## Fix the reference before opening the software output

Two qualified readers independently review the original archive, acquisition record and exported copies, blinded to the app's decisions, each other and outcomes. Review **every series**, including those the software could not list. Determine whether it is a permitted original, complete, interpretable, precontrast 3D T1 structural brain acquisition within the agreed sampling and field-of-view limits. Check the [acquisition and frame criteria](series-review.md), [resolution](series-resolution.md), all planes, orientation, anatomy at both ends, motion, contrast timing and treatment of identifiers. A protocol name or missing tag alone cannot confirm eligibility. Use an independent third assessment for disagreements and any uncertain rating. Preserve uncertainty when evidence is insufficient. Retain both initial ratings. Never use the output or software rejection to decide the reference.

Multiple series may qualify. Selecting one of those counts as a valid selection. Advancing an unsuitable series is an error even if the export also contains a suitable alternative. A mixed archive, the wrong visit and an incorrect link to the source require review. Do not fabricate a negative reference when the correct link is unknown.

## Observe the first attempt

A study operator works on the frozen local build with the approved de-identified export. Keep study outputs hidden from clinical care. Fix an observation interval and a limit for operator assistance in advance. A series choice within that interval is part of the same attempt. Record its correspondence to the original inventory through an independent observer. Never substitute a later successful retry. Review two distinct events.

- **Anatomy started** means that the chosen series reached the anatomy estimator. Viewing a single image, inspecting original planes or rendering a preview does not count.
- **Score shown** means that the operator could actually see a research result for that series by the deadline. Internal inference, a template, an unavailable result and a selected example do not count. Collect no diagnostic values for this test.

Code every first attempt, including no export, no attempt, missing observation, unresolved selection, reader rejection, an inspection-only view, a stop after admission or a visible result. Record reasons, timings, memory limits and operator corrections separately. Preserve role, experience, OS and hardware for the human factors review. The software can only check consistency of coded observations. It cannot verify blinding or inspect a person's decisions.

## Quantities to retain

Per institution and sample, report the number of planned people, arrivals, series, original rating pairs, escalations, unresolved ratings, suitable alternatives and paths through the workflow. For each event estimate the fraction of exports with a suitable series in which that event occurred **on a suitable series**, and the fraction of exports without a suitable series in which it occurred. Retain the unconditioned count of events on unsuitable series too. Report missing observations separately. Credit only verified events for availability. In a separate worst-case count, allow a missing observation to conceal an event on any possibly unsuitable series. A missing observation can never prove that the software rejected an input.

With unresolved references, range over every assignment of each unknown series to suitable or unsuitable. For an individual fraction a person can have up to three states, included and contributing to the numerator, included without contributing, or outside the denominator. To minimize, include every possible noncontributor and only forced contributors. To maximize, include every possible contributor and only forced noncontributors. If a chosen extreme has an empty denominator, use the other attainable nonempty state. If no assignment gives a positive denominator, report unavailable. This yields exact individual ranges assuming no additional constraints across ratings. Different extremes need not be attainable together. These are uncertainty bounds from incomplete reference labels, with no sampling confidence level.

Before a real study, specify sample size, site and reader dependence, demographic and equipment strata, incident review, disclosure controls and the action after any serious incorrect admission. Stop the exercise for identity, privacy or safety incidents and preserve the original failures. Confirm export permissions for every table and complementary count. A separate clinician-led investigation would be required for diagnostic accuracy, workflow utility and monitoring. Relevant guidance includes [IMDRF on testing under intended conditions](https://www.imdrf.org/sites/default/files/2025-01/IMDRF_AIML%20WG_GMLP_N88%20Final_0.pdf), [DECIDE-AI](https://pubmed.ncbi.nlm.nih.gov/35585198/) and [external validation methodology](https://doi.org/10.1136/bmj-2023-074820).

## Software exercise

Run `python -m cortex.study.arrival_example` from the repository root. The [fictional example](../../cortex/study/arrival_example.py) takes no input. The [accounting code](../../cortex/study/arrival_audit.py) keeps the manifest, series ratings and first attempts separate until linkage. Each integer refers to an inventory entry, never a DICOM instance number. Preserve one key per linked person and one independent review entry per series. The returned tables include small cells. They belong inside approved study storage if ever adapted to real data.

| Example at fictional institution 1 | Started anatomy | Showed a score |
| --- | ---: | ---: |
| Confirmed events | 6 | 3 |
| On a suitable series | 2 | 1 |
| On an unsuitable series | 2 | 1 |
| On a series with unresolved reference | 2 | 1 |
| Range of unsuitable events including one unobserved attempt | 2–5 | 1–3 |
| Suitable event among exports with a suitable series | 28.6–57.1% | 14.3–28.6% |
| Verified event among exports with no suitable series | 25.0–50.0% | 0.0–25.0% |

The invented consecutive sample contains 12 referrals, 11 exports and 18 series. One incorrect series was selected despite an available suitable alternative. The additional challenge and empty institution are separate. The [enumeration test](../../tests/whole_volume/test_arrival_audit.py) checks all 1,296 ordered pairs of cases with one or two series, three possible reference states per series and three observation states. Each reference resolution is enumerated directly. Tests also cover missing records, duplicate attempts, unresolved reviews, a series that is never selected and empty conditional denominators.

A [separate integration test](../../tests/whole_volume/test_arrival_series.py) exercised the actual reader and scene builder with three constructed Enhanced MR objects. Each had 64 planes, a T1 designation and a 1 mm step. One had 5 mm thickness and one carried a contrast warning. We evaluated all six file orders and all three choices per order. All selections recovered the expected synthetic pixel pattern. The 12 flagged choices yielded inspection only. The other six reached the deliberately intercepted anatomy call. None ran inference. The initial menu in the [tested build](https://github.com/TailsOS-hack/Dementia-Paper/tree/4377c744939d312ac47fb1ec2e56e6ed9e6fced6) could not distinguish the three options by sequence, dimensions or slice count. The experiment tests program logic on fabricated headers. It supplies no clinical accuracy or estimate of operator behavior.
