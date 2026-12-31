# Reading the Cortex whole-volume study

**Research software.** The question is whether processing an entire structural MRI improves the classification of Alzheimer’s dementia versus cognitively normal controls. The predictions cannot diagnose disease, rule it out, establish personal risk or predict progression. No new institution has completed an independent clinical evaluation.

## Which result applies?

| Question | Start here | Interpretation |
| --- | --- | --- |
| What runs in the local app? | [Cortex model card](model-card.md) and [viewer instructions](../../cortex/README.md) | The P1 E ensemble uses three 3D networks trained on a 32-person historical development group. The 11 validation scans were previously examined. Public updates do not include fitted weights. |
| Where did the project start? | [Previous cohorts](previous-cohorts.md) and [protocol](protocol.md) | The older nine-slice system and the nine-position research comparator are different models. Their results cannot be substituted for one another. |
| Why are the original multicenter results provisional? | [File review](release-findings.md), [scope of the original screen](copy-results.md) and [expanded comparison](release-comparison.md) | One image appeared under incompatible labels in the larger release. Earlier comparisons used the original assignments. Neither a repeat fit nor an anatomy review can settle the diagnosis. |
| What changes after excluding disputed scans? | [Exclusion rules](release-integrity.md), [retraining](reconciled-training.md) and [evaluation](reconciled-evaluation.md) | Keep the original population and count unavailable results. Training, calibration, comparisons and explanations have their own checks. Reanalysis remains exploratory. |
| What would justify a stronger claim? | [Clinical reference](clinical-reference.md), [prospective design](protocol.md) and [series selection study](arrival-study.md) | Separate clinical sites, independently established diagnoses, realistic alternatives, reader evaluation and monitoring are still needed. |

## Follow one scan

1. Start with a complete, authorized, de-identified and defaced original precontrast 3D T1 series. A single file may contain many frames. A lone planar image permits a preview only. The [menu](series-menu.md), [reader](series-review.md) and [thickness checks](series-resolution.md) handle different problems. Review the [actual files](slice-review.md) and compare them with the original acquisition.
2. Trace the source planes through [physical volume integration](source-planes.md) and the [storage orientation tests](orientation-results.md). A contribution to the model grid can have little measurable effect on a score. The geometry check can miss [absent tissue behind blank borders](coverage-replay-results.md).
3. Inspect the [dependency of the map on its reference](centering-results.md). Compare [changes to model inputs](map-intervention-results.md) with [changes to the original MRI](native-results.md). A map can change while a decision stays fixed. The visible colors cannot serve as evidence of pathology.
4. Interpret failures alongside predictions. The [original input counts](center-coverage.md) constrained the sensitivity attainable before fitting any classifier. Several [cutoff comparisons](operating-results.md) reuse these development records. None sets a new operating point for Cortex.

## Other questions

- The [MCI analysis](michigan-results.md) and its [selection checks](michigan-sensitivity-results.md) examine a separate clinical group. The [other dementia study](competing-dementia.md) asks about responses to a competing diagnosis.
- [Age and scanner effects](aging-results.md), [repeated MRI](repeatability.md), [head motion](motion.md), [aging over visits](dallas.md) and [anatomical agreement](paired-anatomy-results.md) test different failure modes. Volunteer scans and scanner calibration objects are technical evidence.
- [Different training weights](group-results.md), [local features](neighborhood-results.md) and [temporal anatomy](cortical-study.md) are separate development experiments. Running another model does not update the app.
- [Source eligibility](data-eligibility.md) distinguishes promising published cohorts from actual access. [Clinical feasibility](clinical-access-checks.md) and [denominator checks](clinical-denominators.md) describe what needs verification before acquisition.

## Reproducing the work

See [the execution guide](../../cortex/README.md) for synthetic tests, environment setup and study commands. The [second-installation check](core-reproduction.md) measures numerical repeatability on one machine. Study-specific instructions state their assumptions and access requirements. The [dated log](progress.md) tracks which experiments are planned, running or verified.

Historical reports retain their original numerical bodies. A notice above an affected report records the later discovery. Public milestones contain reviewed source, methods and aggregate evidence. Keep participant data, credentials, per-scan results, derived images, trained weights and logs out of public updates.
