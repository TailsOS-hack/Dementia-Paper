# Historical cohorts and failure audit

The retained tables on the base branch omit a material external failure. This record restores it to the study history. It summarizes prior frozen results and introduces no new evaluation.

| Previous group | Fixed Round 2 decision at 0.5 | Implication |
|---|---|---|
| [Harvard Dataverse 29352, v2](https://doi.org/10.7910/DVN/29352) | All 19 binary cases called AD. Sensitivity 9/9, specificity 0/10, balanced accuracy 50%. AUROC 0.8444. | Ranking did not yield a useful cutoff. The earlier Round 1 ensemble scored 10/19, vs 9/19 here. |
| [OpenNeuro ds007561, v1.0.0](https://doi.org/10.18112/openneuro.ds007561.v1.0.0) | All 15 binary cases called CN. Sensitivity 0/1, specificity 14/14, balanced accuracy 50%. | The majority class explains 14 correct decisions. |
| [Besga, Zenodo 3935636](https://doi.org/10.5281/zenodo.3935636) | Reused test group 10/11 correct, balanced accuracy 87.5%. | Small, previously inspected and from the development source. |

The [Harvard study](https://doi.org/10.1371/journal.pone.0120988) had one unavailable AD structural scan. Ten available Harvard and five OpenNeuro MCI participants were prediction-only. Harvard was fresh at the earlier evaluation. It is now historical, including alternate names, versions, derived data and any overlapping participants. Keep all three sources out of independent evaluation. Repeated recruitment across source families remains possible.

The previous clinical ensemble used nine selected axial slices. Candidate explanations for opposite single-class failures include preprocessing and acquisition shifts, population differences, unstable calibration and learned shortcuts. Existing aggregate results cannot determine the cause. Compare matched coverage, intensity and resolution perturbations, mask and non-brain controls, demographic baselines and site-wise calibration before attributing improvements to anatomy.

The separate four-class augmented JPEG project lacks verified person-level separation. Of 100 historical reader cases, 66 were old training rows, nine were validation rows and 25 were test rows. The Mendeley mirror repeats known pixels. AlzaSet lacks a verified participant crosswalk. None supplies independent clinical evidence. Later four-class retraining is a separate experiment.

For the local feasibility study only, use Besga's 32 training and 11 validation participants with their original T1 volumes. The provider records 35 AD, 19 controls and 24 bipolar participants. Exclude bipolar disorder and the 11 historical test participants. Retain the source's coded gender without inferring category names. See [the original dataset](https://zenodo.org/records/3935636) and [study description](https://doi.org/10.3389/fnagi.2020.583212). The source record lists CC BY 4.0. The pilot reorients, segments and resamples original development volumes locally. No participant data are redistributed here.
