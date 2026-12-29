# How much can a source label predict on its own?

**A design calculation with counts only, before L1 training.** No image, private subject record, learned imaging score, external test data or new classification experiment enters the calculation. The development example uses [planned case counts](center-training.md) before imaging exclusions. The historical example uses one published table for a different imaging modality. The question is why separating people alone can leave a shortcut when sources have different case mixes.

## A source-only rule

Suppose the two classes have totals A and C. A source contains *a* AD records and *c* control records. For a fixed decision in that source, calling everyone AD contributes a / (2A) to pooled balanced accuracy. Calling everyone control contributes c / (2C). The highest **apparent** value is the sum of the larger contribution in each source. Equivalently it is ½ plus one quarter of the sum of absolute differences between a/A and c/C. This descriptive calculation knows the labels in the table.

Now remove one AD record and one control. Compute the same rule using only the remaining counts and apply it to each of the two excluded records. Count half a correct decision on a tie. Repeat exhaustively, giving every possible opposing pair equal weight. This leaves both people out of the rule but still allows their sources to be represented. It measures mean paired balanced accuracy, with a potentially different classifier for each pair. It is distinct from ranking by paired logits in [P3](paired-ranking.md). Paired rows share people. Never treat them as independent observations.

If both records come from one source, the rule has no way to distinguish them. It earns exactly one correct decision out of two, including ties in expectation. Likewise any binary decision constant within a source achieves 50% balanced accuracy there when both classes are present. This motivates computing class performance within each omitted center before averaging across centers.

| Table and grouping | AD and control counts | Opposing pairs | Pairs within one group | Apparent maximum | Leave one opposing pair out | Within-group pairs only |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Planned L1, three groups | 150 and 131 | 19,650 | 9,246 | 59.84% | 59.84% | 50.00% |
| EDSD DTI, eleven centers | 139 and 194 | 26,966 | 3,169 | 63.80% | 63.80% | 50.00% |
| EDSD DTI, thirteen device rows | 139 and 194 | 26,966 | 2,319 | 65.58% | 60.74% | 50.00% |

In the development example, **10,404 of 19,650** pairs cross groups. For this particular table, excluding an opposing pair never changes which class the group rule favors. A model can therefore achieve 59.84% in this hypothetical person-level split even without a brain measurement. This neither proves reliance on source by any MRI model nor bounds the performance of a model using both image and source. Omitting the contributing group and evaluating within center removes this particular constant-call advantage. Within-center scanner differences, acquisition, referral and age can still affect the estimate.

Compute the [exact aggregate example](../../cortex/study/source_composition.py) with `python -m cortex.study.source_composition`. A [separate calculation](../../tests/whole_volume/test_source_composition.py) enumerates every binary source rule and expands the planned table into artificial records to check all opposing pairs. It also checks ties, class totals, empty device rows, boundary counts and all small eligible two-group tables with cell sizes zero through three.

## How to interpret the European counts

[Brueggen et al.](https://doi.org/10.1016/j.neuroimage.2016.03.067) reported clinically probable AD, MCI and controls screened for cognitive complaints and neuropsychological performance. They describe 493 people, 493 diffusion scans and 512 T1 scans after quality control. Age and reported gender appear by diagnosis. Education was available for 466 of the 493. The [accepted manuscript, Tables 1–4](https://discovery.ucl.ac.uk/id/eprint/10049220/1/Brueggen_European_DTI_Study.pdf) assigns the **diffusion** counts by scanner. The example above excludes 160 MCI records. Centers IX and XI each contribute two device rows. Center I has only MCI. Among eleven centers, nine have both binary classes. The published distribution is illustrative and cannot identify eligible structural scans.

Even if the T1 counts matched that historical diffusion table exactly with one eligible person per row and no exclusions, only two contributing centers could meet the [class-specific precision requirements](site-capacity.md). At the 26 AD and 20 control center, no more than one missed AD and zero missed controls would be possible. At the 35 AD and 40 control center, no more than two errors in each class would be possible. All errors include failures. This says nothing about the power for the paired gain or whether either center is truly independent.

The [neuGRID catalog](https://www.neugrid2.eu/index.php/data-portfolio/) separately lists 471 structural and 471 diffusion acquisitions. Do not add or silently reconcile these counts with the publication. Identify the delivered version, available centers, T1-to-visit links, quality exclusions, repeat imaging, usable demographics and overlap with any prior source before assessing suitability. A fresh data use agreement and institutional review of the intended use are outstanding. No access request or download of EDSD images has been made.

## A second lower-field candidate

The same [catalog](https://www.neugrid2.eu/index.php/data-portfolio/) lists Italian ARWiBo acquisitions at 1.0 and 1.5 T. [Pinaya et al.](https://doi.org/10.1038/s41598-021-95098-0) used structural scans from a selected subset of 319 people, including 215 controls, 67 with MCI and 37 with AD. Their [Table 2 and methods](https://kclpure.kcl.ac.uk/ws/portalfiles/portal/154687381/Using_normative_modelling_to_PINAYA_Acc22Jun2021_GREEN_AAM.pdf) report age and sex, with selection limited to ages 47–73. These numbers describe one analysis. The catalog population is larger and cannot be treated as an MRI denominator. The [Italian network record](https://www.reteneuroscienze.it/wp-content/uploads/2023/01/IRCCSFatebenefratelli_ARWIBO_AD_MCI.pdf) describes follow-up, making exclusion of repeat individuals important.

Request only a blinded feasibility summary after authorization. Verify complete original T1 volumes, field and scanner identifiers, diagnostic definition and visit dates, control recruitment, age coverage, consent for model research, linkage and institutional independence. Lower-field studies could expose a failure under changed acquisition. Never class a participant from an unrelated volunteer study as an AD-negative control. No access agreement, application or imaging transfer has occurred.
