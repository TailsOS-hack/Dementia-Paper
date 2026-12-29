# CoBrALab region comparison · WHV-V2

**Anatomical agreement only.** This [local reference study](anatomical-agreement.md) evaluated the four structural masks below. No diagnosis, classifier, disease score, Grad-CAM or individual demographic analysis entered it. All five volunteers contributed to every estimate. The comparison used the original segmentation parameters and no optimization against the outlines.

## Overlap and volume

The primary result was **0.711 mean bilateral hippocampal Dice** on 1 mm technical inputs. The estimate covered an average of 93.6% of the expert label. Only 57.4% of the estimate was inside the expert outline. The estimated volume was 63.3% larger on average. A high fraction covered can coexist with a much larger outline.

| Input | Region | Dice left | Dice right | Bilateral Dice | Reference covered | Estimate inside | Volume difference | Absolute difference | Center distance |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 mm | Hippocampus | 0.711 | 0.711 | 0.711 | 93.6% | 57.4% | +63.3% | 63.3% | 1.55 mm |
| 1 mm | Amygdala | 0.749 | 0.743 | 0.746 | 87.6% | 65.0% | +35.0% | 35.0% | 1.10 mm |
| 1 mm | Pallidum | 0.797 | 0.784 | 0.790 | 85.4% | 73.6% | +16.2% | 16.2% | 0.80 mm |
| 1 mm | Thalamus | 0.870 | 0.878 | 0.874 | 94.5% | 81.3% | +16.3% | 16.3% | 0.55 mm |
| 1.5 mm | Hippocampus | 0.708 | 0.706 | 0.707 | 91.5% | 57.6% | +59.0% | 59.0% | 1.54 mm |
| 1.5 mm | Amygdala | 0.754 | 0.738 | 0.746 | 86.6% | 65.5% | +32.5% | 32.5% | 1.25 mm |
| 1.5 mm | Pallidum | 0.794 | 0.782 | 0.788 | 85.2% | 73.5% | +16.1% | 16.1% | 0.77 mm |
| 1.5 mm | Thalamus | 0.869 | 0.878 | 0.873 | 93.9% | 81.7% | +15.0% | 15.0% | 0.55 mm |

Each ratio was calculated within person and then averaged. Matching intersections use physical volumes, preserving side. Bilateral Dice uses twice the total matching volume over the sum of the two bilateral volumes. The covered fraction divides overlap by reference volume, the inside fraction by estimated volume. Relative differences divide estimated minus reference volume by reference volume. The absolute column applies the absolute value before averaging. Center distances average left and right distances within each person. There were no missing or empty sides.

## Checks and limits

- From 1 to 1.5 mm, mean within-person bilateral Dice changed by −0.0042 for hippocampus, −0.0001 for amygdala, −0.0024 for pallidum and −0.0007 for thalamus. Each person’s two inputs came from the same processed T1. Resolution changes simulated by resampling cannot reproduce a second acquisition.
- The [two integrations](../../cortex/study/atlas_overlap.py) agreed to within 0.00000001 mm³ in every comparison. Matching the wrong hemisphere gave zero Dice for every region at both resolutions. All labels lay inside the output grid to numerical precision. A separate calculation rebuilt the combined volumes and Dice from side-specific measurements and checked all aggregate denominators.
- Every input yielded anatomical masks, and **all ten raised the ordinary scan-margin warning**. The technical protocol retained all ten comparisons. None of these inputs was eligible for classification. These were interpolated atlas volumes from five volunteers aged 29–57. The warning refers to estimated tissue at an image boundary. It does not show a failure of the manual outlines.
- Different definitions of structure boundaries, the restricted field of view and imaging technique could all contribute to disagreement. The mean relative difference is not a correction factor. Do not use it to change volume measurements on another scan. Independent evaluation in the target age range against a matched anatomical protocol remains necessary. The cortical parcels, regions beyond these four and disease localization were outside this study.

## Sources and a route to further testing

The [CoBrALab release](https://github.com/CoBrALab/atlases/tree/5b8f86e14e917739c6eb6a7ac84274badbb55e1e) is licensed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). This noncommercial comparison used locally resampled T1 images and the original label grids. Hippocampus combined the [Winterburn subfields](https://doi.org/10.1016/j.neuroimage.2013.02.003). The [amygdala labels](https://doi.org/10.1016/j.biopsych.2014.06.018) follow the [Entis protocol](https://doi.org/10.1016/j.neuroimage.2011.12.073). The [Tullo atlas](https://doi.org/10.1038/sdata.2018.107) supplied manually corrected pallidal and thalamic transfers. No masks, source scans, subject keys or derived images accompany this report.

The [EADC–ADNI protocol project](https://www.hippocampal-protocol.net/SOPs/index.php) reports certified tracings on 135 ADNI images. The [source instructions](https://www.hippocampal-protocol.net/SOPs/labels.php) distinguish the earlier subset and caution about alignment after format conversion. The corresponding scans would require [ADNI access and data use review](https://adni.loni.usc.edu/data-samples/adni-data/), restricted processing and an overlap assessment. We did not use them.
