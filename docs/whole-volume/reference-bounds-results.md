# Stable predictions can coexist with unstable support at individual positions

**WHV-X5, development and scanner repeats.** This exploratory [reference sensitivity analysis](reference-bounds.md) follows [X4](reference-results.md). Participants, scores, decisions and tissue masks stayed fixed. These samples had already been studied. The principal technical estimate uses the separate standard acquisitions in MR-ART.

For each original map we selected the strongest positive tenth of tissue positions for the predicted class. We then varied the placement of the subtraction of each of eight training means, from a common foreground distribution to the distribution of the corresponding tissue. These choices preserve all scores. We evaluated the range of signed values before positive clipping.

## How much of the original area can change sign?

| Sample | People | Usable maps / acquisitions | Sign can reverse | Both directions exceed 1% of peak |
| --- | ---: | ---: | ---: | ---: |
| Historical validation | 11 | 11 / 11 | 74.4% (64.0–84.5%) | 14.2% (7.6–21.9%) |
| ON-Harmony | 20 | 147 / 165 | 45.7% (40.2–51.7%) | 20.8% (17.2–25.7%) |

The first fractions require both signs outside an absolute numerical band of 10⁻¹². The second use a wider band at 1% of the peak absolute signed value within the original foreground. The contrast between columns shows how many possible reversals involve small values. Each percentage is an average over participants. Repeats were averaged within person. Ranges are descriptive 95% percentiles of 10,000 person resamples. The 18 excluded scanner acquisitions failed original processing. Across the entire foreground, the corresponding two fractions averaged 96.6% and 28.9% for validation, and 94.0% and 11.5% for repeats.

## Can one shared choice reverse the average contrast?

At each position a different combination of the eight choices could produce the reversal. For this second question we instead require one common combination for every position and every participant. The contrast is mean signed logit density inside the original highlighted tenth minus its mean in remaining foreground. Units depend on the feature grid and weights. Do not interpret these numbers as changes in clinical probability.

| Sample | Original | Whole foreground | Tissue-specific | Range across shared choices | Mean of scan-wise minima |
| --- | ---: | ---: | ---: | ---: | ---: |
| Historical validation | 113.87 | 110.42 | 17.23 | 10.92 to 116.73 | 4.76 |
| ON-Harmony | 219.76 | 211.28 | 71.29 | 29.20 to 253.37 | 29.20 |

The final column permits a separate minimizing choice per scan, with the same averaging within each person. Both shared minimum average contrasts remained positive. Their resampling ranges were 2.23 to 20.27 for validation and 23.29 to 35.14 for scanner repeats. The original field selected the highlighted area, so this comparison favors that field by design. It does not show that these regions identify disease, or even that perturbing them will change the decision.

## Separate calculation

After observing the first X5 results, we [enumerated every endpoint combination](../../cortex/study/reference_enumeration.py) on the 11 validation inputs using the independent NumPy implementation of E. Its forward pass starts from the same processed arrays and weights and its sign check uses direct summation. The two implementations agreed exactly on the two reported mean reversal fractions across 12,790,016 position and reference combinations. The two shared contrast limits differed by less than 0.000007 in the reported units. The calculation does not add any participants or verify preprocessing on another machine.

To repeat this numerical check in a protected environment, run `python -m cortex.study.reference_enumeration "$PRIVATE"` after the X5 validation step. Retain only reviewed aggregate findings for public use.
