# WHV-V5 · Scanner exports of physical calibration objects

**31 December 2026 UTC.** Cortex reconstructed 17 of the 52 multi-image series in this particular collection for inspection. For those 17, a second DICOM implementation reproduced every decoded pixel and the physical geometry. The reader refused 35 series. The other 28 series contained one image each. **None of these objects was used for model inference.**

## Intake and reconstruction

We verified the [planned MR-BIAS revision](phantom-input.md), its license and all 2,412 example objects against the public Git inventory. The three sets each contained one study. They represented two manufacturer labels and classic single-frame MR storage. Series are clustered within those exports. This is a technical test, with no basis for calculating a clinical success rate.

| Set | Image files | Series | Single-plane previews | Reconstructed for inspection | Refused | Planes in reconstructed stacks |
|---|---:|---:|---:|---:|---:|---:|
| A | 532 | 25 | 14 | 8 | 3 | 480 |
| B | 788 | 26 | 14 | 9 | 3 | 736 |
| C | 1,092 | 29 | 0 | 0 | 29 | 0 |
| Total | 2,412 | 80 | 28 | 17 | 35 | 1,216 |

Whole-set imports offered the expected 25, 26 and 29 choices. Reversing the file order preserved every result and refusal reason. All 17 reconstructed series were marked derived or secondary. Fourteen also failed the nominal thickness requirement. In sets A and B, the remaining multi-image series triggered inconsistent orientation or in-plane spacing (three), mixed acquisition or linkage fields (two) and irregular positions (one).

The remaining 29 refusals came from set C. Each carried a negative patient-identity-removal flag. The privacy check applied even though the provider describes these as phantom data. We left the headers unchanged. The result demonstrates the effect of the flag. It does not establish that any particular file contains identifying information or that a different file is anonymous.

## What was independently checked

- The per-object SimpleITK/GDCM reader and Cortex agreed exactly across 79,691,776 values in the 17 stacks. The largest local displacement at volume corners and at intervening plane corners was below 0.000001 mm. These are software coordinate differences. They cannot measure physical scanner calibration error.
- A second replay interleaved file order, changed the archive compression and removed filename extensions. It confirmed status counts and privacy markers. GDCM whole-stack mode reproduced every value in the accepted stacks, with every tested corner within 0.000001 mm.
- The reader refused 17 out of 17 interior-plane deletions and 17 out of 17 duplicated files. It cannot infer how much anatomy lies outside an acquired field of view from this check.
- The experiments stop before resampling, segmentation or prediction. The collection provides no direct scanner-export test of a supported diagnostic acquisition, a multiframe object, a genuine anatomical label or a model score. See the [synthetic reader checks](series-resolution.md) and [separate orientation experiment](orientation-results.md).

## Repetition

Use the [original source archive](https://github.com/JamesCKorte/mrbias/archive/e455051affc56e65157047bb0fe0e07c8299386b.zip) in a private directory outside the checkout. Save it as `$STUDY/phantom-reader/upstream.zip` and limit the parent directory to its owner. Retain the included [license and attribution](https://github.com/JamesCKorte/mrbias/blob/e455051affc56e65157047bb0fe0e07c8299386b/LICENSE). No source code from the downloaded archive runs in this experiment. We used NumPy 2.2.6, pydicom 3.0.1 and SimpleITK 2.5.2. Keep both private receipts and verify them on repetition.

```sh
python -m pytest -q tests/whole_volume/test_phantom.py
python -m cortex.study.phantom_reader "$STUDY"
python -m cortex.study.phantom_audit "$STUDY"
```

The [inventory](../../cortex/study/phantom_source.py) verifies source object bytes and the original reader. [Series tests](../../cortex/study/phantom_reader.py) run in memory. The [plane comparison](../../cortex/study/phantom_geometry.py) and [whole-stack audit](../../cortex/study/phantom_audit.py) briefly stage unchanged phantom files for GDCM in the private directory. No altered exports or individual header fields are saved. The [automated tests](../../tests/whole_volume/test_phantom.py) create only artificial ramps.
