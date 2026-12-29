
# DICOM scope checks in Cortex 1.4

Use an authorized, defaced and de-identified complete original **3D T1 structural brain MRI before any contrast injection**. The research classifier has no validation for post-contrast scans, projections or reformats. Confirm this from the source acquisition, including when tags are absent. The software cannot certify identity removal, a sequence, absence of motion, coverage or eligibility. Keep the original export intact.

## What the reader checks

- The [DICOM contrast module](https://dicom.nema.org/medical/dicom/2026c/output/chtml/part03/sect_C.7.6.4.html) and [contrast usage functional group](https://dicom.nema.org/medical/dicom/2026c/output/chtml/part03/sect_C.7.6.16.2.html) distinguish agent information from frame timing. The reader checks for an agent, a coded agent sequence, timing or dose, administration, detection, an unsupported phase and explicit post-contrast [image or frame type](https://dicom.nema.org/medical/Dicom/current/output/chtml/part03/sect_C.8.16.html). It checks the whole series, including shared and per-frame descriptions.
- A negative detection flag cannot override documented administration. A series can carry agent metadata even for pre-injection frames. Cortex conservatively withholds scoring for the whole series if any such signal is positive or ambiguous. This can withhold a valid input. Empty and missing fields can also fail to reveal a contrast acquisition. No search of filenames, free-text notes or private fields can establish suitability.
- [Volumetric properties and calculation techniques](https://dicom.nema.org/medical/dicom/current/output/chtml/part03/sect_C.8.16.2.html) can identify sampling, distortion and projections. Cortex also checks image and frame codes for explicit localizers, reformats, processing and nonstructural sequences. De-identification or other processing alone may produce a generic derived-image flag. That flag alone cannot establish the image type.
- For [split multi-frame objects](https://dicom.nema.org/medical/dicom/current/output/chtml/part03/sect_C.7.6.16.html), check the common concatenation and source identifiers privately. Require one-based part order, cumulative zero-based offsets and a declared total number of parts or frames. Compare all supplied totals, including the [optional frame count](https://dicom.nema.org/medical/dicom/current/output/chtml/part06/chapter_6.html) at (0020,9168). Explicit and implicit little-endian encodings are exercised. A valid acquisition may lack optional counts. Without a declared endpoint the app withholds volumetric analysis of that split series. These checks cannot establish that an ordinary unsplit stack has its outermost slices.

## What remains available

| If the input passes the existing pixel, privacy and spatial checks | Original frames | 3D MRI | Estimated anatomy, score and map |
|---|---|---|---|
| A single image | Preview | No | No |
| Unsupported projection, non-volume declaration, or unverified split series | Review all available frames | No | No |
| Possible injected contrast, identified reformat, 2D acquisition or another flagged processing type | Yes | Inspection of a coherent volume | No |
| Eligible complete structural acquisition | Yes | Yes | Subject to existing technical checks |

Conflicting evidence takes the more restrictive path before any cached example or network is considered. Unsafe or contradictory geometry, privacy flags and unsupported encodings still stop import. Playback uses spatial order for the available frames. The original panel displays a windowed image intended for qualitative inspection. No header values, identifiers or filenames are included in the fixed warning messages. Never edit the headers to get around a warning. Ask for the correct original acquisition.

## Checking the reader

Use the [manufactured examples](../../tests/whole_volume/test_series_scope.py) with the ordinary Python suite. A verified complete split file must reproduce the unsplit image in reverse file order. Check wrong first offsets, conflicting totals, inconsistent source or part identities, missing pieces, post-contrast evidence on a final frame and multiple agents. Reject scoring on a full-size artificial stack without invoking any network. The [local interface exercise](../../tests/whole_volume/inspection.cjs) checks the same restrictions using invented inputs and the public template. See the [reader results](dicom-evidence.md) for the separate cross-format comparison.

The study’s models, training data, cutoffs and clinical endpoints are unchanged. This is a conservative engineering screen for a local research tool. Its error rates in a clinical service are unknown.
