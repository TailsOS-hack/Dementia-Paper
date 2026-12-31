# WHV-V4 · Stored spacing across three T1 protocols

**31 December 2026 UTC.** The geometry rule stopped all 97 coarse acquisitions before the first resampling step. It allowed each of the 11 finer acquisitions to reach that step. This experiment stopped there.

| Protocol in the [Leiden release](https://doi.org/10.5281/zenodo.20281403) | Nominal through-plane resolution | Structural T1 headers | Stopped | Reached display-grid step |
|---|---:|---:|---:|---:|
| 64 mT | 5 mm | 86 | 86 | 0 |
| 3 T, lower resolution | 5 mm | 11 | 11 | 0 |
| 3 T, higher resolution | 1 mm | 11 | 0 | 11 |

The 3 T entries form 11 lower/higher pairs by release folder. Every such pair changed from stopped to allowed. The study does not isolate a field-strength effect. The comparison uses different acquisition protocols within the same field strength. Scan quality, model predictions and independent diagnostic accuracy were never assessed.

## What was counted

The [plan](portable-resolution.md) preceded the archive transfer. The public descriptor reports 86 low-field sessions in 66 volunteers. We found all 86 structural T1 entries across **65 distinct low-field subject directories**. We cannot reconcile the volunteer total from the selected metadata. Folder count cannot establish the number of unique people. We used sessions, retained repeats and made no attempts to infer identity, align participants across sources or resolve eligibility from images.

The provider’s file length and checksum agreed. No structural series was selected by geometry. No localizer, other sequence or participant image was opened for analysis. The two readers obtained only the 348-byte NIfTI-1 headers of the structural T1 entries. They agreed on the selected entries, dimensions, units, spacing, orientation, available transforms and entry results. None had missing, invalid or contradictory geometry under the specified check.

## How to repeat the check

After reviewing the [source terms](portable-resolution.md), place the original version 5 ZIP at `$STUDY/leiden-resolution/source.zip` in a private directory outside the repository. Do not extract it. From this checkout with the research environment installed, run

```sh
python -m cortex.study.portable_audit "$STUDY"
python -m pytest -q tests/whole_volume/test_portable_release.py
```

The [first reader](../../cortex/study/portable_release.py) uses NiBabel. In the [independent implementation](../../cortex/study/portable_audit.py) a byte parser constructs a quaternion rotation and a separate matrix from spatial rows. When both transforms are present the maximum displacement over the eight voxel-center corners must be at most 0.02 mm. The methods use the stored sampling grid. The real [first-stage condition](../../cortex/scan.py) runs on zeros with the corresponding geometry. A sentinel stops execution before display-grid resampling. A second calculation checks all three dimensions and spacings. Only aggregate counts and code versions are written locally. The [six synthetic tests](../../tests/whole_volume/test_portable_release.py) include 12 endian and boundary subtests, absent transforms, oblique scans, changed handedness, disagreeing corners, selection errors and truncated headers.

**Scope.** These stored grids happened to distinguish the three specified protocols. Closely spaced centers can occur in overlapping or interpolated thick sections. The [separate reader experiment](series-resolution.md) showed why an additional DICOM thickness check is necessary. Passing either check cannot confirm that a scan contains a complete brain.
