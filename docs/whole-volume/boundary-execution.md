# Reproducing the scan-boundary analysis

Use this procedure with the [L8 plan](boundary-study.md) and a verified [whole-volume development archive](center-planes.md). The only additional segmentation calls are for acquisitions already rejected at the margin stage. The analysis does not generate research predictions or new decisions for any participant.

## Execution

```sh
umask 077
python -Werror::RuntimeWarning -m cortex.study.boundary_study "$STUDY" accepted
python -Werror::RuntimeWarning -m cortex.study.boundary_study "$STUDY" margin
python -Werror::RuntimeWarning -m cortex.study.boundary_study "$STUDY" report
python -Werror::RuntimeWarning -m cortex.study.boundary_check "$STUDY"
```

The two measurement commands can run separately using the same method. Complete both before building the report. Do not mix files from different runs. Keep the study folder private, including face histograms, record indices and geometry. The script will reject unverified acquisitions, links in the result directory, a change of rejection reason or an inconsistent manifest. If interrupted, the same command can continue from a valid record. Do not proceed after a verification failure without investigating.

- [Observation](../../cortex/study/boundary_study.py) verifies the source manifest and label receipts. An accepted record must have the archived estimated anatomy. A margin record must have passed intake and produce the same warning in the original geometry check after a fresh segmentation. Other exclusions contribute only to the flow table.
- [Face analysis](../../cortex/study/boundary_loss.py) groups cortex and cerebral white matter together. It keeps cerebellum and brainstem separate, assigns ventricles and cerebrospinal fluid to the fluid group and puts other labels in a residual group. The dominant group is the largest by area on that face. This can be a plurality. Report a tie when multiple faces share the maximum area or multiple categories share the largest count. Directions use the nearest cardinal axis in the internal superior, anterior, right coordinate system. For oblique fields they are approximate.
- The eight regions are the exact [tissue channels](../../cortex/geometry.py). Their coverage is measured on every flagged face. Intersecting faces can count the same voxel on separate surfaces. Do not add surface areas to infer tissue volume or lesion size.
- The fixed-label challenge removes the minimum integer number of planes to reach each specified loss. The first retained plane forms the reassessed face. No other rule enters this calculation. Remaining labels are held fixed, so the result is conditional on the original segmentation. It cannot measure the quality of segmentation on an incomplete image.
- [The second calculation](../../cortex/study/boundary_check.py) checks class denominators, face histograms and areas, ties, all three reported warning definitions, exact integer loss bounds, minimality, remaining tissue, percentage summaries, direction counts and distributions of warnings per person. It uses recorded intermediate measurements. It shares the original label estimates. Its receipt does not certify those estimates as ground truth.

## Technical verification

The [unit tests](../../tests/whole_volume/test_boundary_loss.py) include all 48 combinations of axis order and direction on an asymmetric accepted field and on a second field with a warning. Additional tests check obliquity, tissue ties, a thin extension that can be lost without a warning, corruption and recovery, a different message on repeat and a private end-to-end rehearsal with simulated records.

The [separate rehearsal](../../tests/whole_volume/boundary_rehearsal.py) calls the real quality function on artificial volumes at isotropic and unequal spacings. For each of six faces it tests the closest whole-pixel count to 180 mm² and the counts immediately below and above it. The two implementations agreed for all 36 fields, including 24 margin warnings. The second calculation verified 216 fixed-label cuts on the 12 accepted fields. The artificial fields are engineering fixtures. They cannot estimate warning performance in a clinic.

```sh
python -Werror::RuntimeWarning -m pytest -q tests/whole_volume/test_boundary_loss.py
PYTHONPATH=. python -Werror::RuntimeWarning tests/whole_volume/boundary_rehearsal.py
```
