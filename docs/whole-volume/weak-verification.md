# Rechecking slices with little local intensity response

Use only the authorized four-arm [L1 development study](center-training.md) and the earlier [source audit](center-planes.md). This is a follow-up to the [published activity counts](weak-planes.md). The unaltered E model is evaluated without the participant's contributing group. The new calculations cannot change earlier results. They provide no evidence from clinical test data.

## Reproduction

With the same private study root, exact environment and complete receipts used for the first plane verification, run the following.

```sh
umask 077
python -Werror::RuntimeWarning -m cortex.study.weak_planes "$STUDY"
python -Werror::RuntimeWarning -m cortex.study.weak_verify "$STUDY"
```

The [driver](../../cortex/study/weak_planes.py) checks the selection, missing cases, member scores, captured anatomy and prior results. For each accepted scan [the calculation](../../cortex/study/plane_response.py) retains the original plane sizes and two response profiles. A matched comparison plane may be used more than once within the same scan. Count the distinct plane evaluations separately. A scan in which no plane exceeds the threshold cannot supply a comparison. Keep it in the denominator.

The signed direction maximizes the first-order logit movement subject to a bound on each foreground intensity of the selected plane. This follows by adding the absolute gradient magnitudes. With step size 1/32, the expected first-order change is the sum divided by 32. The empirical half-difference is the output at the positive step minus that at the negative step, divided by two. It has the same units and does not estimate a derivative until divided by the step. The maximum absolute change also counts symmetric movement that a signed difference can hide.

The [replay](../../cortex/study/weak_verify.py) reconstructs the counts and matches from the stored profiles, uses raw weights and functional convolution operators for the selected scans, rebuilds the direction and evaluates both signed changes at two numerical precisions. The two implementations share the frozen inputs, projection routine and tensor library. They cannot rule out a shared error. Double precision starts from the stored working-precision weights and input. It cannot recover information discarded in the original acquisition or earlier processing.

## Synthetic controls

[Tests](../../tests/whole_volume/test_plane_response.py) cover zeros, responses at the floor, reused planes, no comparator, saturation, missing inputs and altered receipts. Small asymmetric volumes cover aligned, permuted, flipped and oblique grids. A separate test exercises the actual E architecture with random weights and a known saturated output. All generated study data, including any measurements from one slice or scan, stay in the private study directory.
