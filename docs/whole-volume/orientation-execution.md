# Reproducing the orientation and release checks

The [engineering protocol](orientation-challenge.md) defines the challenges. They supplement the [published reader and worker checks](dicom-evidence.md). Do not attach an external clinical test dataset or use the program to decide which weights, cutoff or series to keep.

## Synthetic tests

The [fixture generator](../../cortex/study/frame_fixture.py) uses a synthetic translation, fictional headers, no original dates and newly generated instance identifiers. Classic MR files enter an in-memory ZIP in file order. Enhanced MR frames use per-frame positions. The last format stores values after subtracting 32,768 and supplies the inverse transformation on each frame. This is an encoding test. It does not imply that every MR acquisition is an integer image.

Each of 96 small synthetic examples includes both unsigned extrema and a position-dependent signal in a non-cubic volume. Reconstruct every voxel a second time by its integer coordinates. Verify native array order, display-direction signs, right-handedness, corners and metadata. The separate sensitivity calculation constructs the intersection of a unit interval with each model cell in millimeters. Divide by cell width on each axis, pull a model gradient back through the three matrices and take absolute values only after contributions at each source voxel have added. Normalize over the entire masked volume before computing plane totals.

Run the first two tests in the study Python environment.

```sh
python -Werror::RuntimeWarning -m unittest discover -s tests/whole_volume -p 'test_frame_*.py'
```

The [release audit](../../cortex/study/frame_audit.py) has a separate synthetic mode for the privately built application. Check the trusted local application signature, resource list and sources before running code from a package. Use a copy of the same verified app build throughout. Set `APP` to its absolute path. The working directory is the repository root.

```sh
umask 077
codesign --verify "$APP"
"$APP/Contents/Resources/runtime/bin/python3.12" -I -B -Werror::RuntimeWarning \
  cortex/study/frame_audit.py --synthetic
```

Use the 1.8 candidate (build 12) with the matching source. This comparison writes to a fresh audit directory to preserve the earlier records through [1.7 build 11](https://github.com/TailsOS-hack/Dementia-Paper/tree/4377c744939d312ac47fb1ec2e56e6ed9e6fced6). Keep separate outputs for each distinct build or change in the test software.

This mode constructs asymmetric artificial labels and intensity values on a 132 × 136 × 140 grid. It exercises the sealed E model and the app’s preparation, explanation, sensitivity, display and decision code in all four formats. It has no path to a participant, no source images and no real decision. The valid synthetic pattern has a period of 149, longer than the longest grid edge. An earlier pattern with period 57 created exact copies of varying planes across the center of the object. The [test suite](../../tests/whole_volume/test_frame_audit.py) keeps that input as a negative control for each of the same four representations. The reader must withhold reconstruction for that control. The valid input must reach the numerical comparison.

The package and weights are private. Package availability and access are separate from repository access.

## Restricted engineering comparison

Only the authorized historical development study may enter this command. Set `STUDY` to a private root containing the original verified caches, fitted weights and separate selection receipt, calibration deletion descriptor and previously generated historical validation summary and attribution arrays.

```sh
"$APP/Contents/Resources/runtime/bin/python3.12" -I -B -Werror::RuntimeWarning \
  cortex/study/frame_audit.py --study "$STUDY"
```

The program verifies the runtime, package version, hashes for the 35 declared resources, import paths for numerical and application libraries, code identity and the sealed training and evaluation records. It checks the exact byte representations of the previous signed and member maps on the eleven reused inputs. For each training volume, it confirms the original pixels, tissue mask, tensor and projection. Only then does it pass the three allocated representations to the decoder. It recovers the original 1 mm image before applying the saved segmentation.

Each successful representation must retain the original set of displayable maps. A map with no positive support can legitimately be absent. An unexplained calculation failure cannot substitute for an absent map. A disagreement stops the command. The private output contains no re-encoded images. Record and investigate the failure before any scientific interpretation. On an interrupted run the program can resume complete sets of three under the same input and method digests.

The orientation replay checks predictions and the original and alternative display maps. The separate [packaged worker comparison](dicom-evidence.md) reruns segmentation on two training images and checks the [per-scan intervention experiment](map-intervention.md), including its block coordinates. Keep the two denominators separate.

These tests sample one pipeline with known inputs. They cannot verify a scanner’s metadata, guarantee data privacy, establish performance across disease populations or validate the trained labels. An exact repetition of an incorrect prediction remains incorrect.
