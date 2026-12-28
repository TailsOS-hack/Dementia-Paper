# Source-plane sensitivity · WHV-S1

**Status** Post hoc, after the pilot results and attribution controls. The following analysis was specified before computing per-plane derivatives. Use it to distinguish complete geometric support from local sensitivity of the score. It cannot select, replace, refit or recalibrate any model. It uses only the historical development partition.

## Question

What fraction of acquired brain-bearing source planes can affect the locked AD score through the direct T1 intensity channel, with normalization constants, segmentation and geometry held fixed? Where is that sensitivity concentrated? Do not interpret a large derivative as evidence of a lesion. This question excludes a change in segmentation or the nonlinear clipping and estimation of normalization constants.

Let the calibrated output be p, the normalized masked T1 signal be u and the reduction to the model grid be P. Compute the input gradient with respect to the reduced intensity channel. Multiply it by the transpose of P to recover the linearized sensitivity of p to u, at native acquisition coordinates. Use the identical interval widths and the same eight-subcell oblique rule as the forward pass. A resampled visualization alone is insufficient. Check equality of the replayed score and a dot-product identity on the actual estimated tissue mask.

1. Primary engineering check uses E on the 11 validation inputs. Repeat as a separate descriptive check on the 32 training inputs. Also compute paired values for A, B, C and D. The native-depth control N has its own grid and is outside this comparison.
2. Count original frames with tissue and those with nonzero derivative mass above 1e-12, using the sum of absolute derivatives within each frame. This is a numerical floor, without biological significance. Include zeros in all coverage denominators. Count blank traces and failed checks. Keep the separate geometric coverage measure. Summarize how many of the largest-mass frames account for 90% of the aggregate L1 norm.
3. Check synthetic rotations, anisotropic spacing, axis flips, aligned and oblique adjoint consistency, vanishing gradients, unused sparse positions and a finite-difference directional derivative. Do not change the underlying model to increase observed sensitivity. Test shuffled DICOM frame order against the directly derived values.
4. The optional app graph shows shares of the absolute intensity derivative summed across pixels, linked to the original frame and the 3D location. A large frame can have more sensitivity just because it contains more brain pixels. Small gradients can coexist with a strong response through estimated tissue volumes. Suppress this panel when a check fails. Retain the main checked research score and the distinct 3D Grad-CAM display when valid.

Report only aggregates publicly after disclosure checks. Never publish native per-frame traces or images. The sensitivity calculation is local and first-order. It cannot prove a clinically meaningful dependency or guarantee the score will change after a finite edit.
