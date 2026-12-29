# WHV-L1 · image and duplicate checks

[Development allocation and permissions](brainlat-development.md). Recorded after inspecting the release tables and sample image headers, during acquisition, before anatomical estimation, training or score analysis on these data.

## Image identity

Verify the fixed roster, mapping, three table digests, notice and complete session-archive manifest. Inspect both the updated and older T1 paths when present. Check the byte count and published digest of the container, its member list and T1 checksums. Store a receipt per archive privately. Require identical source participant stems in the two T1 filenames and folders. Use the same removal of header text and extensions for all images. Reject a discrepancy between the sanitized files. Retain counts of exact compressed-byte matches separately. Keep only the cleaned T1 image locally.

Compute exact canonical float32 pixel digests on every available AD/CN image. Compare with the 2,532 authorized acquisitions in the existing [technical audit](../../cortex/study/norm_audit.py) using stored signatures, including the Besga development cases. Also check source object digests. Flag every member of a collision within the new release and quarantine any candidate matching an earlier acquisition. Never open historical or prospective external tests. Exact checks cannot detect a repeat visit, a resampled copy or every kind of duplicate enrollment. They cannot establish consent or independence.

## Technical criteria

The released T1 images are three-dimensional NIfTI volumes. Their stored planes can differ from the original DICOM acquisition order. Analyze every stored plane. Keep the released frame and a common physical coordinate convention. Check units, orthogonality, both transforms, dimensions and scale before estimating anatomy. Require millimeter units, positive coded sform or qform and agreement of the two decoded affines within 0.02 mm including the fallback when just one is coded. Report the single-coded category. This allows the documented aligned-frame cases while detecting ambiguities. An sform alone does not demonstrate native acquisition or registration quality.

Nine planned records have real-component or real-acquisition tags and lack the standard 3D acquisition entry. Treat them as unsupported for the magnitude-image workflow. Keep them in the planned center and class denominators, without replacing them. One contributing center lacks scanner metadata throughout. Retain its conventional T1 files under the geometric and contrast screens. Unknown scanner, field and demographic categories stay unknown. Other missing fields cannot be recovered from the MRI.

For inputs that pass this screen apply the untouched Cortex 1 mm segmentation and original-space foreground checks. Record any failures separately. Verify coverage in the stored stack and positivity of the foreground contribution on **all three** stored axes. Check that the ten integrated channels, anatomy fractions and geometric support are finite and agree with direct counts. Use the original development method for the 32 Besga training cases. Never process the historical validation images in a training or calibration loop. Do not train a center-specific fallback.

## Replication

Use the public collection only where authorized, outside the checkout, in a private study directory. The [source verifier](../../cortex/study/brainlat_release.py) pins the collection revision and three tables. Its metadata mode downloads only the manifest, tables and license. The separate fetch mode obtains the 404 session containers, about 16.3 GB. It ignores non-T1 members and writes a cleaned T1 and receipt for each verified record. Verify mode works offline. Sensitive work products include the table files, member names, logs, receipts, all original and processed data, and estimates, even when the source itself is public.

```sh
python -m cortex.study.brainlat_release "$STUDY/bl-development" metadata
python -m cortex.study.brainlat_release "$STUDY/bl-development" fetch
python -m cortex.study.brainlat_release "$STUDY/bl-development" verify
python -m cortex.study.brainlat_audit "$STUDY"
python -m cortex.study.brainlat_prepare "$STUDY"
```

The first retrieval used a local intake script with the same release, archive checks, selection, text removal and saved receipt format. The repository verifier checks those records without redownloading the scans. Keep private records immutable after locking.
