# Preparing the matched cortical inputs

Follow [WHV-L18](cortical-study.md) and verify [the release quarantine](release-findings.md) before generating any private inputs. The study uses the same authorized local data, with the same access and attribution restrictions as the [three-source development comparison](brainlat-development.md). The [cortical model and its license](../../cortex/fine/README.md) are separate from the development data. No network download is performed here.

```sh
python -Werror::RuntimeWarning -m cortex.study.cortical_input "$STUDY"
python -Werror::RuntimeWarning -m cortex.study.cortical_audit "$STUDY"
```

The [builder](../../cortex/study/cortical_input.py) recreates the prior display grid and the 10-channel tensor. A new scan uses its stored display-image digest. The original pilot uses its immutable same-grid training cache. The builder verifies the source image, labels, geometry and reconstructed model input before deriving regional measurements. A failed or disputed record cannot enter this procedure. Save the measured cortical map, projected field and receipts only in the protected study directory. A restart checks completed entries before skipping them.

The [audit](../../cortex/study/cortical_audit.py) looks up each region by its name, checks both hemispheres, reassigns display labels at the native cortical centers and counts voxels in each region. It independently scatters the selected voxels onto the model grid using individual overlaps or eight subcells per voxel. It checks the entire spatial field against the stored array. It repeats new quality failures. It does not independently label the anatomy or establish segmentation accuracy. The [tests](../../tests/whole_volume/test_cortical_input.py) include missing regions, a hemisphere swap, a shifted field with the same mean, wrong parent labels, anisotropic geometry, obliquity, corruption and rejected inputs.
