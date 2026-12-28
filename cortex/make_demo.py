"""Package a public, non-patient T1 atlas as a demonstration DICOM series.

Usage: python make_demo.py atlas/MNI152_T1.nii.gz template.zip
Only for public templates with permission to redistribute the voxel data.
Building new headers does not anonymize arbitrary images.
"""

from __future__ import annotations

import argparse
import hashlib
from io import BytesIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import nibabel as nib
import numpy as np
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, MRImageStorage, generate_uid
from pydicom.valuerep import format_number_as_ds


_TEMPLATE_SHA256 = "421a10e872fd6cadae7f61d358dffbcc1795a497d61ee76c5dda2503e1a1e9e6"
_MNI_COPYRIGHT = (
    "Copyright (C) 1993–2004 Louis Collins, McConnell Brain Imaging Centre, "
    "Montreal Neurological Institute, McGill University."
)
_MNI_NOTICE = (
    _MNI_COPYRIGHT
    + """

This demonstration uses the Nilearn distribution of the public 1 mm
ICBM 152 T1 2009a population template. It is an average across individuals.
New educational DICOM headers and lossless integer encoding were applied.
No clinical diagnosis or individual outcome is associated with this template.

McGill permits copying, modification and redistribution for any purpose
without a fee when the copyright notice is retained in every copy. No
warranty is offered. The authors disclaim liability for loss or injury.
Terms and source: https://nist.mni.mcgill.ca/icbm-152-nonlinear-atlases-2009/
Nilearn: https://nilearn.github.io/stable/modules/generated/nilearn.datasets.load_mni152_template.html
Fonov et al. (2009) https://doi.org/10.1016/S1053-8119(09)70884-5
Fonov et al. (2011) https://doi.org/10.1016/j.neuroimage.2010.07.033
"""
)


def _encode(data):
    """Preserve integer intensity samples exactly; otherwise use 16-bit linear encoding."""
    lo, hi = float(data.min()), float(data.max())
    if not np.isfinite([lo, hi]).all() or hi <= lo:
        raise ValueError("The template must contain finite contrast.")
    if lo >= 0 and hi <= 65535 and np.array_equal(np.rint(data), data):
        return data.astype("<u2"), 1.0, 0.0
    slope = (hi - lo) / 65535.0
    encoded = np.rint((data.astype(float) - lo) / slope)
    return np.clip(encoded, 0, 65535).astype("<u2"), slope, lo


def make_demo(template, output):
    """Return slice count. The generated archive contains no copied NIfTI header fields."""
    with Path(template).open("rb") as f:
        mni = hashlib.file_digest(f, "sha256").hexdigest() == _TEMPLATE_SHA256
    img = nib.as_closest_canonical(nib.load(template))
    if len(img.shape) != 3 or min(img.shape) < 2 or np.prod(img.shape) > 64_000_000:
        raise ValueError("Expected a finite 3D anatomical template.")
    if img.header.get_xyzt_units()[0] not in {"mm", "unknown"}:
        raise ValueError("The template coordinates must be in mm.")
    data, slope, intercept = _encode(img.get_fdata(dtype=np.float32))
    # DICOM coordinates are LPS. Reverse the canonical x and y array axes as
    # well, so a standard RAS template has conventional axial radiology rows.
    lps = np.diag([-1.0, -1.0, 1.0, 1.0]) @ img.affine
    cols, rows, depth = data.shape
    origin = (lps @ [cols - 1, rows - 1, 0, 1])[:3]
    directions = lps[:3, :3] @ np.diag([-1.0, -1.0, 1.0])
    dx, dy, dz = np.linalg.norm(directions, axis=0)
    unit = directions / [dx, dy, dz]
    if not np.allclose(unit.T @ unit, np.eye(3), atol=1e-5):
        raise ValueError("A sheared template needs an orthogonal resampling first.")

    def fmt(xs):
        return [format_number_as_ds(float(x)) for x in xs]

    ds = Dataset()
    ds.file_meta = FileMetaDataset()
    ds.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds.SOPClassUID = MRImageStorage
    ds.SeriesInstanceUID, ds.StudyInstanceUID, ds.FrameOfReferenceUID = [
        generate_uid() for _ in range(3)
    ]
    ds.SeriesNumber, ds.AcquisitionNumber = 1, 1
    ds.Modality, ds.BodyPartExamined = "MR", "HEAD"
    ds.PatientName = ds.PatientID = ds.PatientBirthDate = ds.PatientSex = ""
    ds.StudyID = ds.StudyDate = ds.StudyTime = ds.AccessionNumber = ""
    ds.ReferringPhysicianName = ds.PositionReferenceIndicator = ""
    ds.PatientIdentityRemoved, ds.BurnedInAnnotation = "YES", "NO"
    ds.DeidentificationMethod = "Public atlas template. New demonstration headers."
    ds.SeriesDescription = "T1 template demo - educational use only"
    ds.ImageType = ["DERIVED", "SECONDARY", "OTHER"]
    ds.Manufacturer = "Template demonstration"
    ds.ScanningSequence, ds.SequenceVariant = "RM", "NONE"
    ds.MRAcquisitionType = "3D"
    ds.ScanOptions = ds.EchoTime = ds.EchoTrainLength = ""
    ds.RepetitionTime = ds.PatientPosition = ds.AcquisitionDate = ds.AcquisitionTime = ""
    ds.ContentDate = ds.ContentTime = ""
    ds.Rows, ds.Columns, ds.SamplesPerPixel = rows, cols, 1
    ds.BitsAllocated, ds.BitsStored, ds.HighBit = 16, 16, 15
    ds.PixelRepresentation = 0
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.RescaleSlope, ds.RescaleIntercept = fmt([slope, intercept])
    ds.RescaleType = "US"
    ds.ImageOrientationPatient = fmt(np.r_[unit[:, 0], unit[:, 1]])
    ds.PixelSpacing = fmt([dy, dx])
    ds.SliceThickness, ds.SpacingBetweenSlices = fmt([dz, dz])
    with ZipFile(output, "w", compression=ZIP_DEFLATED, compresslevel=6) as z:
        if mni:
            ds.SpecificCharacterSet = "ISO_IR 192"
            ds.ImageComments = _MNI_COPYRIGHT
            z.writestr("MNI-CREDITS.txt", _MNI_NOTICE.encode("utf-8"))
        for k in range(depth):
            ds.SOPInstanceUID = generate_uid()
            ds.file_meta.MediaStorageSOPInstanceUID = ds.SOPInstanceUID
            ds.InstanceNumber = k + 1
            ds.ImagePositionPatient = fmt(origin + k * directions[:, 2])
            ds.PixelData = data[::-1, ::-1, k].T.tobytes()
            buf = BytesIO()
            ds.save_as(buf, enforce_file_format=True)
            z.writestr(f"Template/slice_{k + 1:04d}.dcm", buf.getvalue())
    return depth


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("template", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    print(f"Wrote {make_demo(args.template, args.output)} template slices.")
