"""Synthetic, deterministic geometry and privacy checks. No patient data needed.

Run from this directory with: python -m unittest -v test_dicom
"""

import contextlib
from copy import deepcopy
import io
import json
import logging
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import nibabel as nib
from nibabel.processing import resample_to_output
import numpy as np
from pydicom import dcmread
from pydicom.dataset import Dataset
from pydicom.uid import (
    generate_uid,
    EnhancedMRImageStorage,
    DeflatedExplicitVRLittleEndian,
    ImplicitVRLittleEndian,
)

from cortex import dicom_io
from cortex.dicom_io import DicomError, SeriesSelectionRequired, load_volume
from cortex.make_demo import make_demo


def group(**kw):
    ds = Dataset()
    for k, v in kw.items():
        setattr(ds, k, v)
    return ds


def save(ds):
    buf = io.BytesIO()
    ds.save_as(buf, enforce_file_format=True)
    return buf.getvalue()


class TestImport(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.nii = self.root / "template.nii.gz"
        self.dcm = self.root / "source.zip"
        # Distinct ramps along all three axes expose flips and transposes.
        self.data = np.arange(7 * 6 * 5, dtype="f4").reshape((7, 6, 5))
        self.affine = np.diag([1.5, 1.5, 1.5, 1.0])
        self.affine[:3, -1] = [-7.5, -9.0, -4.5]
        self.documents = self.generate(self.data, self.affine)
        self.changed = self.root / "changed.zip"

    def generate(self, values, affine):
        nib.save(nib.Nifti1Image(values, affine), self.nii)
        make_demo(self.nii, self.dcm)
        with zipfile.ZipFile(self.dcm) as z:
            docs=[dcmread(io.BytesIO(z.read(f))) for f in z.namelist()]
        # These invented ramps exercise the strict original-acquisition API.
        # Separately test that the educational atlas exporter marks derivatives.
        with zipfile.ZipFile(self.dcm,'w',compression=zipfile.ZIP_DEFLATED) as z:
            for index,d in enumerate(docs):
                self.assertEqual(d.ImageType[:2],['DERIVED','SECONDARY'])
                d.ImageType=['ORIGINAL','PRIMARY','M']
                z.writestr(f'ramp/{index}.dcm',save(d))
        return docs

    def test_derivative_is_view_only(self):
        example=self.root/'derived.zip'
        make_demo(self.nii,example)
        self.assertEqual(dicom_io.read_scan(example)[2]['inspection'],['derived'])
        with self.assertRaises(DicomError):
            load_volume(example)

    def write(self, docs=None, extra=None):
        with zipfile.ZipFile(self.changed, "w", compression=zipfile.ZIP_DEFLATED) as z:
            for i, ds in enumerate(self.documents if docs is None else docs):
                z.writestr(f"sub/{i}", save(ds))
            for k, v in (extra or {}).items():
                z.writestr(k, v)
        return self.changed

    def test_upload_with_no_suffix(self):
        dest = self.root / "scan"
        dest.write_bytes(self.dcm.read_bytes())
        np.testing.assert_array_equal(load_volume(dest)[0], self.data.T)
        dest.write_bytes(save(self.multiframe()))
        np.testing.assert_array_equal(
            load_volume(dest)[0], self.data.T * 2 + np.arange(4, -1, -1)[:, None, None]
        )

    def test_directory_and_zip(self):
        vol, step, meta = load_volume(self.dcm)
        self.assertEqual(step, 1.5)
        self.assertTrue(vol.flags.c_contiguous)
        self.assertEqual(vol.dtype, np.dtype("float32"))
        np.testing.assert_array_equal(vol, self.data.T)
        self.assertEqual(meta["shape_zyx"], [5, 6, 7])
        folder = self.root / "images"
        (folder / "sub").mkdir(parents=True)
        (folder / "LICENSE").write_bytes(b"This sidecar is not DICOM.")
        for i, ds in enumerate(self.documents[::-1]):
            ds.InstanceNumber = i + 1
            ds.file_meta.TransferSyntaxUID = ImplicitVRLittleEndian
            (folder / "sub" / f"{i}.dcm").write_bytes(save(ds))
        np.testing.assert_array_equal(load_volume(folder)[0], self.data.T)

    def test_oblique_non_square_pixels(self):
        theta = 0.28
        c, s = np.cos(theta), np.sin(theta)
        rot = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
        a = self.affine.copy()
        a[:3, :3] = rot @ np.diag([0.875, 1.625, 2.25])
        docs = self.generate(self.data, a)
        thick = self.write(docs[::-1])
        native, frame, meta = dicom_io.read_scan(thick)
        self.assertTrue(meta["oblique"])
        self.assertIn("thickness", meta["inspection"])
        np.testing.assert_allclose(meta["source_spacing_mm"], [0.875, 1.625, 2.25], atol=2.0e-6)
        # make_demo reverses the two in-plane axes to store DICOM LPS pixels.
        np.testing.assert_array_equal(native, self.data[::-1, ::-1, :].T)
        np.testing.assert_allclose(np.linalg.norm(frame[:3,:3], axis=0), [2.25,1.625,.875], atol=2.0e-6)
        with self.assertRaises(DicomError):
            load_volume(thick)
        a[:3, :3] = rot @ np.diag([0.875, 1.625, 1.875])
        docs = self.generate(self.data, a)
        vol, _, meta = load_volume(self.write(docs[::-1]))
        self.assertTrue(meta["oblique"])
        np.testing.assert_allclose(meta["source_spacing_mm"], [0.875, 1.625, 1.875], atol=2.0e-6)
        exp = resample_to_output(
            nib.load(self.nii), voxel_sizes=(1.5,) * 3, order=1, mode="constant", cval=0
        )
        np.testing.assert_allclose(vol, exp.get_fdata().T, atol=0.001)

    def test_sagittal_acquisition(self):
        # Slice planes advance rightward, with columns anterior and rows superior.
        for k, ds in enumerate(self.documents):
            ds.ImagePositionPatient = [-1.5 * k, 0, 0]
            ds.ImageOrientationPatient = [0, -1, 0, 0, 0, 1]
            ds.PixelData = np.ascontiguousarray(self.data[:, :, k].T, dtype="<u2").tobytes()
        got, _, _ = load_volume(self.write(self.documents[::-1]))
        np.testing.assert_array_equal(got, self.data.transpose(1, 0, 2))

    def test_signed_and_rescale(self):
        for ds in self.documents:
            ds.PixelRepresentation = 1
            ds.PixelData = (np.frombuffer(ds.PixelData, dtype="<i2") - 120).tobytes()
            ds.RescaleSlope = 2.5
            ds.RescaleIntercept = -11
        got, _, _ = load_volume(self.write())
        np.testing.assert_array_equal(got, (self.data.T - 120) * 2.5 - 11)
        self.assertLess(got.min(), -255)

    def test_padding_and_blank(self):
        for ds in self.documents:
            ds.RescaleIntercept = 7.0
            ds.add_new(0x00280120, "US", 0)
        vol, _, _ = load_volume(self.write())
        self.assertEqual(vol[0, 0, 0], 0.0)
        self.assertEqual(vol[1, 2, 3], self.data.T[1, 2, 3] + 7.0)
        for ds in self.documents:
            ds.PixelData = b"\0" * len(ds.PixelData)
        with self.assertRaises(DicomError):
            load_volume(self.write())

    def multiframe(self):
        ds = deepcopy(self.documents[0])
        ds.SOPClassUID = ds.file_meta.MediaStorageSOPClassUID = EnhancedMRImageStorage
        ds.NumberOfFrames = len(self.documents)
        ds.SharedFunctionalGroupsSequence = [
            group(
                PlaneOrientationSequence=[
                    group(ImageOrientationPatient=ds.ImageOrientationPatient)
                ],
                PixelMeasuresSequence=[
                    group(PixelSpacing=ds.PixelSpacing, SliceThickness=ds.SliceThickness)
                ],
            )
        ]
        ds.PerFrameFunctionalGroupsSequence = [
            group(
                PlanePositionSequence=[group(ImagePositionPatient=src.ImagePositionPatient)],
                PixelValueTransformationSequence=[group(RescaleSlope=2.0, RescaleIntercept=i)],
            )
            for i, src in enumerate(self.documents[::-1])
        ]
        data = b"".join(src.PixelData for src in self.documents[::-1])
        for attr in (
            "ImagePositionPatient",
            "ImageOrientationPatient",
            "PixelSpacing",
            "SliceThickness",
            "RescaleSlope",
            "RescaleIntercept",
            "SpacingBetweenSlices",
        ):
            delattr(ds, attr)
        ds.PixelData = data
        return ds

    def test_enhanced_mr_positions_and_scaling(self):
        ds = self.multiframe()
        path = self.root / "volume.dcm"
        path.write_bytes(save(ds))
        v, _, _ = load_volume(path)
        np.testing.assert_array_equal(v, self.data.T * 2 + np.arange(4, -1, -1)[:, None, None])
        ds.PerFrameFunctionalGroupsSequence.pop()
        path.write_bytes(save(ds))
        with self.assertRaises(DicomError):
            load_volume(path)

    def test_reject_mixed_frame_contrast(self):
        ds = self.multiframe()
        ds.PerFrameFunctionalGroupsSequence[3].MRImageFrameTypeSequence = [
            group(AcquisitionContrast="T2")
        ]
        with self.assertRaisesRegex(DicomError, "contrast"):
            load_volume(self.write([ds]))

    def test_reject_identifiable_or_lossy_export(self):
        ds = self.documents[0]
        for field,value in (('LossyImageCompression','01'),('RecognizableVisualFeatures','YES'),
                            ('BurnedInAnnotation','YES'),('PatientIdentityRemoved','NO')):
            with self.subTest(field=field):
                setattr(ds,field,value)
                with self.assertRaises(DicomError):
                    dicom_io.read_scan(save(ds))
                delattr(ds,field)

    def test_mr_frame_type_and_timing(self):
        for tag,field,value in (('FrameContentSequence','TemporalPositionIndex',2),
                               ('FrameContentSequence','StackID','OtherStack'),
                               ('MREchoSequence','EffectiveEchoTime',4.4),
                               ('MRImageFrameTypeSequence','ComplexImageComponent','PHASE'),
                               ('MRImageFrameTypeSequence','AcquisitionContrast','PROTON_DENSITY'),
                               ('MRImageFrameTypeSequence','AcquisitionContrast','STIR')):
            with self.subTest(field=field,value=value):
                ds=self.multiframe()
                frame=ds.PerFrameFunctionalGroupsSequence[1]
                setattr(frame,tag,[group(**{field:value})])
                with self.assertRaises(DicomError):
                    dicom_io.read_scan(save(ds))

    def test_reject_single_and_discontinuous(self):
        for indexes in [[0], [0, 1, 3, 4], [0, 2, 4], [0, 1, 1, 2, 3, 4]]:
            with self.subTest(indexes=indexes), self.assertRaises(DicomError):
                load_volume(self.write([self.documents[n] for n in indexes]))
        self.documents[1].ImagePositionPatient = self.documents[0].ImagePositionPatient
        with self.assertRaisesRegex(DicomError, "Duplicate slice"):
            load_volume(self.write())

    def test_native_frames_and_multiframe(self):
        from cortex.geometry import display_grid
        for source in (self.write(self.documents[::-1]),self.dcm):
            raw,aff,meta=dicom_io.read_scan(source)
            self.assertEqual(raw.shape,self.data.T.shape)
            np.testing.assert_array_equal(display_grid(raw,aff,1.5)[0],self.data.T)
            self.assertTrue(meta["confirmed_3d"])
            self.assertFalse(meta["flat"])
        raw,aff,meta=dicom_io.read_scan(self.write([self.multiframe()]))
        self.assertEqual(meta["slices"],5)
        np.testing.assert_array_equal(display_grid(raw,aff,1.5)[0],
                                      self.data.T*2+np.arange(4,-1,-1)[:,None,None])

    def test_single_for_preview_only(self):
        ds=self.documents[0]
        del ds.ImagePositionPatient
        array,frame,meta=dicom_io.read_scan(self.write([ds]))
        self.assertEqual(array.shape,(1,6,7))
        self.assertTrue(meta["flat"])
        self.assertIsNone(frame)

    def test_reject_identity_and_echo_change(self):
        self.documents[0].PatientID="DIFFERENT"
        with self.assertRaisesRegex(DicomError,"Mixed"):
            dicom_io.read_scan(self.write())
        self.documents[0].PatientID=""
        self.documents[0].EchoNumbers=2
        with self.assertRaisesRegex(DicomError,"Mixed"):
            dicom_io.read_scan(self.write())

    def test_rle(self):
        from pydicom.uid import RLELossless
        for image in self.documents:
            image.compress(RLELossless)
        np.testing.assert_array_equal(load_volume(self.write())[0],self.data.T)

    def test_reject_bad_header_and_pixels(self):
        cases = dict(
            ImagePositionPatient=[1, 2, 3],
            ImageOrientationPatient=[0, 1, 0, 1, 0, 0],
            SliceThickness=0.8,
            PixelSpacing=[2, 4],
            Rows=2001,
            PixelData=b"\x00\x00",
            FrameOfReferenceUID=generate_uid(),
            HighBit=12,
            PhotometricInterpretation="RGB",
            BurnedInAnnotation="YES",
            RescaleSlope=0,
        )
        for name, value in cases.items():
            with self.subTest(field=name):
                ds = self.documents[2]
                old = getattr(ds, name)
                setattr(ds, name, value)
                with self.assertRaises(DicomError):
                    load_volume(self.write())
                setattr(ds, name, old)

    def test_reject_missing_geometry_and_shift(self):
        ds = self.documents[2]
        pos = ds.ImagePositionPatient
        del ds.ImagePositionPatient
        with self.assertRaises(DicomError):
            load_volume(self.write())
        ds.ImagePositionPatient = [float(pos[0]) + 0.5, pos[1], pos[2]]
        with self.assertRaisesRegex(DicomError, "drift"):
            load_volume(self.write())

    def test_no_unbounded_resampling(self):
        with (
            patch.object(dicom_io, "MAX_SIDE", 4),
            self.assertRaisesRegex(DicomError, "field of view"),
        ):
            load_volume(self.dcm)
        with (
            patch.object(dicom_io, "MAX_INPUT_VOXELS", 10),
            self.assertRaisesRegex(DicomError, "voxel limit"),
        ):
            load_volume(self.dcm)

    def test_series_selection_and_header_privacy(self):
        secret = "EXAMPLE_PRIVATE_LABEL"
        for ds in self.documents:
            ds.PatientName = secret
            ds.SeriesDescription = secret
        alt = self.generate(self.data + 1500, self.affine)
        path = self.write(self.documents + alt)
        with self.assertRaises(SeriesSelectionRequired) as caught:
            load_volume(path)
        choices = caught.exception.choices
        self.assertEqual(len(choices), 2)
        self.assertNotIn(secret, json.dumps(choices))
        for i, entry in enumerate(choices):
            v, _, meta = load_volume(path, entry["id"])
            np.testing.assert_array_equal(v, self.data.T + 1500 * i)
            self.assertNotIn(secret, json.dumps(meta))
            self.assertNotIn(ds.SeriesInstanceUID, json.dumps(meta))
        with self.assertRaises(DicomError):
            load_volume(path, "unknown")

    def test_zip_boundaries_and_no_extraction(self):
        for unknown in ["../escaped", "/rooted", r"..\escaped", r"C:\escaped"]:
            with self.subTest(name=unknown), self.assertRaises(DicomError):
                load_volume(self.write(extra={unknown: b"x"}))
        self.assertFalse((self.root / "escaped").exists())
        with self.assertRaisesRegex(DicomError, "compression"):
            load_volume(self.write(extra={"padding": bytes(2 * 1024**2)}))
        with patch.object(dicom_io, "MAX_ENTRIES", 2), self.assertRaises(DicomError):
            load_volume(self.dcm)
        with self.assertRaises(DicomError):
            load_volume(self.write(extra={"corrupt.dcm": b"Inadequate"}))

    def test_no_logging_of_invalid_headers(self):
        marker = "SENSITIVE_EXAMPLE"
        logger = logging.getLogger("pydicom")
        output = io.StringIO()
        stream = logging.StreamHandler(output)
        logger.addHandler(stream)
        try:
            path = self.root / (marker + ".dcm")
            path.write_bytes(b"Not an MR file")
            with contextlib.redirect_stderr(output), self.assertRaises(DicomError) as caught:
                load_volume(path)
            self.assertNotIn(marker, str(caught.exception) + output.getvalue())
        finally:
            logger.removeHandler(stream)

    def test_reject_internal_deflated_dataset_before_decode(self):
        self.documents[0].file_meta.TransferSyntaxUID = DeflatedExplicitVRLittleEndian
        with self.assertRaisesRegex(DicomError, "uncompressed"):
            load_volume(self.write())


if __name__ == "__main__":
    unittest.main()
