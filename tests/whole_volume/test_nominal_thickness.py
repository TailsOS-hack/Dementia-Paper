"""Nominal section thickness can exceed measured center-to-center spacing."""
from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from pydicom.uid import MRImageStorage, generate_uid, ImplicitVRLittleEndian

from cortex import dicom_io, scene, series_scope
from test_series_scope import bundle, ds, encode, manufactured


def enhanced(values):
    d = manufactured(len(values))
    del d.SharedFunctionalGroupsSequence[0].PixelMeasuresSequence
    for item, value in zip(d.PerFrameFunctionalGroupsSequence,values,strict=True):
        pm = ds(PixelSpacing=[1.,1.2],SpacingBetweenSlices=1.)
        if value is not None:
            pm.SliceThickness = value
        item.PixelMeasuresSequence = [pm]
    return d


def classic(values):
    d = manufactured(len(values))
    raw = d.PixelData
    step = 2*d.Rows*d.Columns
    del d.NumberOfFrames,d.SharedFunctionalGroupsSequence,d.PerFrameFunctionalGroupsSequence
    d.SOPClassUID = d.file_meta.MediaStorageSOPClassUID = MRImageStorage
    d.ImageOrientationPatient = [1,0,0,0,1,0]
    d.SpacingBetweenSlices = 1.
    d.PixelSpacing = [1.,1.2]
    docs = []
    for i,value in enumerate(values):
        v = deepcopy(d)
        v.SOPInstanceUID = v.file_meta.MediaStorageSOPInstanceUID = generate_uid()
        v.ImagePositionPatient = [0,0,i]
        if value is not None:
            v.SliceThickness = value
        v.PixelData = raw[i*step:(i+1)*step]
        docs.append(v)
    return bundle(docs[::-1])


class Thickness(TestCase):
    def check_preview(self, payload, n):
        with patch.object(scene,'isolate') as segmentation, patch.object(scene,'scores') as prediction:
            meta,v = scene.decode(scene.build(payload))
            segmentation.assert_not_called()
            prediction.assert_not_called()
        self.assertEqual(meta['mode'],'view')
        self.assertEqual(meta['source']['inspection'],['thickness'])
        self.assertIn(series_scope.WARNINGS['thickness'],meta['warnings'])
        self.assertFalse(meta['analysis'] or meta['anatomy'] or meta['heat'])
        self.assertEqual(v['original'].shape,(n,70,68))
        self.assertTrue(v['original'].max())
        self.assertFalse(v['heat'].any() or v['labels'].any())
        self.assertIsNone(meta['source']['nominal_thickness_mm'])
        self.assertEqual(meta['source']['source_spacing_mm'],[1.2,1.,1.])
        with self.assertRaises(dicom_io.DicomError):
            dicom_io.load_volume(payload)

    def test_every_frame_and_object(self):
        for bad in (5.,2.001,None,1.27):
            for f in (classic,lambda v:encode(enhanced(v))):
                self.check_preview(f([1.]*63+[bad]),64)
        self.check_preview(encode(enhanced([5.]*64)),64)
        self.check_preview(classic([5.]*64),64)

    def test_missing_or_empty_at_every_frame(self):
        for empty in (None,''):
            self.check_preview(encode(enhanced([empty]*7)),7)
            self.check_preview(classic([empty]*7),7)

    def test_legacy_shared_and_frame_values_must_agree(self):
        for implicit in (True,False):
            d = manufactured(64)
            if implicit:
                d.file_meta.TransferSyntaxUID = ImplicitVRLittleEndian
            d.SliceThickness = 5.
            self.check_preview(encode(d),64)
            d.SliceThickness = 1.15
            self.check_preview(encode(d),64)
            d.SliceThickness = 1.
            self.assertEqual(dicom_io.read_scan(encode(d))[2]['inspection'],[])
            d.SharedFunctionalGroupsSequence[0].PixelMeasuresSequence[0].SliceThickness = 5.
            self.check_preview(encode(d),64)

    def test_boundary_and_overlap(self):
        for value in (1.,1.5,2.):
            for blob in (classic([value]*64),encode(enhanced([value]*64))):
                data,aff,meta = dicom_io.read_scan(blob)
                self.assertEqual(meta['inspection'],[])
                self.assertEqual(meta['nominal_thickness_mm'],value)
                self.assertEqual(data.shape,(64,70,68))
                np.testing.assert_allclose(np.linalg.norm(aff[:3,0]),1.)
                with patch.object(scene,'isolate',side_effect=ValueError('Stop here')) as call:
                    scene.build(blob)
                    call.assert_called_once()

    def test_resolution_and_contrast_remain_visible(self):
        d = manufactured()
        d.ContrastBolusVolume = 1.
        d.SharedFunctionalGroupsSequence[0].PixelMeasuresSequence[0].SliceThickness = 4.
        self.assertEqual(set(dicom_io.read_scan(encode(d))[2]['inspection']),{'thickness','contrast'})

    def test_invalid_numeric_values(self):
        for value in ('0','-1','nan','inf','2.00001','bad'):
            with self.assertRaises(ValueError):
                series_scope.thickness({'SliceThickness':value},None,None)
        with self.assertRaises(ValueError):
            series_scope.thickness({'PixelMeasuresSequence':[{},{}]},None,None)
