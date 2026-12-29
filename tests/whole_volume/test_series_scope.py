"""Only manufactured MRI headers and integer ramps. No study files or weights."""
from __future__ import annotations

from copy import deepcopy
from io import BytesIO
import json
import unittest
from unittest.mock import patch
import zipfile

import numpy as np
from pydicom.dataset import Dataset,FileMetaDataset
from pydicom.uid import (ExplicitVRLittleEndian,ImplicitVRLittleEndian,
                         EnhancedMRImageStorage,MRImageStorage,generate_uid)
from cortex import dicom_io as reader, series_scope as gate,scene


def ds(**kwargs):
    d=Dataset()
    for k,v in kwargs.items():
        setattr(d,k,v)
    return d


def encode(d):
    stream=BytesIO()
    d.save_as(stream,enforce_file_format=True)
    return stream.getvalue()


def bundle(items):
    stream=BytesIO()
    with zipfile.ZipFile(stream,'w') as z:
        for i,d in enumerate(items):
            z.writestr(f'part{i}.dcm',encode(d))
    return stream.getvalue()


def manufactured(n=7):
    d=ds(SOPClassUID=EnhancedMRImageStorage,SOPInstanceUID=generate_uid(),
         StudyInstanceUID=generate_uid(),SeriesInstanceUID=generate_uid(),
         FrameOfReferenceUID=generate_uid(),PatientID='SIMULATED_ONLY',Modality='MR',
         MRAcquisitionType='3D',AcquisitionContrast='T1',ComplexImageComponent='MAGNITUDE',
         BodyPartExamined='HEAD',PatientIdentityRemoved='YES',BurnedInAnnotation='NO',
         ImageType=['ORIGINAL','PRIMARY','VOLUME','NONE'],Rows=70,Columns=68,
         NumberOfFrames=n,SamplesPerPixel=1,PhotometricInterpretation='MONOCHROME2',
         BitsStored=16,BitsAllocated=16,HighBit=15,PixelRepresentation=0)
    d.file_meta=FileMetaDataset()
    d.file_meta.MediaStorageSOPClassUID=d.SOPClassUID
    d.file_meta.MediaStorageSOPInstanceUID=d.SOPInstanceUID
    d.file_meta.TransferSyntaxUID=ExplicitVRLittleEndian
    d.SharedFunctionalGroupsSequence=[ds(
        PlaneOrientationSequence=[ds(ImageOrientationPatient=[1,0,0,0,1,0])],
        PixelMeasuresSequence=[ds(PixelSpacing=[1,1.2],SliceThickness=1)])]
    d.PerFrameFunctionalGroupsSequence=[ds(PlanePositionSequence=[
        ds(ImagePositionPatient=[0,0,j])]) for j in range(n)]
    z,y,x=np.indices((n,d.Rows,d.Columns))
    d.PixelData=(z*221+x+3*y).astype('<u2').tobytes()
    return d


def split(d,implicit=False):
    d=deepcopy(d)
    result=[]
    uid=generate_uid()
    assert int(d.NumberOfFrames)==7
    for i,start,end in [(1,0,3),(2,3,7)]:
        part=deepcopy(d)
        if implicit:
            part.file_meta.TransferSyntaxUID=ImplicitVRLittleEndian
        part.SOPInstanceUID=part.file_meta.MediaStorageSOPInstanceUID=generate_uid()
        part.ConcatenationUID=uid
        part.SOPInstanceUIDOfConcatenationSource=d.SOPInstanceUID
        part.InConcatenationNumber=i
        part.InConcatenationTotalNumber=2
        part.ConcatenationFrameOffsetNumber=start
        part.add_new(gate.TOTAL_FRAMES,'UL',7)
        part.PerFrameFunctionalGroupsSequence=d.PerFrameFunctionalGroupsSequence[start:end]
        part.NumberOfFrames=end-start
        step=d.Rows*d.Columns*2
        part.PixelData=d.PixelData[step*start:step*end]
        result.append(part)
    return result


def synthetic(kind):
    """Browser fixtures are made in memory for a dedicated local test server."""
    d=manufactured()
    if kind=='contrast':
        d.PerFrameFunctionalGroupsSequence[-1].ContrastBolusUsageSequence=[
            ds(ContrastBolusAgentAdministered='YES',ContrastBolusAgentDetected='NO')]
    elif kind=='parts':
        d=split(d)[0]
    elif kind=='projection':
        d.PerFrameFunctionalGroupsSequence[3].MRImageFrameTypeSequence=[
            ds(VolumeBasedCalculationTechnique='MAX_IP')]
    elif kind=='processed':
        d.VolumeBasedCalculationTechnique='MPR'
    else:
        raise ValueError('Unknown synthetic input')
    return encode(d)


class Scope(unittest.TestCase):
    def inspect(self,data,reason,mode):
        with patch.object(scene,'isolate',side_effect=AssertionError('Segmentation forbidden')), \
             patch.object(scene,'scores',side_effect=AssertionError('Score forbidden')):
            meta,arrays=scene.decode(scene.build(data))
        self.assertEqual(meta['mode'],mode)
        self.assertIn(reason,meta['source']['inspection'])
        self.assertIn(gate.WARNINGS[reason],meta['warnings'])
        self.assertFalse(meta['analysis'] or meta['anatomy'] or meta['heat'])
        self.assertFalse(arrays['heat'].any() or arrays['labels'].any())
        self.assertTrue(arrays['original'].max()>0)
        self.assertNotIn('SIMULATED_ONLY',json.dumps(meta))
        return meta,arrays

    def test_each_mode(self):
        for name in gate.WARNINGS:
            meta,a=self.inspect(synthetic(name),name,'flat' if name in gate.ORIGINAL_ONLY else 'view')
            self.assertEqual(len(a['original']),3 if name=='parts' else 7)
            if meta['mode']=='flat':
                np.testing.assert_array_equal(a['original'],a['display'])

    def test_large_series_excluded_before_any_network(self):
        d=manufactured(64)
        d.ContrastBolusAgent='DO_NOT_WRITE_THIS_VALUE'
        data=encode(d)
        meta,a=self.inspect(data,'contrast','view')
        self.assertEqual(len(a['original']),64)
        self.assertNotIn('DO_NOT_WRITE_THIS_VALUE',json.dumps(meta))
        with self.assertRaises(reader.DicomError):
            reader.load_volume(data)
        d.PerFrameFunctionalGroupsSequence[-1].MRImageFrameTypeSequence=[
            ds(VolumetricProperties='DISTORTED')]
        meta,a=self.inspect(encode(d),'projection','flat')
        self.assertEqual(meta['source']['inspection'],['projection','contrast'])

    def test_precontrast_and_positive_usage(self):
        d=manufactured()
        d.ImageType=['ORIGINAL','PRIMARY','PRE_CONTRAST','NONE']
        d.ContrastBolusAgent='NONE'
        d.ContrastBolusVolume=0.
        item=d.SharedFunctionalGroupsSequence[0]
        agent=ds(ContrastBolusAgentAdministered='NO',ContrastBolusAgentPhase='PRE_CONTRAST')
        item.ContrastBolusUsageSequence=[agent]
        self.assertEqual(reader.read_scan(encode(d))[2]['inspection'],[])
        for changes in [dict(ContrastBolusAgentAdministered='YES'),
                        dict(ContrastBolusAgentDetected='YES'),
                        dict(ContrastBolusAgentPhase='ARTERIAL'),{}]:
            item.ContrastBolusUsageSequence=[deepcopy(agent),ds(**changes)]
            self.inspect(encode(d),'contrast','view')
        del item.ContrastBolusUsageSequence
        d.ImageType=['ORIGINAL','PRIMARY','POST_CONTRAST','NONE']
        self.inspect(encode(d),'contrast','view')

    def test_shared_and_per_frame_sequence(self):
        for container in [0,1,2]:
            d=manufactured()
            for key,v in [('ImageType',['ORIGINAL','PRIMARY','LOCALIZER']),
                          ('VolumetricProperties','DISTORTED'),('VolumetricProperties','SAMPLED'),
                          ('VolumeBasedCalculationTechnique','CURVED_MPR'),
                          ('VolumeBasedCalculationTechnique','VOLUME_RENDER')]:
                if container==0:
                    setattr(d,key,v)
                else:
                    group=(d.SharedFunctionalGroupsSequence[0] if container==1 else
                           d.PerFrameFunctionalGroupsSequence[4])
                    group.MRImageFrameTypeSequence=[ds(**{'FrameType' if key=='ImageType' else key:v})]
                self.inspect(encode(d),'projection','flat')
                d=manufactured()
        d=manufactured()
        d.AngioFlag='Y'
        self.inspect(encode(d),'processed','view')

    def test_classic_headers(self):
        d=manufactured()
        raw=d.PixelData
        stride=d.Columns*d.Rows*2
        del d.NumberOfFrames,d.SharedFunctionalGroupsSequence,d.PerFrameFunctionalGroupsSequence
        d.SOPClassUID=d.file_meta.MediaStorageSOPClassUID=MRImageStorage
        d.ImageOrientationPatient=[1,0,0,0,1,0]
        d.PixelSpacing=[1,1.2]
        d.SliceThickness=1
        docs=[]
        for j in range(7):
            d.SOPInstanceUID=d.file_meta.MediaStorageSOPInstanceUID=generate_uid()
            d.ImagePositionPatient=[0,0,j]
            d.PixelData=raw[j*stride:(j+1)*stride]
            docs.append(deepcopy(d))
        self.assertEqual(reader.read_scan(bundle(docs))[2]['inspection'],[])
        for field,value in [('ContrastBolusVolume',1.),('ContrastBolusTotalDose',2.),
                            ('ContrastBolusIngredient','GADOLINIUM'),('ContrastBolusAgent','TEST')]:
            setattr(docs[4],field,value)
            self.inspect(bundle(docs[::-1]),'contrast','view')
            delattr(docs[4],field)

    def test_complete_split_out_of_order(self):
        d=manufactured()
        image=reader.read_scan(encode(d))[0]
        for implicit in (False,True):
            parts=split(d,implicit)
            for p in parts:
                del p.InConcatenationTotalNumber
            arr,_,meta=reader.read_scan(bundle(parts[::-1]))
            np.testing.assert_array_equal(arr,image)
            self.assertEqual(meta['inspection'],[])
            self.assertNotIn(parts[0].ConcatenationUID,json.dumps(meta))
            for p in parts:
                del p[gate.TOTAL_FRAMES]
            self.inspect(bundle(parts),'parts','flat')

    def test_split_rejected(self):
        d=manufactured()
        for k,v in [('SOPInstanceUIDOfConcatenationSource',generate_uid()),
                    ('ConcatenationUID',generate_uid()),('InConcatenationNumber',2),
                    ('InConcatenationTotalNumber',3),('ConcatenationFrameOffsetNumber',2)]:
            a,b=split(d)
            setattr(a,k,v)
            self.inspect(bundle([a,b]),'parts','flat')
        a,b=split(d)
        b[gate.TOTAL_FRAMES].value=8
        self.inspect(bundle([a,b]),'parts','flat')
        self.inspect(encode(b),'parts','flat')
        for key in gate.PARTS:
            del b[key]
        self.inspect(bundle([a,b]),'parts','flat')
