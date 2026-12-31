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
    elif kind=='timing':
        for i,group in enumerate(d.PerFrameFunctionalGroupsSequence):
            group.MRModifierSequence=[ds(InversionTimes=850. if i<6 else 1900.)]
    elif kind=='stack':
        for i,group in enumerate(d.PerFrameFunctionalGroupsSequence):
            group.FrameContentSequence=[ds(StackID='1',InStackPositionNumber=i+1+(i>2))]
    elif kind=='derived':
        d.PerFrameFunctionalGroupsSequence[-1].MRImageFrameTypeSequence=[
            ds(FrameType=['DERIVED','PRIMARY','VOLUME','NONE'])]
    elif kind=='diffusion':
        d.PerFrameFunctionalGroupsSequence[-1].MRDiffusionSequence=[ds(DiffusionBValue=0.)]
    elif kind in ('repeated','blank'):
        pixels=d.pixel_array.copy()
        pixels[4]=pixels[1] if kind=='repeated' else 0
        d.PixelData=pixels.tobytes()
    elif kind=='thickness':
        d=manufactured(64)
        d.SharedFunctionalGroupsSequence[0].PixelMeasuresSequence[0].SliceThickness=5.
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

    def test_repeated_pixels_at_distinct_physical_positions(self):
        d=manufactured(83)
        raw=d.pixel_array.copy()
        raw[60]=raw[24]
        d.PixelData=raw.tobytes()
        x=encode(d)
        meta,a=self.inspect(x,'repeated','flat')
        self.assertEqual(len(a['original']),83)
        self.assertEqual(meta['source']['inspection'],['repeated'])
        with self.assertRaises(reader.DicomError):
            reader.load_volume(x)
        # One changed voxel makes the planes distinct. This screen has no
        # sensitivity claim for interpolated or approximately repeated planes.
        raw[60,1,3]+=1
        d.PixelData=raw.tobytes()
        self.assertEqual(reader.read_scan(encode(d))[2]['inspection'],[])

    def test_uniform_edges_and_interior_after_sorting(self):
        d=manufactured(72)
        image=d.pixel_array.copy()
        image[0:3]=0
        image[-2:]=17
        order=np.roll(np.arange(72),27)
        groups=d.PerFrameFunctionalGroupsSequence
        d.PerFrameFunctionalGroupsSequence=[groups[i] for i in order]
        d.PixelData=image[order].tobytes()
        self.assertEqual(reader.read_scan(encode(d))[2]['inspection'],[])
        image[45]=365
        d.PixelData=image[order].tobytes()
        data=encode(d)
        meta,a=self.inspect(data,'blank','flat')
        self.assertEqual(len(a['original']),72)
        self.assertEqual(meta['source']['inspection'],['blank'])
        with self.assertRaises(reader.DicomError):
            reader.load_volume(data)

    def test_plane_comparison_after_scaling(self):
        d=manufactured()
        for j,g in enumerate(d.PerFrameFunctionalGroupsSequence):
            g.PixelValueTransformationSequence=[ds(RescaleSlope=1,RescaleIntercept=-221*j)]
        self.inspect(encode(d),'repeated','flat')
        raw=np.arange(24,dtype='f4').reshape((4,2,3))
        raw[-1]=raw[0]
        raw[-1,0,0]=-0.
        snapshot=raw.tobytes()
        self.assertEqual(reader.content_checks(raw),['repeated'])
        self.assertEqual(raw.tobytes(),snapshot)

    def test_both_pixel_warnings_with_another_exclusion(self):
        d=manufactured()
        image=d.pixel_array.copy()
        image[5]=image[0]
        image[2]=0
        d.PixelData=image.tobytes()
        d.ContrastBolusVolume=7
        meta,_=self.inspect(encode(d),'blank','flat')
        self.assertEqual(meta['source']['inspection'],['repeated','blank','contrast'])

    def test_each_mode(self):
        for name in gate.WARNINGS:
            meta,a=self.inspect(synthetic(name),name,'flat' if name in gate.ORIGINAL_ONLY else 'view')
            self.assertEqual(len(a['original']),{'parts':3,'thickness':64}.get(name,7))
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

        for doc in docs:
            doc.RepetitionTime='1500.0'
            doc.FlipAngle='10'
            doc.DiffusionBValue=0.
        docs[2].RepetitionTime='1500'
        self.assertEqual(reader.read_scan(bundle(docs[::-1]))[2]['inspection'],[])
        docs[5].PixelData=docs[2].PixelData
        self.inspect(bundle(docs[::-1]),'repeated','flat')
        docs[5].PixelData=raw[5*stride:6*stride]
        docs[2].ImageType[0]='DERIVED'
        self.inspect(bundle(docs),'derived','view')
        docs[2].ImageType[0]='ORIGINAL'
        docs[6].FlipAngle=20
        self.inspect(bundle(docs[::-1]),'timing','view')
        del docs[6].FlipAngle
        self.inspect(bundle(docs),'timing','view')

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

    def test_explicit_alternatives_across_header_locations(self):
        for key,value in [('ImageType',['DERIVED','PRIMARY','VOLUME','NONE']),
                          ('ImageType',['ORIGINAL','SECONDARY','VOLUME','NONE']),
                          ('FrameType',['DERIVED','PRIMARY','VOLUME','NONE']),
                          ('FrameType',['ORIGINAL','SECONDARY','VOLUME','NONE'])]:
            for level in range(3):
                with self.subTest(keyword=key,level=level,code=value[0:2]):
                    d=manufactured()
                    target=d
                    if level:
                        group=(d.SharedFunctionalGroupsSequence[0] if level==1 else
                               d.PerFrameFunctionalGroupsSequence[-1])
                        group.MRImageFrameTypeSequence=[ds()]
                        target=group.MRImageFrameTypeSequence[0]
                    setattr(target,key,value)
                    self.inspect(encode(d),'derived','view')
        for attr,value in [('DiffusionBValue',800.),('MRDiffusionSequence',[ds(DiffusionBValue=0.)]),
                ('MRArterialSpinLabelingSequence',[ds()]),('FunctionalMRSequence',[ds()]),
                ('ArterialSpinLabelingContrast','PULSED'),('PhaseContrast','YES'),
                ('TimeOfFlightContrast','YES'),('EchoPlanarPulseSequence','YES'),
                ('DiffusionDirectionality','ISOTROPIC'),('ScanningSequence',['SE','EP']),
                ('ImageType',['ORIGINAL','PRIMARY','DIFFUSION','NONE'])]:
            for level in range(3):
                with self.subTest(keyword=attr,level=level):
                    d=manufactured()
                    d.DiffusionBValue=0.
                    group=[d,d.SharedFunctionalGroupsSequence[0],d.PerFrameFunctionalGroupsSequence[3]][level]
                    setattr(group,attr,value)
                    self.inspect(encode(d),'processed','view')

    def test_whole_series_withheld_before_anatomy(self):
        for reason in ['stack','timing','processed','derived']:
            d=manufactured(65)
            frames=d.PerFrameFunctionalGroupsSequence
            if reason=='stack':
                for i,r in enumerate(frames):
                    r.FrameContentSequence=[ds(StackID='1',InStackPositionNumber=i+1+(i>62))]
            if reason=='timing':
                for i,r in enumerate(frames):
                    r.MRTimingAndRelatedParametersSequence=[ds(RepetitionTime=1500 if i<64 else 2100)]
            if reason=='processed':
                frames[-1].MRDiffusionSequence=[ds(DiffusionBValue=1400.)]
            if reason=='derived':
                frames[-1].MRImageFrameTypeSequence=[
                    ds(FrameType=['DERIVED','PRIMARY','VOLUME','NONE'])]
            with self.subTest(reason=reason):
                value=encode(d)
                self.inspect(value,reason,'flat' if reason=='stack' else 'view')
                with self.assertRaises(reader.DicomError):
                    reader.load_volume(value)

    def test_order_agrees_with_geometry_even_when_reversed(self):
        for reverse in (True,False):
            d=manufactured()
            for i,r in enumerate(d.PerFrameFunctionalGroupsSequence):
                r.FrameContentSequence=[ds(StackID='1',InStackPositionNumber=7-i if reverse else i+1)]
            original=reader.read_scan(encode(d))
            self.assertEqual(original[2]['inspection'],[])
            for implicit in (True,False):
                parts=split(d,implicit)
                x,m,v=reader.read_scan(bundle(parts[::-1]))
                self.assertEqual(v['inspection'],[])
                np.testing.assert_array_equal(x,original[0])
                np.testing.assert_array_equal(m,original[1])
            order=[6,0,3,1,2,4,5]
            d.PerFrameFunctionalGroupsSequence=[d.PerFrameFunctionalGroupsSequence[i] for i in order]
            d.PixelData=np.frombuffer(d.PixelData,'<u2').reshape(7,-1)[order].tobytes()
            x,m,v=reader.read_scan(encode(d))
            self.assertEqual(v['inspection'],[])
            np.testing.assert_array_equal(x,original[0])

    def test_declared_incomplete_or_disordered_stack(self):
        for numbers in [[0,1,2,3,4,5,6],[2,3,4,5,6,7,8],[1,2,3,4,5,6,8],
                        [1,2,3,4,6,5,7],[1,2,3,3,4,5,6],[1,None,3,4,5,6,7],[None]*7]:
            with self.subTest(indices=numbers):
                d=manufactured()
                for j,f in zip(numbers,d.PerFrameFunctionalGroupsSequence,strict=True):
                    item=ds(StackID='1')
                    if j is not None:
                        item.InStackPositionNumber=j
                    f.FrameContentSequence=[item]
                self.inspect(encode(d),'stack','flat')
        d=manufactured()
        d.PerFrameFunctionalGroupsSequence[0].FrameContentSequence=[ds(InStackPositionNumber=1)]
        self.inspect(encode(d),'stack','flat')

    def test_uniform_timing_and_one_mixed_frame(self):
        for attr in ['RepetitionTime','FlipAngle','InversionTimes']:
            seq=('MRModifierSequence' if attr=='InversionTimes' else 'MRTimingAndRelatedParametersSequence')
            d=manufactured()
            for r in d.PerFrameFunctionalGroupsSequence:
                setattr(r,seq,[ds(**{attr:10.})])
            setattr(d.PerFrameFunctionalGroupsSequence[2][seq].value[0],attr,10.00001)
            self.assertEqual(reader.read_scan(encode(d))[2]['inspection'],[])
            setattr(d.PerFrameFunctionalGroupsSequence[2][seq].value[0],attr,10.1)
            self.inspect(encode(d),'timing','view')
            delattr(d.PerFrameFunctionalGroupsSequence[2],seq)
            self.inspect(encode(d),'timing','view')
        d=manufactured()
        common=d.SharedFunctionalGroupsSequence[0]
        common.MRModifierSequence=[ds(InversionTimes=900.)]
        d.InversionTime='900.000'
        d.RepetitionTime='2000'
        d.FlipAngle=''
        d.DiffusionBValue=0.
        self.assertEqual(reader.read_scan(encode(d))[2]['inspection'],[])
        d.InversionTime=500
        self.inspect(encode(d),'timing','view')
        d.InversionTime=900
        common.MRModifierSequence=[ds(InversionTimes=[900.,1100.])]
        self.inspect(encode(d),'timing','view')
        common.MRModifierSequence=[ds(InversionTimes=float('nan'))]
        self.inspect(encode(d),'timing','view')
        common.MRModifierSequence=[]
        self.inspect(encode(d),'timing','view')

    def test_template_does_not_cancel_other_findings(self):
        with patch.object(scene,'public_geometry',return_value=True):
            for reason in ('contrast','projection','parts','timing','stack','repeated','blank'):
                with self.subTest(reason=reason):
                    data=synthetic(reason)
                    self.inspect(data,reason,'flat' if reason in gate.ORIGINAL_ONLY else 'view')
            d=manufactured()
            d.ImageType[0]='DERIVED'
            d.ContrastBolusVolume=1
            self.inspect(encode(d),'contrast','view')

    def test_familiar_size_is_not_the_public_template(self):
        x=np.zeros((189,233,197),np.float32)
        self.assertFalse(scene.public_geometry(x,np.diag([1.,-1.,-1.,1.])))
        self.assertFalse(scene.public_geometry(x[1:],np.diag([1.,-1.,-1.,1.])))
        with patch.object(scene,'TEMPLATE',scene.hashlib.sha256(x.tobytes()).hexdigest()):
            self.assertFalse(scene.public_geometry(x,np.eye(4)))
            self.assertTrue(scene.public_geometry(x,np.diag([1.,-1.,-1.,1.])))
