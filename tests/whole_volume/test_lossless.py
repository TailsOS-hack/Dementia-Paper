"""Independent synthetic encoder coverage. No downloaded DICOM or patient pixels.

Install the optional codec test dependencies for the integration tests. The
smaller header-only checks exercise the rejection rules without these wheels.
"""
from __future__ import annotations
import io
import importlib.util
import unittest
import numpy as np
from pydicom.dataset import Dataset,FileMetaDataset
from pydicom.encaps import encapsulate,encapsulate_extended
from pydicom.uid import (JPEGLossless,JPEGLosslessSV1,JPEGLSLossless,JPEG2000Lossless,
                         EnhancedMRImageStorage,generate_uid)
from cortex import dicom_io,lossless


class Headers(unittest.TestCase):
    def test_truncated_streams(self):
        for uid in lossless.SUPPORTED:
            with self.assertRaises(ValueError):
                lossless.inspect(b'\xff\xd8'+bytes(99),uid,(70,64),12,False)

    def test_jpeg_headers(self):
        # Tiny synthetic headers. Never pass fake entropy data to a decoder.
        buf=bytes.fromhex('ffd8 ffc3 000b 0c 0040 0041 01 01 11 00 ffda 0008 01 01 00 01 00 00 00 ffd9')
        for uid in (JPEGLosslessSV1,JPEGLossless):
            lossless.inspect(buf,uid,(64,65),12,False)
        for invalid in (buf.replace(b'\xff\xc3',b'\xff\xc0'),buf[:-4]+b'\x02'+buf[-3:],
                        buf[:7]+bytes(4)+buf[11:]):
            with self.assertRaises(ValueError):
                lossless.inspect(invalid,JPEGLosslessSV1,(64,65),12,False)
        with self.assertRaises(ValueError):
            lossless.inspect(buf,JPEGLSLossless,(64,65),12,False)


def available():
    return all(importlib.util.find_spec(lib) is not None for lib in ('imagecodecs','gdcm'))


def encode(uid,a,bits):
    import imagecodecs as ic
    if uid==JPEG2000Lossless:
        return ic.jpeg2k_encode(a,bitspersample=bits,codecformat='J2K',reversible=True)
    b=a.astype('uint'+str(8*a.itemsize)) & ((1<<bits)-1)
    if uid==JPEGLSLossless:
        return ic.jpegls_encode(b,bitspersample=bits)
    if uid==JPEGLosslessSV1:
        return ic.jpeg8_encode(b,lossless=True,predictor=1,bitspersample=bits)
    return ic.ljpeg_encode(b,bitspersample=bits)


def enhanced(uid,bits,signed,extended=False):
    # Ascending z should reverse the stored frame order. Unequal dimensions
    # make a transpose detectable. Each plane has a distinct arbitrary pattern.
    bits_allocated=8 if bits==8 else 16
    x=np.random.default_rng(731).integers(0,2**bits,size=(3,67,65),dtype='i4')
    if signed:
        x-=2**(bits-1)
    pixels=x.astype(('int' if signed else 'uint')+str(bits_allocated))
    def group(**items):
        result=Dataset()
        for k,v in items.items():
            setattr(result,k,v)
        return result
    d=group(SOPClassUID=EnhancedMRImageStorage,SOPInstanceUID=generate_uid(),Modality='MR',
            StudyInstanceUID=generate_uid(),SeriesInstanceUID=generate_uid(),
            MRAcquisitionType='3D',AcquisitionContrast='T1',NumberOfFrames=3,Rows=67,Columns=65,
            BitsStored=bits,BitsAllocated=bits_allocated,HighBit=bits-1,PixelRepresentation=int(signed),
            SamplesPerPixel=1,PhotometricInterpretation='MONOCHROME2',LossyImageCompression='00')
    d.file_meta=FileMetaDataset()
    d.file_meta.TransferSyntaxUID=uid
    d.SharedFunctionalGroupsSequence=[group(
        PixelMeasuresSequence=[group(PixelSpacing=[1.,1.],SliceThickness=1.5)],
        PlaneOrientationSequence=[group(ImageOrientationPatient=[1,0,0,0,1,0])])]
    d.PerFrameFunctionalGroupsSequence=[group(
        PlanePositionSequence=[group(ImagePositionPatient=[0.,0.,k*1.5])],
        FrameContentSequence=[group(TemporalPositionIndex=1,StackID='A')],
        MREchoSequence=[group(EffectiveEchoTime=2.4)]) for k in (2,1,0)]
    frames=[encode(uid,frame,bits) for frame in pixels]
    if extended:
        d.PixelData,d.ExtendedOffsetTable,d.ExtendedOffsetTableLengths=encapsulate_extended(frames)
    else:
        d.PixelData=encapsulate(frames,fragments_per_frame=2)
    d['PixelData'].is_undefined_length=True
    return d,pixels[::-1].astype('f')


def save(d):
    buf=io.BytesIO()
    d.save_as(buf,enforce_file_format=True)
    return buf.getvalue()


@unittest.skipUnless(available(),'Optional codec validation environment required')
class Compressed(unittest.TestCase):
    def test_exact_enhanced_frames(self):
        for uid in lossless.SUPPORTED:
            for bits in (8,10,12,14,16):
                for signed in (False,True):
                    with self.subTest(syntax=uid,bits=bits,signed=signed):
                        d,ref=enhanced(uid,bits,signed,extended=signed)
                        a,mat,meta=dicom_io.read_scan(save(d))
                        np.testing.assert_array_equal(a,ref)
                        self.assertEqual(meta['slices'],3)
                        np.testing.assert_allclose(mat[:3,:3],np.diag([1.5,-1,-1]))

    def test_no_silent_repair(self):
        for uid in lossless.SUPPORTED:
            ds,_=enhanced(uid,12,False)
            ds.Columns+=1
            with self.assertRaises(dicom_io.DicomError):
                dicom_io.read_scan(save(ds))
            ds.Columns-=1
            ds.BitsStored=11
            ds.HighBit=10
            with self.assertRaises(dicom_io.DicomError):
                dicom_io.read_scan(save(ds))

    def test_near_lossless_stream_in_lossless_container(self):
        import imagecodecs as ic
        d,a=enhanced(JPEGLSLossless,12,False)
        frames=[ic.jpegls_encode(im.astype('u2'),bitspersample=12,level=2) for im in a]
        d.PixelData=encapsulate(frames)
        with self.assertRaises(dicom_io.DicomError):
            dicom_io.read_scan(save(d))


if __name__=='__main__':
    unittest.main()
