"""Restricted monochrome lossless DICOM support for the local worker.

Decode with the pydicom GDCM plugin. Bound dimensions and check the header
of every encapsulated frame first. Do not infer a diagnosis or repair files.
See DICOM PS3.5 8.2 and Annex A.4, T.81, T.87, T.800 Annex A.
"""
from __future__ import annotations
from pydicom.encaps import generate_frames
from pydicom.uid import JPEGLossless,JPEGLosslessSV1,JPEGLSLossless,JPEG2000Lossless

SUPPORTED=frozenset((JPEGLossless,JPEGLosslessSV1,JPEGLSLossless,JPEG2000Lossless))


def valid(condition):
    if not condition:
        raise ValueError('Unsupported or inconsistent lossless frame')


def uint(buf,offset,width=2):
    valid(offset+width<=len(buf))
    return int.from_bytes(buf[offset:offset+width],'big')


def jpeg(buf,uid,shape,precision):
    """One-component lossless JPEG (SOF3) or JPEG-LS with NEAR zero."""
    valid(buf[:2]==b'\xff\xd8')
    offset=2
    sof=False
    ls=uid==JPEGLSLossless
    for _ in range(256):
        valid(offset+4<=len(buf) and buf[offset]==0xff)
        marker=buf[offset+1]
        length=uint(buf,offset+2)
        end=offset+2+length
        valid(2<=length and end<=len(buf))
        if marker in (0xc3,0xf7):
            valid(not sof and marker==(0xf7 if ls else 0xc3))
            valid(length==11 and buf[offset+4]==precision and buf[offset+9]==1)
            valid((uint(buf,offset+5),uint(buf,offset+7))==shape)
            valid(buf[offset+11]==0x11)
            sof=True
        elif marker==0xf8:  # JPEG-LS preset coding parameters
            valid(ls and length==13 and buf[offset+4]==1)
            valid(uint(buf,offset+5)==(1<<precision)-1)
        elif marker==0xda:
            valid(sof and length==8 and buf[offset+4]==1 and end<len(buf)-2)
            predictor=buf[offset+7]
            valid(buf[offset+8]==0 and buf[offset+9]==0)
            if ls:
                valid(predictor==0)
            else:
                valid(1<=predictor<=7 and (uid!=JPEGLosslessSV1 or predictor==1))
            return
        else:
            valid(marker in (0xc4,0xdd,0xfe) or 0xe0<=marker<=0xef)
        offset=end
    valid(False)


def j2k(buf,shape,precision,signed):
    """Single-tile raw codestream. Require reversible coding without quantization."""
    valid(buf[:4]==b'\xff\x4f\xff\x51' and len(buf)>60 and uint(buf,4)==41)
    x,y,x0,y0,tx,ty,tx0,ty0=[uint(buf,k,4) for k in range(8,40,4)]
    valid((y,x)==shape and (ty,tx)==shape and not any((x0,y0,tx0,ty0)))
    valid(uint(buf,40)==1 and buf[42]==(precision-1+128*int(signed)) and buf[43:45]==b'\x01\x01')
    offset=45
    cod=qcd=tile=False
    for _ in range(256):
        valid(offset+4<=len(buf) and buf[offset]==0xff)
        marker=buf[offset+1]
        if marker==0x93:
            valid(tile and cod and qcd)
            return
        length=uint(buf,offset+2)
        end=offset+length+2
        valid(2<=length and end<=len(buf))
        if marker==0x52:  # COD
            valid(not cod and length>=12 and buf[offset+13]==1)
            cod=True
        elif marker==0x5c:  # QCD
            valid(not qcd and length>=4 and (buf[offset+4]&0x1f)==0)
            qcd=True
        elif marker==0x90:  # SOT
            valid(not tile and length==10 and uint(buf,offset+4)==0)
            valid(buf[offset+10]==0 and buf[offset+11] in (0,1))
            size=uint(buf,offset+6,4)
            valid(size==0 or offset+size==len(buf)-2)
            tile=True
        else:
            valid(marker in (0x64,0x55,0x57,0x58))
        offset=end
    valid(False)


def inspect(data,uid,shape,precision,signed):
    valid(uid in SUPPORTED and 8<=precision<=16)
    # One optional even-length pad byte after EOI or EOC.
    buf=data[:-1] if data.endswith(b'\xff\xd9\x00') else data
    valid(buf.endswith(b'\xff\xd9') and len(buf)>16)
    if uid==JPEG2000Lossless:
        j2k(buf,shape,precision,signed)
    else:
        jpeg(buf,uid,shape,precision)


def decode(ds,shape):
    from pydicom.pixels import get_decoder
    uid=ds.file_meta.TransferSyntaxUID
    valid(uid in SUPPORTED)
    if 'gdcm' not in get_decoder(uid).available_plugins:
        raise ImportError('Lossless DICOM codec unavailable')
    extended=None
    if 'ExtendedOffsetTable' in ds or 'ExtendedOffsetTableLengths' in ds:
        extended=(ds.ExtendedOffsetTable,ds.ExtendedOffsetTableLengths)
        valid(len(extended[0])==len(extended[1])==8*shape[0])
    count=0
    for frame in generate_frames(ds.PixelData,number_of_frames=shape[0],extended_offsets=extended):
        count+=1
        valid(count<=shape[0])
        inspect(frame,uid,shape[1:],int(ds.BitsStored),bool(ds.PixelRepresentation))
    valid(count==shape[0])
    ds.pixel_array_options(decoding_plugin='gdcm',raw=True)
    pixels=ds.pixel_array
    valid(pixels.shape==(shape[1:] if shape[0]==1 else shape))
    valid(pixels.dtype.kind==('i' if ds.PixelRepresentation else 'u'))
    valid(pixels.dtype.itemsize*8==int(ds.BitsAllocated))
    return pixels
