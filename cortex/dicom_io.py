"""Local reader for an anonymized, contiguous structural MR volume.

Input is Part 10 DICOM with native or supported lossless pixels. The outer ZIP
may use DEFLATE. Coordinates follow DICOM PS3.3 C.7.6.2 and C.7.6.16.2.
Callers must select a T1-weighted series. Headers alone cannot prove T1
contrast, full anatomic coverage, absence of burned-in data or clinical utility.

The app uses read_scan() to keep original physical planes and a voxel-to-SAR
matrix. The 1.5 mm load_volume path exists for older geometry tests only.
"""

from __future__ import annotations
import hashlib
import logging
import os
import stat
import struct
import threading
import warnings
import zipfile
from contextlib import contextmanager
from io import BytesIO
from types import SimpleNamespace
from pathlib import Path, PureWindowsPath

import nibabel as nib
from nibabel.processing import resample_to_output
import numpy as np
from pydicom import dcmread
from cortex import lossless, series_scope
from pydicom.filereader import _read_file_meta_info, read_preamble
from pydicom.uid import (
    ExplicitVRBigEndian,
    ExplicitVRLittleEndian,
    ImplicitVRLittleEndian,
    MRImageStorage,
    RLELossless,
    EnhancedMRImageStorage,
    LegacyConvertedEnhancedMRImageStorage,
)

STEP = 1.5
MAX_SIDE = 200
MAX_INPUT_VOXELS = 64_000_000
MAX_ENTRIES = 4096
MAX_ARCHIVE = 512 * 1024**2
MAX_MEMBER = 144 * 1024**2
MAX_SERIES = 64
_MR = {MRImageStorage, EnhancedMRImageStorage, LegacyConvertedEnhancedMRImageStorage}
_NATIVE = {ExplicitVRLittleEndian, ImplicitVRLittleEndian, ExplicitVRBigEndian}
_LOCK = threading.Lock()


class DicomError(ValueError):
    """An error whose text can be shown in the UI."""


class SeriesSelectionRequired(DicomError):
    def __init__(self, choices):
        self.choices = choices
        super().__init__("Choose one complete T1-weighted MR series.")


def _check(ok, msg):
    if not ok:
        raise DicomError(msg)


class MemoryFile:
    """One anonymous, bounded upload. No original filename or temp file."""
    name="upload"

    def __init__(self,payload):
        self.payload=payload

    def stat(self):
        return SimpleNamespace(st_size=len(self.payload))

    def is_symlink(self):
        return False

    def is_file(self):
        return True

    def is_dir(self):
        return False

    def open(self,mode="rb"):
        return BytesIO(self.payload)


def _check_zip(path):
    """Bound the central directory before Python constructs ZipInfo entries."""
    size = path.stat().st_size
    _check(22 <= size <= MAX_ARCHIVE, "Invalid or oversized archive.")
    with path.open("rb") as f:
        f.seek(max(0, size - 65557))
        tail = f.read()
    pos = tail.rfind(b"PK\x05\x06")
    _check(0 <= pos <= len(tail) - 22, "Invalid ZIP directory.")
    disk, cd_disk, per_disk, count, length, offset, comment = struct.unpack_from(
        "<4H2IH", tail, pos + 4
    )
    _check(
        disk == cd_disk == 0
        and per_disk == count
        and 0 < count <= MAX_ENTRIES
        and 46 * count <= length <= 4 * 1024**2
        and offset + length + 22 + comment == size,
        "Use a single standard ZIP with at most 4,096 entries and no ZIP64 extensions.",
    )


def _walk(path):
    if not path.is_dir():
        yield path
        return
    todo, count = [(path, 0)], 0
    while todo:
        root, depth = todo.pop()
        _check(depth <= 20, "Too many nested directories.")
        with os.scandir(root) as it:
            for entry in it:
                count += 1
                _check(count <= MAX_ENTRIES, "Too many files. Select one series.")
                _check(not entry.is_symlink(), "Symbolic links are unsupported.")
                if entry.is_dir(follow_symlinks=False):
                    todo.append((Path(entry.path), depth + 1))
                elif entry.is_file(follow_symlinks=False):
                    yield Path(entry.path)


@contextmanager
def _sources(path):
    """Yield reopenable handles, never extracting archive members to disk."""
    _check(
        not path.is_symlink() and (path.is_file() or path.is_dir()),
        "Choose a directory, ZIP or DICOM file.",
    )
    weights = {}
    archive=path.open("rb") if isinstance(path,MemoryFile) else path
    if path.is_file() and zipfile.is_zipfile(archive):
        _check_zip(path)
        with zipfile.ZipFile(archive) as z:
            _check(len(z.infolist()) <= MAX_ENTRIES, "Too many archive entries.")
            seen = set()
            for item in z.infolist():
                name = item.filename.replace("\\", "/")
                _check(
                    not (
                        name.startswith("/")
                        or ".." in name.split("/")
                        or PureWindowsPath(name).drive
                        or stat.S_ISLNK(item.external_attr >> 16)
                        or name in seen
                    ),
                    "Remove duplicate names, links and unsafe paths from the ZIP.",
                )
                seen.add(name)
                _check(
                    not item.flag_bits & 1
                    and item.compress_type in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED),
                    "Use an unencrypted ZIP with stored or deflated files.",
                )
                _check(
                    item.file_size <= MAX_MEMBER
                    and item.file_size <= max(1024**2, item.compress_size * 400),
                    "An archive member exceeds the size or compression limit.",
                )
                if not item.is_dir():
                    weights[item] = item.file_size
            _check(sum(weights.values()) <= MAX_ARCHIVE, "The uncompressed ZIP exceeds 512 MiB.")
            yield sorted(weights, key=lambda i: i.filename), z.open, weights
    else:
        for p in _walk(path):
            weights[p] = p.stat().st_size
            _check(weights[p] <= MAX_MEMBER, "A DICOM file exceeds 144 MiB.")
        _check(sum(weights.values()) <= MAX_ARCHIVE, "The folder exceeds 512 MiB.")
        yield sorted(weights), lambda p: p.open("rb"), weights


_HEADER = "Modality SeriesInstanceUID StudyInstanceUID FrameOfReferenceUID Rows Columns NumberOfFrames SOPClassUID PixelSpacing SliceThickness SpacingBetweenSlices MRAcquisitionType AcquisitionContrast".split()
_TAGS = (
    _HEADER + series_scope.TAGS
    + """SOPInstanceUID ImageType AnatomicalOrientationType PatientIdentityRemoved PatientID EchoNumbers EchoTime TemporalPositionIdentifier BodyPartExamined ImagePositionPatient
ImageOrientationPatient PixelSpacing SpacingBetweenSlices SliceThickness PhotometricInterpretation
SamplesPerPixel BitsAllocated BitsStored HighBit PixelRepresentation RescaleSlope RescaleIntercept
PixelPaddingValue PixelPaddingRangeLimit ModalityLUTSequence AcquisitionContrast BurnedInAnnotation
SharedFunctionalGroupsSequence PerFrameFunctionalGroupsSequence LossyImageCompression
RecognizableVisualFeatures ComplexImageComponent ExtendedOffsetTable ExtendedOffsetTableLengths PixelData""".split()
)


def _read(entry, opener, sizes, header):
    size = sizes[entry]
    with opener(entry) as stream:
        prefix = stream.read(132)
        if prefix[128:] != b"DICM":
            name = entry.filename if isinstance(entry, zipfile.ZipInfo) else entry.name
            _check(
                not name.lower().endswith((".dcm", ".dicom", ".ima")),
                "A file is missing its Part 10 DICOM header. Re-export a complete series.",
            )
            return None
        raw = prefix + stream.read(size - 132 + 1)
    _check(len(raw) == size, "A file is truncated or changed during import.")
    buf = BytesIO(raw)
    read_preamble(buf, force=False)
    # Inspect file meta before dcmread can inflate a deflated *DICOM* data set.
    meta = _read_file_meta_info(buf)
    if meta.get("MediaStorageSOPClassUID") not in _MR:
        return None
    _check(
        meta.get("TransferSyntaxUID") in _NATIVE | {RLELossless} | lossless.SUPPORTED,
        "Re-export MR images as uncompressed DICOM. ZIP compression is fine.",
    )
    buf.seek(0)
    ds = dcmread(buf, specific_tags=_HEADER if header else _TAGS, stop_before_pixels=header)
    _check(
        ds.get("SOPClassUID") == meta.MediaStorageSOPClassUID and ds.get("Modality") == "MR",
        "The MR storage class and image header disagree.",
    )
    _check(
        ds.get("SeriesInstanceUID") and ds.get("StudyInstanceUID"),
        "Missing DICOM study or series identifier.",
    )
    return ds


def _shape(ds):
    shape = (int(ds.get("NumberOfFrames", 1)), int(ds.Rows), int(ds.Columns))
    _check(
        1 <= shape[0] <= 2048 and 2 <= min(shape[1:]) and max(shape[1:]) <= 2048,
        "Unsupported image dimensions.",
    )
    return shape


def _index(entries, opener, sizes, allow_flat=False):
    groups = {}
    details = {}
    for entry in entries:
        ds = _read(entry, opener, sizes, True)
        if ds is None:
            continue
        key = (ds.StudyInstanceUID, ds.SeriesInstanceUID)
        if key not in details:
            pair=ds.get("PixelSpacing")
            z=ds.get("SpacingBetweenSlices",ds.get("SliceThickness"))
            spacing=None
            if pair is not None and len(pair)==2 and z is not None:
                values=[float(pair[1]),float(pair[0]),float(z)]
                if np.all(np.isfinite(values)) and min(values)>0:
                    spacing=[round(v,3) for v in values]
            contrast=str(ds.get("AcquisitionContrast","")).upper()
            details[key]=dict(spacing=spacing, sequence=contrast if contrast in
                              {"T1","T2","T2_STAR","DIFFUSION","FLUID_ATTENUATED"} else "Unspecified")
        group = groups.setdefault(key, [])
        _check(len(groups) <= MAX_SERIES, "Too many series. Select one scan folder.")
        group.append((entry, _shape(ds)))
    choices = []
    for key, group in groups.items():
        n = sum(dims[0] for _, dims in group)
        if n < 2 and not allow_flat:
            continue
        rows, cols = group[0][1][1:]
        sid = str(len(choices) + 1)
        choices.append(
            (
                key,
                dict(
                    id=sid, **details[key],
                    label=f"Series {sid} · {n} slices · {cols} × {rows}",
                    slices=n,
                    rows=rows,
                    columns=cols,
                ),
            )
        )
    _check(
        choices,
        "At least two spatially positioned MR slices are required. A single slice cannot form a volume."
        if groups
        else "No standard MR DICOM images found. Select a structural T1 series.",
    )
    return groups, choices


def _one(obj, attr):
    seq = getattr(obj, attr, None)
    if seq is None:
        return None
    _check(len(seq) == 1, "Invalid DICOM functional group.")
    return seq[0]


def _values(ds, k):
    shared = _one(ds, "SharedFunctionalGroupsSequence")
    seq = ds.get("PerFrameFunctionalGroupsSequence")
    nf = _shape(ds)[0]
    _check(seq is None or len(seq) == nf, "Missing frame metadata.")
    _check(nf == 1 or seq is not None, "Multi-frame MR needs a spatial position for each frame.")
    local = seq[k] if seq is not None else None

    def group(name):
        f, s = _one(local, name), _one(shared, name)
        _check(f is None or s is None, "Conflicting shared and per-frame geometry.")
        return f if f is not None else s if s is not None else ds

    image_type = group("MRImageFrameTypeSequence")
    def attribute(src, name):
        return str(src.get(name, ds.get(name, ""))).strip().upper()
    for src in (ds, image_type):
        _check(attribute(src, "AcquisitionContrast") in ("", "T1", "UNKNOWN"),
               "Choose a structural T1 series without multiple contrasts.")
        _check(attribute(src, "ComplexImageComponent") in ("", "MAGNITUDE"),
               "Choose the reconstructed magnitude image.")
    echo = group("MREchoSequence").get("EffectiveEchoTime", ds.get("EchoTime"))
    content = group("FrameContentSequence")
    temporal = content.get("TemporalPositionIndex", ds.get("TemporalPositionIdentifier"))
    frame_key = (str(echo), str(temporal), str(content.get("StackID", "")))
    pm = group("PixelMeasuresSequence")
    plane = group("PlanePositionSequence")
    axes = group("PlaneOrientationSequence")
    transform = group("PixelValueTransformationSequence")
    _check(nf == 1 or plane is not ds, "Multi-frame MR needs distinct measured positions.")

    def vector(src, field, n):
        arr = np.asarray(src.get(field), dtype=float)
        _check(
            arr.shape == (n,) and np.isfinite(arr).all(),
            "Missing or invalid image position, orientation or spacing.",
        )
        return arr

    ip = vector(plane, "ImagePositionPatient", 3)
    orient = vector(axes, "ImageOrientationPatient", 6).reshape(2, 3)
    spacing = vector(pm, "PixelSpacing", 2)
    _check(
        np.max(abs(ip)) < 1e5
        and np.allclose(orient @ orient.T, np.eye(2), rtol=0, atol=1e-3)
        and np.all((spacing >= 0.05) & (spacing <= 10)),
        "Invalid orientation or pixel spacing.",
    )
    spacing_hint = pm.get("SpacingBetweenSlices", ds.get("SpacingBetweenSlices"))
    thick = pm.get("SliceThickness", ds.get("SliceThickness"))
    _check(
        ("RescaleSlope" in transform) == ("RescaleIntercept" in transform),
        "Incomplete pixel rescale parameters.",
    )
    slope = float(transform.get("RescaleSlope", 1))
    intercept = float(transform.get("RescaleIntercept", 0))
    _check(
        np.isfinite([slope, intercept]).all() and 0 < abs(slope) < 1e10 and abs(intercept) < 1e15,
        "Invalid pixel scaling.",
    )
    return ip, orient, spacing, spacing_hint, thick, slope, intercept, frame_key


def _pixels(ds, shape):
    bits = int(ds.BitsAllocated)
    stored = int(ds.BitsStored)
    _check(
        bits in (8, 16)
        and 0 < stored <= bits
        and int(ds.HighBit) == stored - 1
        and int(ds.PixelRepresentation) in (0, 1)
        and int(ds.SamplesPerPixel) == 1
        and ds.PhotometricInterpretation == "MONOCHROME2",
        "Expected original 8- or 16-bit MONOCHROME2 MR intensities.",
    )
    _check("ModalityLUTSequence" not in ds, "Nonlinear modality look-up tables are unsupported.")
    _check(
        ds.get("AnatomicalOrientationType", "BIPED") == "BIPED",
        "Only human MR orientation is supported.",
    )
    _check(str(ds.get("LossyImageCompression","")).strip() in ("", "00"),
           "Images marked as previously lossy are unsupported. Use the original lossless MRI.")
    _check(str(ds.get("RecognizableVisualFeatures","")).strip().upper() != "YES",
           "Recognizable features are reported. Use an approved defaced export.")
    _check(str(ds.get("PatientIdentityRemoved","")).strip().upper() != "NO",
           "This file is marked as identifiable. Use an approved, de-identified export.")
    _check(
        str(ds.get("BurnedInAnnotation", "NO")).strip().upper() != "YES",
        "Use anonymized images without burned-in annotations.",
    )
    _check(
        "MOSAIC" not in ds.get("ImageType", []), "Choose a structural T1 series without mosaics."
    )
    nbytes = int(np.prod(shape)) * bits // 8
    syntax = ds.file_meta.TransferSyntaxUID
    _check(
        "PixelData" in ds and (syntax in lossless.SUPPORTED or syntax==RLELossless
                                or len(ds.PixelData) == nbytes + nbytes % 2),
        "Pixel byte count does not match the declared image dimensions.",
    )
    if syntax in lossless.SUPPORTED:
        try:
            raw = lossless.decode(ds,shape)
        except Exception:
            raise DicomError("Unsupported lossless frame. Re-export as uncompressed MR DICOM.") from None
    else:
        raw = ds.pixel_array
    _check(raw.size == int(np.prod(shape)), "Unexpected number of decoded pixels.")
    return raw.reshape(shape)


def _flat(group, opener, sizes):
    entry, shape=group[0]
    ds=_read(entry, opener, sizes, False)
    raw=_pixels(ds,shape).astype(np.float32)
    slope,intercept=float(ds.get("RescaleSlope",1)),float(ds.get("RescaleIntercept",0))
    raw=raw*slope+intercept
    _check(np.isfinite(raw).all() and np.ptp(raw)>0, "The image has no usable contrast.")
    return raw, None, dict(slices=1,flat=True,columns=shape[2],rows=shape[1],modality="MR")


def content_checks(volume):
    """Screen decoded planes in physical order before estimating anatomy.

    Exact equal values include signed zeros. Ordinary constant planes at the
    two ends are common with defacing or skull stripping. A constant plane
    between varying planes can be a dropout. Never fill or remove one.
    """
    seen = {}
    repeated = interior = varying = False
    previous_filled = True
    for i, plane in enumerate(volume):
        if plane.min() == plane.max():
            previous_filled = False
            continue
        if varying and not previous_filled:
            interior = True
        varying = previous_filled = True
        if repeated:
            continue
        # Keep only fingerprints and frame indices. Confirm a duplicate
        # with a value comparison, even when two fingerprints match.
        normalized = np.array(plane, copy=True, order='C')
        normalized[normalized == 0] = 0
        key = hashlib.sha256(normalized).digest()
        matches = seen.setdefault(key, [])
        repeated = any(np.array_equal(volume[j], plane) for j in matches)
        matches.append(i)
    return (['repeated'] if repeated else []) + (['blank'] if interior else [])


def _assemble(group, key, choice, opener, sizes, native=False):
    nz, ny, nx = choice["slices"], choice["rows"], choice["columns"]
    _check(nz <= 2048 and nz * ny * nx <= MAX_INPUT_VOXELS, "Series exceeds the input voxel limit.")
    _check(
        all(shape[1:] == (ny, nx) for _, shape in group), "Mixed image dimensions within a series."
    )
    volume = np.empty((nz, ny, nx), np.float32)
    uids = set()
    identity = None
    acquisition_types = set()
    review = series_scope.Review()
    positions = []
    spacing_tags = []
    frame_uid = None
    i = 0
    for entry, shape in group:
        ds = _read(entry, opener, sizes, False)
        _check(
            ds is not None
            and (ds.StudyInstanceUID, ds.SeriesInstanceUID) == key
            and _shape(ds) == shape,
            "The input changed during import.",
        )
        _check(
            ds.get("SOPInstanceUID")
            and ds.SOPInstanceUID not in uids
            and ds.SOPInstanceUID == ds.file_meta.MediaStorageSOPInstanceUID,
            "Missing, duplicate or inconsistent DICOM instance identifiers.",
        )
        uids.add(ds.SOPInstanceUID)
        # Compare linkage fields only inside this reader. No identifier is returned.
        signature=tuple(str(ds.get(k,"")) for k in ("PatientID","EchoNumbers","EchoTime",
                    "TemporalPositionIdentifier","AcquisitionContrast","MRAcquisitionType"))
        if identity is None:
            identity=signature
        _check(identity==signature,"Mixed participants, contrasts, echoes or time points. Select a single series.")
        _check(ds.get("BodyPartExamined","").upper() not in
               {"ABDOMEN","KNEE","CHEST","SPINE","PELVIS","HEART","NECK","CSPINE","TSPINE","LSPINE"},
               "Select a brain MRI.")
        acquisition_types.add(ds.get("MRAcquisitionType",""))
        if i == 0:
            frame_uid = ds.get("FrameOfReferenceUID")
        _check(frame_uid == ds.get("FrameOfReferenceUID"), "Inconsistent spatial reference frames.")
        review.add(ds,shape[0])
        raw = _pixels(ds, shape)
        for k in range(shape[0]):
            ip, ori, sp, hint, thick, m, b, frame_key = _values(ds, k)
            if i == 0:
                base_ori, base_sp, base_key = ori, sp, frame_key
            _check(frame_key == base_key, "Mixed echoes, time points or stacks. Choose one 3D volume.")
            _check(
                np.allclose(ori, base_ori, rtol=0, atol=1e-4)
                and np.allclose(sp, base_sp, rtol=1e-4, atol=1e-5),
                "Inconsistent orientation or in-plane pixel spacing.",
            )
            positions.append(ip)
            spacing_tags.append((hint, thick))
            np.multiply(raw[k], np.float32(m), out=volume[i])
            volume[i] += np.float32(b)
            if "PixelPaddingValue" in ds:
                lo, hi = sorted(
                    (ds.PixelPaddingValue, ds.get("PixelPaddingRangeLimit", ds.PixelPaddingValue))
                )
                volume[i][(raw[k] >= lo) & (raw[k] <= hi)] = 0
            i += 1
    del ds, raw
    row, col = base_ori
    normal = np.cross(row, col)
    normal /= np.linalg.norm(normal)
    positions = np.asarray(positions)
    proj = positions @ normal
    order = np.argsort(proj)
    diff = np.diff(proj[order])
    step = float(np.median(diff))
    _check(np.min(diff) > 0.02, "Duplicate slice positions. Select a single acquisition or echo.")
    tol = max(0.01, 0.01 * step)
    _check(
        step <= 10 and np.max(abs(diff - step)) <= tol,
        "Missing slices or irregular spacing. No gaps were filled.",
    )
    for hint, thick in spacing_tags:
        if hint is not None:
            _check(abs(float(hint) - step) <= tol, "Measured and declared slice spacing disagree.")
        if thick is not None:
            _check(
                np.isfinite(float(thick)) and float(thick) + tol >= step,
                "There is a gap between slice planes. Select a contiguous T1 series.",
            )
    first = positions[order[0]]
    expected = first + np.arange(nz)[:, None] * step * normal
    _check(
        np.max(np.linalg.norm(positions[order] - expected, axis=1)) <= max(0.08, tol),
        "The slice origins drift across the stack. Use a single, regular acquisition.",
    )
    if not np.array_equal(order, np.arange(nz)):
        volume = volume[order]
    _check(
        np.isfinite(volume).all() and float(volume.max()) > float(volume.min()),
        "A volume with finite, varying intensities is required.",
    )
    # DICOM row cosine points along increasing column index (x); its physical
    # step is PixelSpacing[1]. The input to NiBabel is indexed x,y,z.
    dy, dx = map(float, base_sp)
    affine = np.eye(4)
    affine[:3, :3] = np.column_stack([row * dx, col * dy, normal * step])
    affine[:3, 3] = first
    affine[:2, :] *= -1  # LPS to RAS
    flags = set(review.reasons(order)) | set(content_checks(volume))
    reasons = [key for key in series_scope.WARNINGS if key in flags]
    if native:
        sar=affine[np.ix_([2,1,0,3],[2,1,0,3])]
        # Use a local coordinate system. Absolute scanner positions stay private.
        sar[:3,3]=0
        sizes3=[dx,dy,step]
        extent=np.abs(sar[:3,:3]) @ np.array(volume.shape)
        _check(extent.max()<=420 and np.prod(np.ceil(extent))<=38_000_000,
               "Field of view too large. Select a compact structural T1 series.")
        oblique=bool(np.min(np.max(abs(np.vstack([base_ori,normal])), axis=1))<0.99999)
        return volume,sar,dict(series=choice["id"],slices=nz,rows=ny,columns=nx,
            source_spacing_mm=sizes3,modality="MR",oblique=oblique,flat=False,
            nominal_thickness_mm=(review.thicknesses[0][0] if
                "thickness" not in flags and len(review.thicknesses)==nz else None),
            confirmed_3d="3D" in acquisition_types,explicit_2d="2D" in acquisition_types,
            sequence=choice["sequence"],inspection=reasons)
    _check(not reasons,'Use a complete original pre-contrast structural 3D T1 series.')
    image = nib.Nifti1Image(volume.transpose(2, 1, 0), affine)
    extent = np.abs(affine[:3, :3]) @ np.array([nx - 1, ny - 1, nz - 1])
    _check(
        np.all(extent <= (MAX_SIDE - 1) * STEP),
        "The full field of view exceeds the 1.5 mm volume limit.",
    )
    out = resample_to_output(image, voxel_sizes=(STEP,) * 3, order=1, mode="constant", cval=0)
    _check(
        max(out.shape) <= MAX_SIDE and min(out.shape) >= 2, "Unsupported resampled volume shape."
    )
    result = np.ascontiguousarray(np.asarray(out.dataobj).transpose(2, 1, 0), dtype=np.float32)
    _check(
        np.isfinite(result).all() and float(result.max()) > float(result.min()),
        "No usable resampled image contrast.",
    )
    meta = dict(
        series=choice["id"],
        slices=nz,
        rows=ny,
        columns=nx,
        source_spacing_mm=[dx, dy, step],
        shape_zyx=list(result.shape),
        spacing_mm=STEP,
        orientation="RAS+",
        modality="MR",
        oblique=bool(np.min(np.max(abs(np.vstack([base_ori, normal])), axis=1)) < 0.99999),
    )
    return result, STEP, meta


def load_volume(path, series=None, *, native=False):
    """Load one series, or raise SeriesSelectionRequired with numeric IDs.

    The ordinal belongs to this source only. No dataset names, UIDs, file paths
    or original scanner coordinates are exposed in the response. This is not a
    de-identification tool. Only process approved, already de-identified input.
    """
    with _LOCK, warnings.catch_warnings():
        # A parsing warning can contain raw DICOM text. Prevent it reaching the
        # application log without changing log levels for other threads.
        warnings.simplefilter("ignore")
        ident = threading.get_ident()
        logger = logging.getLogger("pydicom")

        def silence(record):
            return record.thread != ident

        logger.addFilter(silence)
        try:
            with _sources(MemoryFile(path) if isinstance(path,bytes) else Path(path)) as (entries, opener, sizes):
                groups, choices = _index(entries, opener, sizes, native)
                if series is None and len(choices) > 1:
                    raise SeriesSelectionRequired([c for _, c in choices])
                for key, choice in choices:
                    if series is None or str(series) == choice["id"]:
                        if native and choice["slices"]==1:
                            return _flat(groups[key],opener,sizes)
                        return _assemble(groups[key], key, choice, opener, sizes,native)
                raise DicomError("Series selection is unavailable. Select again.")
        except DicomError:
            raise
        except Exception:
            raise DicomError(
                "Cannot read this input. Check DICOM format, image geometry and archive integrity."
            ) from None
        finally:
            logger.removeFilter(silence)

def read_scan(path, series=None):
    """Original DICOM planes in ascending spatial order, without downsampling."""
    return load_volume(path,series,native=True)
