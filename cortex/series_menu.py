"""Preliminary warnings for a single, already indexed in-memory upload.

Only the multi-series worker calls this module. It never decodes pixel values,
sends raw header text or decides whether a series may enter the model. Reuse
the exact bounded archive reader and contrast/thickness checks. A user's
choice still runs all the normal checks on the original bytes.
"""
from __future__ import annotations

import json
import logging
import threading
import warnings

from cortex import dicom_io as reader, series_scope as scope


# Keep the status message below the worker protocol's one-line limit,
# including for 64 series. Reserve space for metadata and newline.
MAX_LINE = 30_000
MAX_REVIEW_FRAMES = 16_384
# Only risks decidable before spatial sorting and pixel decoding. Ordinal
# order, physically duplicate planes and dropouts need the selected stack.
CHECKS = ('contrast', 'thickness', 'projection', 'parts', 'derived',
          'processed', 'timing')


def _limit(items):
    size = len(json.dumps({'choices': items}, ensure_ascii=True))
    if size > MAX_LINE:
        raise reader.DicomError('Too many series details. Export one complete 3D T1 series.')
    return items


def _collect(payload):
    groups = {}
    examined = 0
    with reader._sources(reader.MemoryFile(payload)) as (entries, opener, sizes):
        for entry in entries:
            # Same preamble, metadata checks and allowlist as full import.
            # Never call pixel_array. Release each instance before the next.
            d = reader._read(entry, opener, sizes, False)
            if d is None:
                continue
            key = (d.StudyInstanceUID, d.SeriesInstanceUID)
            frames, rows, cols = reader._shape(d)
            if key not in groups:
                if len(groups) >= reader.MAX_SERIES:
                    raise ValueError('Series count')
                groups[key] = (scope.Review(), [], set())
            review, shapes, contrasts = groups[key]
            examined += frames
            if examined > MAX_REVIEW_FRAMES:
                raise ValueError('Header review limit')
            shapes.append((frames, rows, cols))
            contrasts.add(scope.text(d, 'AcquisitionContrast'))
            if (scope.text(d, 'RecognizableVisualFeatures') == 'YES'
                    or scope.text(d, 'PatientIdentityRemoved') == 'NO'
                    or scope.text(d, 'BurnedInAnnotation') == 'YES'):
                review.issues.add('privacy')
            review.add(d, frames)
            del d
    return list(groups.values())


def _decorate(item, group, number):
    review, shapes, contrasts = group
    n = sum(s[0] for s in shapes)
    rows, cols = shapes[0][1:]
    if (item['id'], item['slices'], item['rows'], item['columns']) != (str(number), n, rows, cols):
        raise ValueError('Series index mismatch')
    # A physical ordering is not available here. Defer the stack check.
    risks = set(review.reasons(order=None))
    flags = [key for key in CHECKS if key in risks]
    if 'privacy' in review.issues:
        flags.insert(0, 'privacy')
    if len(set(s[1:] for s in shapes)) > 1:
        flags.append('dimensions')
    if min(n, rows, cols) < 64:
        flags.append('extent')
    sequence = item['sequence'] if len(contrasts) == 1 else 'Mixed'
    if sequence == 'Mixed':
        flags.append('mixed')
    # Do not describe a first header's nominal thickness as the measured
    # step between planes. The importer checks true spacing on selection.
    thickness = None
    if 'thickness' not in risks and review.thicknesses and len(review.thicknesses) == n:
        mm = review.thicknesses[0][0]
        if mm is not None and mm >= .001:
            thickness = round(mm, 3)
    return dict(item, sequence=sequence, hints=flags, nominal=thickness)


def choices(payload, indexed):
    """Retain original order and IDs. Never equate missing hints with approval."""
    if type(payload) is not bytes or not 0 < len(payload) <= reader.MAX_ARCHIVE:
        raise reader.DicomError('Select the original complete DICOM archive.')
    if not 2 <= len(indexed) <= reader.MAX_SERIES:
        raise reader.DicomError('Select a single complete series.')
    logger = logging.getLogger('pydicom')
    ident = threading.get_ident()

    def silence(record):
        return record.thread != ident

    with reader._LOCK, warnings.catch_warnings():
        warnings.simplefilter('ignore')
        logger.addFilter(silence)
        try:
            groups = _collect(payload)
            output = [_decorate(item, group, i)
                      for i, (item, group) in enumerate(zip(indexed, groups, strict=True), 1)]
        except Exception:
            # Defer to the normal selected-series import. Discard any partial
            # hints, avoid leaking parser messages, never change the selection.
            output = [dict(item, hints=['unverified'], nominal=None) for item in indexed]
        finally:
            logger.removeFilter(silence)
    return _limit(output)
