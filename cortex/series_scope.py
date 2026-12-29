"""Screen explicit DICOM evidence outside Cortex's noncontrast 3D T1 scope.

Only fixed category names may leave the reader. A missing label never proves
that a sequence is suitable. Operator verification remains necessary.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import chain

# PS3.6 tag (0020,9168) is newer than the bundled pydicom dictionary.
TOTAL_FRAMES=0x00209168
PARTS=('ConcatenationUID','SOPInstanceUIDOfConcatenationSource',
       'InConcatenationNumber','InConcatenationTotalNumber',
       'ConcatenationFrameOffsetNumber',TOTAL_FRAMES)
TAGS=[*PARTS,'AngioFlag','VolumetricProperties','VolumeBasedCalculationTechnique',
      'ContrastBolusAgent','ContrastBolusAgentSequence','ContrastBolusUsageSequence',
      'ContrastBolusIngredient','ContrastBolusVolume','ContrastBolusTotalDose',
      'ContrastBolusStartTime','ContrastBolusAgentAdministered',
      'ContrastBolusAgentDetected','ContrastBolusAgentPhase','FrameType']

PROJECTIONS={'MIN_IP','MAX_IP','MIP','MINIP','VOLUME_RENDER','SURFACE_RENDER',
             'CURVED_MPR','DISTORTED','SAMPLED','NON_PARALLEL','PARALLEL',
             'LOCALIZER','SCOUT','PROJECTION','MOSAIC'}
PROCESSED={'MPR','RESAMPLED','SUBTRACTION','ADDITION','DIVISION','MULTIPLICATION',
           'MAXIMUM','MINIMUM','MEAN','ADC','DIFFUSION','PERFUSION','DYNAMIC',
           'ANGIO','CARDIAC','FLUOROSCOPY','SPECTROSCOPY','PHASE','MIXED',
           'REAL','IMAGINARY','T2','T2_STAR','FLUID_ATTENUATED'}
BOLUS={'POST_CONTRAST','POSTCONTRAST','CONTRAST_ENHANCED'}
ORIGINAL_ONLY={'projection','parts'}
WARNINGS={
    'projection':'Projection, localizer or uncertain geometry. Inspect original frames only. Choose the original 3D T1 series for reconstruction.',
    'parts':'Cortex cannot verify every part of this split acquisition. Inspect the received frames only. Obtain the complete original series.',
    'contrast':'The headers indicate possible contrast administration. Use a verified pre-contrast 3D T1 series for scoring.',
    'processed':'This sequence or reconstruction is outside the model’s scope. Use the original structural 3D T1 series for scoring.',
}


def text(ds,key):
    return str(ds.get(key,'') or '').strip().upper()


def codes(ds,key):
    value=ds.get(key)
    if not value:
        return set()
    if isinstance(value,str):
        value=value.split('\\')
    return {str(item).strip().upper() for item in value}


def contrast_flag(ds):
    for name in ('ContrastBolusAgent','ContrastBolusIngredient','ContrastBolusStartTime'):
        if text(ds,name) not in ('','NONE'):
            return True
    for name in ('ContrastBolusVolume','ContrastBolusTotalDose'):
        value=ds.get(name)
        if value is not None and value!='' and float(value)!=0.:
            return True
    return bool(ds.get('ContrastBolusAgentSequence'))


def contrast_frame(ds):
    return (text(ds,'ContrastBolusAgentDetected') not in ('','NO') or
            text(ds,'ContrastBolusAgentAdministered') not in ('','NO') or
            text(ds,'ContrastBolusAgentPhase') not in ('','PRE_CONTRAST'))


def risks(ds):
    """Review object, shared and every frame. Never trust a single leading frame."""
    result=set()
    if contrast_flag(ds):
        result.add('contrast')
    groups=chain((ds,),ds.get('SharedFunctionalGroupsSequence',()),
                 ds.get('PerFrameFunctionalGroupsSequence',()))
    for item in groups:
        for src in chain((item,),item.get('MRImageFrameTypeSequence',())):
            terms=codes(src,'ImageType')|codes(src,'FrameType')
            method=text(src,'VolumeBasedCalculationTechnique')
            if (terms&PROJECTIONS or text(src,'VolumetricProperties') not in ('','VOLUME') or
                    method not in ('','NONE','MPR')):
                result.add('projection')
            if (method=='MPR' or terms&PROCESSED or text(src,'AngioFlag') in ('Y','YES')
                    or text(src,'MRAcquisitionType')=='2D'):
                result.add('processed')
            if terms&BOLUS or contrast_frame(src):
                result.add('contrast')
        # Even one declared positive, ambiguous or incomplete use item is
        # enough to withhold. A negative item cannot cancel another signal.
        if 'ContrastBolusUsageSequence' in item:
            usage=item.get('ContrastBolusUsageSequence')
            if (not usage or any(text(agent,'ContrastBolusAgentAdministered')!='NO'
                                 or contrast_frame(agent) for agent in usage)):
                result.add('contrast')
    return result


def number_of_frames(ds):
    """Optional count as registered in PS3.6. Decode even with implicit VR."""
    if TOTAL_FRAMES not in ds:
        return None
    element=ds[TOTAL_FRAMES]
    if element.VR=='UL' and type(element.value) is int:
        return element.value
    if (element.VR=='UN' and isinstance(element.value,bytes) and len(element.value)==4
            and getattr(ds,'original_encoding',None)==(True,True)):
        return int.from_bytes(element.value,'little')
    return -1


def describe_part(ds,n):
    if not any(key in ds for key in PARTS):
        return None
    return (text(ds,'ConcatenationUID'),text(ds,'SOPInstanceUIDOfConcatenationSource'),
            ds.get('InConcatenationNumber'),ds.get('InConcatenationTotalNumber'),
            ds.get('ConcatenationFrameOffsetNumber'),number_of_frames(ds),n)


def complete(parts):
    """Require a verified final boundary from a declared part or frame count."""
    if not any(x is not None for x in parts):
        return True
    if None in parts or len(parts)<2:
        return False
    a,b=parts[0][:2]
    if not a or not b or any(data[:2]!=(a,b) for data in parts):
        return False
    indexes=[p[2] for p in parts]
    if not all(type(n) is int for n in indexes) or sorted(indexes)!=list(range(1,len(parts)+1)):
        return False
    counts={x[3] for x in parts if x[3] is not None}
    totals={x[5] for x in parts if x[5] is not None}
    if not (counts or totals) or (counts and counts!={len(parts)}):
        return False
    offset=0
    for _,_,_,_,first,_,n in sorted(parts,key=lambda x:x[2]):
        if first!=offset or n<=0:
            return False
        offset+=n
    return not totals or totals=={offset}


@dataclass
class Review:
    """Transient metadata only, discarded before returning pixels."""
    parts: list=field(default_factory=list,repr=False)
    issues: set=field(default_factory=set)

    def add(self,ds,n):
        self.parts.append(describe_part(ds,n))
        self.issues.update(risks(ds))

    def reasons(self):
        flags=self.issues.copy()
        if not complete(self.parts):
            flags.add('parts')
        return [key for key in WARNINGS if key in flags]
