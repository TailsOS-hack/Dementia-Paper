"""Screen explicit DICOM evidence outside Cortex's noncontrast 3D T1 scope.

Only fixed category names may leave the reader. A missing label never proves
that a sequence is suitable. Operator verification remains necessary.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import chain
import math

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
           'REAL','IMAGINARY','T2','T2_STAR','FLUID_ATTENUATED',
           'DWI','ASL','DTI','T1_MAP','T2_MAP','TOF','EPI','TRACEW','B0_MAP'}
BOLUS={'POST_CONTRAST','POSTCONTRAST','CONTRAST_ENHANCED'}
ORIGINAL_ONLY={'projection','parts','stack','repeated','blank'}
WARNINGS={
    'projection':'Projection, localizer or uncertain geometry. Inspect original frames only. Choose the original 3D T1 series for reconstruction.',
    'parts':'Cortex cannot verify every part of this split acquisition. Inspect the received frames only. Obtain the complete original series.',
    'stack':'Slice numbers are incomplete or inconsistent with the stack. Inspect the received frames only. Obtain the original complete series.',
    'repeated':'Identical image content at different slice positions. Inspect original frames only. Check the original export for copied or missing frames.',
    'blank':'A uniform frame lies between frames with varying signal. Inspect original frames only. Check for missing data in the original export.',
    'derived':'A derived or secondary image is marked in this series. Use the original 3D T1 acquisition for scoring.',
    'thickness':'Slice thickness is missing, inconsistent or above 2 mm. You can inspect the scan. For scoring, select an original 3D T1 series with verified thin slices.',
    'timing':'Acquisition settings differ or are incomplete across images. Select a single consistent 3D T1 series for scoring.',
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


TIMING=(('RepetitionTime',),('FlipAngle',),('InversionTime','InversionTimes'))
ACQUISITION=('MRTimingAndRelatedParametersSequence','MRModifierSequence')
EXCLUDED=('MRDiffusionSequence','MRArterialSpinLabelingSequence','FunctionalMRSequence')
TAGS.extend([*ACQUISITION,*EXCLUDED,'ArterialSpinLabelingContrast',
             'PhaseContrast','TimeOfFlightContrast','DiffusionBValue','DiffusionDirectionality',
             'EchoPlanarPulseSequence','ScanningSequence',
             'RepetitionTime','FlipAngle','InversionTime','InversionTimes','FrameContentSequence',
             'MRImageFrameTypeSequence','InStackPositionNumber','StackID'])


def nonstructural(item):
    """Presence of an explicit alternative sequence outweighs a generic T1 label."""
    # A classic structural export can carry a lone zero b-value. A diffusion
    # macro, directionality, EP flag or diffusion label still blocks a score.
    if 'DiffusionBValue' in item:
        try:
            if float(item.DiffusionBValue)!=0:
                return True
        except (TypeError,ValueError,OverflowError):
            return True
    return (any(key in item for key in EXCLUDED) or 'EP' in codes(item,'ScanningSequence')
            or text(item,'DiffusionDirectionality') not in ('','NONE')
            or text(item,'ArterialSpinLabelingContrast') not in ('','NONE','NO')
            or any(text(item,key) in ('YES','Y') for key in
                   ('PhaseContrast','TimeOfFlightContrast','EchoPlanarPulseSequence')))


def settings(item):
    """Numbers only, across standard locations. Invalid or conflicting values block scoring."""
    result=[[] for _ in TIMING]
    if item is None:
        return result
    check=[item]
    for key in ACQUISITION:
        if key in item:
            items=item.get(key)
            if not items or len(items)!=1:
                raise ValueError('Unexpected acquisition parameters')
            check.append(items[0])
    for source in check:
        for i,keys in enumerate(TIMING):
            for key in keys:
                if key in source and source.get(key) not in (None,''):
                    value=float(source.get(key))
                    if not math.isfinite(value) or value<0:
                        raise ValueError('Invalid acquisition setting')
                    result[i].append(value)
    return result


def parameters(ds,shared,local):
    """Resolve each frame, including settings inherited from object and shared groups."""
    combined=[]
    for tags in zip(settings(ds),settings(shared),settings(local),strict=True):
        found=[n for values in tags for n in values]
        if found and not math.isclose(max(found),min(found),rel_tol=1e-5,abs_tol=1e-4):
            raise ValueError('Conflicting timing fields')
        combined.append(found[-1] if found else None)
    return tuple(combined)


def uniform(frames):
    """Absence throughout is different from absence for a subset of frames."""
    for column in zip(*frames,strict=True):
        known=[v for v in column if v is not None]
        if known and (len(known)!=len(column) or
                      not math.isclose(max(known),min(known),rel_tol=1e-5,abs_tol=1e-4)):
            return False
    return True


def thickness(ds, shared, local):
    """Resolve nominal thickness separately from distance between slice centers."""
    found = []
    for item in (ds, shared, local):
        if item is None:
            continue
        measures = item.get('PixelMeasuresSequence', ())
        if measures is None or len(measures) > 1:
            raise ValueError('Uncertain pixel measures')
        for group in chain((item,),measures):
            value = group.get('SliceThickness')
            if value is None or value == '':
                continue
            mm = float(value)
            if not 0 < mm <= 2.0:
                raise ValueError('Unsupported nominal slice thickness')
            found.append(mm)
    if not found or not math.isclose(min(found),max(found),rel_tol=1e-5,abs_tol=1e-4):
        raise ValueError('Unverified slice thickness')
    return found[0]


def ordinal(ds,shared,local):
    """Accept at most one declared index and require the stack identifier in that item."""
    values=[]
    for item in (ds,shared,local):
        if item is None:
            continue
        for group in chain((item,),item.get('FrameContentSequence',())):
            if 'StackID' in group or 'InStackPositionNumber' in group:
                n=group.get('InStackPositionNumber')
                if type(n) is not int or n<=0 or not text(group,'StackID'):
                    return 0
                values.append(n)
    if not values:
        return None
    return values[0] if len(values)==1 else 0


def single_stack(values,order):
    """Conservative screen. Use measured positions for ordering, not frame or file order."""
    if not any(v is not None for v in values):
        return True
    if order is None or len(order)!=len(values):
        return False
    sequence=[values[i] for i in order]
    expected=list(range(1,len(sequence)+1))
    return sequence==expected or sequence==expected[::-1]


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
            if terms&{'DERIVED','SECONDARY'}:
                result.add('derived')
            if nonstructural(src):
                result.add('processed')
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
    values: list=field(default_factory=list,repr=False)
    stack: list=field(default_factory=list,repr=False)
    thicknesses: list=field(default_factory=list,repr=False)

    def add(self,ds,n):
        self.parts.append(describe_part(ds,n))
        self.issues.update(risks(ds))
        shared=ds.get('SharedFunctionalGroupsSequence',())
        common=shared[0] if shared else None
        frames=ds.get('PerFrameFunctionalGroupsSequence',())
        # The geometry reader separately validates frame cardinality.
        if len(shared)>1 or (frames and len(frames)!=n):
            self.issues.add('stack')
            return
        for index in range(n):
            local=frames[index] if frames else None
            self.stack.append(ordinal(ds,common,local))
            try:
                self.thicknesses.append((thickness(ds,common,local),))
            except (TypeError,ValueError,OverflowError):
                self.issues.add('thickness')
            try:
                self.values.append(parameters(ds,common,local))
            except (TypeError,ValueError,OverflowError):
                self.issues.add('timing')

    def reasons(self,order=None):
        flags=self.issues.copy()
        if not single_stack(self.stack,order):
            flags.add('stack')
        if not uniform(self.thicknesses):
            flags.add('thickness')
        if not uniform(self.values):
            flags.add('timing')
        if not complete(self.parts):
            flags.add('parts')
        return [key for key in WARNINGS if key in flags]
