"""Private regression test for a packaged Cortex build, using training inputs only.

No subject identifier, source header or clinical date is placed in the generated
DICOM. The voxel data are protected even without headers. Do not export them.
"""
from __future__ import annotations
import argparse
from pathlib import Path
from io import BytesIO
import zipfile
import subprocess
import json
import numpy as np
import torch
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, MRImageStorage, generate_uid

from cortex.dicom_io import read_scan
from cortex.geometry import prepare,reslice
from cortex.inference import Ensemble
from cortex.scene import decode
from cortex.sensitivity import source_profile
from cortex.study.cache import private,write_json
from cortex.study.fit import manifest,load_array
from cortex.study.freeze import verify_lock
from cortex.study.prepare import as_byte,digest,require


def encode(volume,compressed=False):
    """Lossless, integer 1 mm fixture with reversed in-plane axes and shuffled files."""
    raw=volume[:,::-1,::-1].astype('<u2')
    require(np.array_equal(raw,volume[:,::-1,::-1]),'Requires exact integer samples')
    d=Dataset()
    d.file_meta=FileMetaDataset()
    d.file_meta.TransferSyntaxUID=ExplicitVRLittleEndian
    if compressed:
        import imagecodecs as ic
        from pydicom.uid import JPEGLosslessSV1,JPEG2000Lossless
        from pydicom.encaps import encapsulate
        d.file_meta.TransferSyntaxUID=JPEGLosslessSV1 if len(raw)==160 else JPEG2000Lossless
        d.LossyImageCompression='00'
    d.SOPClassUID=MRImageStorage
    d.SeriesInstanceUID,d.StudyInstanceUID,d.FrameOfReferenceUID=[generate_uid() for _ in range(3)]
    d.Modality,d.BodyPartExamined,d.MRAcquisitionType='MR','HEAD','3D'
    d.SamplesPerPixel,d.Rows,d.Columns=1,*raw.shape[1:]
    d.BitsAllocated=d.BitsStored=16
    d.HighBit,d.PixelRepresentation=15,0
    d.PhotometricInterpretation='MONOCHROME2'
    d.PixelSpacing,d.SliceThickness,d.SpacingBetweenSlices=[1.,1.],1.,1.
    d.ImageOrientationPatient=[1,0,0,0,1,0]
    d.AcquisitionContrast='T1'
    d.BurnedInAnnotation='NO'
    out=BytesIO()
    with zipfile.ZipFile(out,'w',zipfile.ZIP_STORED) as archive:
        for j,i in enumerate(np.random.default_rng(995).permutation(len(raw))):
            d.SOPInstanceUID=generate_uid()
            d.InstanceNumber=j+1
            d.ImagePositionPatient=[0.,0.,float(i)]
            if compressed:
                plane=np.ascontiguousarray(raw[i])
                if len(raw)==160:
                    bits=ic.jpeg8_encode(plane,lossless=True,predictor=1,bitspersample=16)
                else:
                    bits=ic.jpeg2k_encode(plane,codecformat='J2K',reversible=True,bitspersample=16,
                                         numthreads=1)
                d.PixelData=encapsulate([bits])
                d['PixelData'].is_undefined_length=True
            else:
                d.PixelData=raw[i].tobytes()
            entry=BytesIO()
            d.save_as(entry,enforce_file_format=True)
            archive.writestr(f'image-{j}.dcm',entry.getvalue())
    return out.getvalue()


def worker(resources,payload):
    p=subprocess.run([resources/'runtime/bin/python3.12','-I','-B',resources/'cortex/worker.py'],
                     input=payload,cwd=resources,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,timeout=900)
    require(p.returncode==0,'Packaged worker failed')
    stream=BytesIO(p.stdout)
    while True:
        header=json.loads(stream.readline(32768))
        require('error' not in header and 'choices' not in header,'Unexpected import error')
        if 'bytes' in header:
            scene=stream.read()
            require(len(scene)==header['bytes'],'Truncated scene')
            return decode(scene)


def verify_alternatives(net,case,frame,info,arrays):
    """Replay the viewer's analytic maps via independent terminal-layer gradients.

    The two audit fixtures must have usable positive support on both alternatives.
    This audit is stricter than the generic viewer, which hides unavailable maps.
    """
    from cortex.study import reference_fields as x4,reference_bounds as x5
    require(info['format']==3 and net.arm=='E','Expected map comparison')
    meta=info['comparison']
    views=meta['views']
    require(len(views)==2 and {v['key'] for v in views}=={'foreground','tissue'},
            'Both alternate maps are required for this fixture')
    x=case.features
    modes,checks,called=x4.calculate(x,net,info['analysis']['p'])
    changes,factor,_=x5.reconstruct(x,net,modes,called)
    mask=x[1]>.1
    metrics=x4.compare(modes,mask,called)
    sign=1. if called else -1.
    stats,_=x5.assess(sign*modes['original']['field'][mask],sign*modes['foreground']['field'][mask],
                      sign*changes[:,mask],factor)

    def check_value(actual,expected):
        if actual is None or expected is None:
            require(actual is expected,'Eligibility differs')
        else:
            require(np.isfinite(actual) and abs(actual-expected)<1e-8,'Map statistic changed')
    check_value(meta['reversible'],stats.get('top_both'))
    check_value(meta['wide'],stats.get('top_wide'))
    brain=x[1]>np.finfo(np.float32).eps
    segments=arrays['labels']
    errors=[]
    for view in views:
        name=view['key']
        check_value(view['overlap'],metrics[name+'_predicted_dice'])
        field=np.maximum(sign*modes[name]['field'],0.)
        check_value(view['outside'],float(field[~brain].sum()/field.sum()))
        check_value(view['positiveFraction'],float(np.mean(field[brain]>1e-12)))
        def project(layer):
            y=reslice(layer,case.projector.grid,frame,segments.shape).copy()
            y[segments==0]=0
            return y
        peak=np.quantile(field[brain & (field>0)],.995)
        color=project(np.where(brain,np.minimum(field/peak,1.),0.).astype('f'))
        byte_error=int(np.max(np.abs(np.rint(np.clip(color,0,1)*255)-arrays[name])))
        require(byte_error<=1,'Alternative projection does not match the displayed field')
        raw=project(field)
        require(np.array_equal(np.unravel_index(np.argmax(raw),raw.shape),view['peak']),
                'Peak points to the wrong location')
        fractions=[]
        total=raw.sum()
        for labels,key in [(segments,'regions'),(arrays['detail'],'parcels')]:
            for region in info[key]:
                fractions.append(float(raw[labels==region['id']].sum()/total))
        share_error=float(np.max(np.abs(np.asarray(fractions)-view['shares'])))
        require(share_error<=1e-8,'Regional shares differ')
        errors.append(dict(key=name,share_error=share_error,byte_error=byte_error))
    return dict(maps=errors,score_error=checks['score'],bounds=True,peaks=True,overlap=True)


def verify_experiment(net, case, frame, info):
    """Replay all 54 edits and verify the coordinate transform without a viewer."""
    from cortex.study import intervention_check as replay, intervention_study as experiment
    obj=info.get('experiment',{})
    require(obj.get('version')=='WHV-E3' and set(obj.get('views',{}))==set(replay.VIEWS),
            'Missing packaged map check')
    matrix=np.asarray(obj['frame'])
    require(matrix.shape==(4,4) and np.isfinite(matrix).all(), 'Wrong block coordinate system')
    indices=np.indices((16,16,16),dtype=float).reshape(3,-1)
    centers=np.vstack([indices*4+1.5,np.ones(indices.shape[1])])
    # Explicit contraction avoids spurious BLAS status flags on large,
    # narrow matrix products with the macOS Accelerate backend.
    position=np.einsum('ij,jk->ik',np.linalg.solve(frame,case.projector.grid),centers)
    projected=np.einsum('ij,jk->ik',matrix,position)
    error=float(np.max(np.abs(projected[:3]-indices-.5)))
    require(error<1e-8 and np.allclose(projected[3],1.) and
            np.array_equal(np.floor(projected[:3]),indices),'Incorrect displayed block positions')
    x=case.features
    original=net.explain(x)
    require(original.probability==info['analysis']['p'] and
            ('AD' if original.called_ad else 'CN')==info['analysis']['target'],
            'Different original decision')
    states=[m.state_dict() for m in net.models]
    cal=dict(slope=net.slope,offset=net.offset)
    baseline,members=replay.direct(x,states,cal)
    require(baseline==original.probability and members==original.raw,'Changed logits')
    fields=experiment.fields(net,x,original)
    blurred=replay.filter_axes(x)
    edits=0
    maximum=0.
    for name in replay.VIEWS:
        row=obj['views'][name]
        n,difference=replay.replay(x,blurred,fields[name],row,baseline,original.called_ad,states,cal,True)
        require(n==18 and 'unavailable' not in row, 'Expected complete experiment for this fixture')
        edits+=n
        maximum=max(maximum,difference)
    return dict(edits=edits,block_centers=indices.shape[1],frame=error,maximum=maximum,
                fingerprint=experiment.checksum(obj))


def verify_cutoff(expected,observed,lock,tensors):
    """Independent brute-force omission check on the fixed validation rule."""
    from itertools import combinations
    y=[r['y'] for r in manifest(tensors) if r['split']=='train']
    scores=[sum(row)/3 for row in lock['arms']['E']['oof_logits']]
    require(len(scores)==len(y)==32 and sum(y)==21,'Wrong calibration cohort')
    raw=sum(expected.raw)/3
    changes={}
    for d in (0,1,2):
        count=0
        for sorted_out in combinations(range(len(y)),d):
            keep=[s for j,s in enumerate(scores) if j not in sorted_out and y[j]]
            # Highest possible raw cutoff preserving 90% empirical sensitivity.
            t=max(v for v in keep if 10*sum(s>=v for s in keep)>=9*len(keep))
            count+=int((raw>=t)!=expected.called_ad)
        changes[d]=count
    minimum=next((n for n in (1,2) if changes[n]),0)
    require(changes[0]==0 and observed.get('cutoff')==dict(near=False,minimum=minimum),
            'Cutoff summary changed or is too close to reproduce')
    return True


def audit(resources,source,tensors,run,out,compressed=False,comparison=False,cutoff=False,experiment=False):
    private(out)
    resources=resources.resolve()
    lock=verify_lock(tensors,run)
    arm=lock['candidate']
    net=Ensemble.load(run/'frozen'/f'{arm}.pt',lock['arms'][arm]['sha256'])
    require(digest(resources/'cortex/weights/candidate.pt')==net.fingerprint,'Wrong packaged candidate')
    torch.set_num_threads(4)
    seen=set()
    records=[]
    for i,row in enumerate(manifest(tensors)):
        if row['split']!='train' or row['coverage']['acquired'] in seen:
            continue
        seen.add(row['coverage']['acquired'])
        path=source/f'case_{i:03}.npz'
        with load_array(tensors,i,row) as ar:
            require(str(ar['source'])==digest(path),'Development cache changed')
            reference=ar['x']
            grid=ar['grid']
        with np.load(path,allow_pickle=False) as f:
            v,labels=f['volume'],f['labels']
        data=encode(v,compressed)
        raw,affine,meta=read_scan(data)
        require(np.array_equal(raw,v[:,::-1,::-1]),'Lossy DICOM reassembly')
        expected=net.explain(reference if arm=='E' else reference[:1])
        print('Checking a training-only image through the packaged DICOM worker',flush=True)
        info,arrays=worker(resources,data)
        require(info['analysis'] and info['analysis']['identity']==net.fingerprint[:12] and
                info['mode']=='scan','No matched research prediction')
        require(np.array_equal(arrays['display'],as_byte(v)) and
                np.array_equal(arrays['original'],as_byte(v)[:,::-1,::-1]),'Display changed')
        require(np.array_equal(arrays['labels'],labels),'Segmentation differs')
        native=arrays['labels'][:,::-1,::-1]
        actual=prepare(raw,native,affine)
        err=float(np.max(abs(actual.features-reference)))
        require(err<1e-6,'Classifier input discrepancy')
        require(info['coverage']['covered']==row['coverage']['brain'] and
                info['coverage']['acquired']==len(v),'Plane coverage changed')
        orient=np.diag([1.,-1.,-1.,1.])
        orient[:3,3]=[0,v.shape[1]-1,v.shape[2]-1]
        require(np.allclose(orient,info['transform'],atol=1e-6) and
                np.allclose(orient@info['inverse'],np.eye(4),atol=1e-6),'Source coordinate error')
        observed=info['analysis']
        reduced=observed.get('members')
        votes=np.array(expected.raw)
        pairs=np.array([np.delete(votes,k).mean() for k in range(3)])
        probs=1./(1.+np.exp(-(net.slope*pairs+net.offset)))
        require(reduced is not None and abs(reduced['low']-probs.min())<1e-6 and
                abs(reduced['high']-probs.max())<1e-6 and
                reduced['changes']==int(np.sum((probs>=net.threshold)!=expected.called_ad)),
                'Member deletion summary changed')
        profile=observed.get('profile')
        verified_trace=source_profile(net,actual,native,expected.probability)
        require(profile is not None and profile['pixels']==verified_trace['pixels'] and
                profile['active']==verified_trace['active'] and
                np.allclose(profile['shares'],verified_trace['shares'],rtol=1e-6,atol=1e-10),
                'Source sensitivity differs in the packaged viewer')
        canonical=prepare(v,labels)
        baseline=source_profile(net,canonical,labels,expected.probability)
        frame_error=float(np.max(abs(np.asarray(profile['shares'])-baseline['shares'])))
        require(profile['pixels']==baseline['pixels'] and frame_error<=1e-6,
                'Source profile orientation mismatch')
        diff=abs(observed['p']-expected.probability)
        require(diff<=1e-6 and observed['threshold']==net.threshold
                and (observed['target']=='AD')==expected.called_ad,'Score or call changed')
        actual_explanation=net.explain(actual.features if arm=='E' else actual.features[:1])
        signed_error=float(np.max(abs(actual_explanation.signed-expected.signed)))
        require(signed_error<=1e-6,'Signed attribution changed')
        # Independently apply the display-only sub-roundoff occupancy rule.
        # Keep the same one-byte limit for the rendered overlay.
        mask=reference[1]>np.finfo(np.float32).eps
        require(np.array_equal(mask,actual.features[1]>np.finfo(np.float32).eps),
                'The rendering support differs by orientation')
        support=expected.display(mask)
        heat=arrays['heat']
        if support is None:
            require(not info['heat'] and not heat.any(),'Unexplained positive map')
            error=None
        else:
            mapped=reslice(support,grid,np.eye(4),v.shape)
            mapped[labels==0]=0
            target=np.rint(np.clip(mapped,0,1)*255).astype('u1')
            error=int(np.max(abs(heat.astype(int)-target)))
            require(info['heat'] and error<=1,'Map or orientation changed')
        records.append(dict(input_max_error=err,score_max_error=diff,members_verified=True,
                            coverage=info['coverage'],map_byte_error=error,
                            orientation=True,frame_error=frame_error,segmentation=True,parity=observed['error'],
                            signed_max_error=signed_error,readout_error=(observed.get('readout') or {}).get('error'),
                            structures=len(info['regions']),parcels=len(info['parcels'])))
        if cutoff:
            records[-1]['cutoff_verified']=verify_cutoff(expected,observed,lock,tensors)
            print('Checked both cutoff challenges against enumeration',flush=True)
        if comparison:
            records[-1]['comparison']=verify_alternatives(net,actual,affine@orient,info,arrays)
            print('Verified both alternate overlays, region shares, peaks, overlap and bounds',flush=True)
        if experiment:
            records[-1]['experiment']=verify_experiment(net,actual,affine@orient,info)
            print('Verified all displayed block centers and 54 model edits',flush=True)
        print('Verified input, all planes, coordinates, labels, classification and map',flush=True)
        del arrays,data,raw,native
    require(seen=={160,176} and len(records)==2,'Wrong audit inputs')
    report='compressed.json' if compressed else 'parity.json'
    write_json(out/report,dict(arm=arm,lock=digest(run/'lock.json'),records=records))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for k in ('resources','source','tensors','run','out'):
        cli.add_argument(k,type=Path)
    cli.add_argument('--compressed',action='store_true',help='Use independent lossless codecs')
    cli.add_argument('--comparison',action='store_true',help='Check both E reference variants via autograd')
    cli.add_argument('--cutoff',action='store_true',help='Verify WHV-U2 with all 528 calibration omissions')
    cli.add_argument('--experiment',action='store_true',help='Verify WHV-E3 edits on all three views')
    a=cli.parse_args()
    audit(a.resources,a.source,a.tensors,a.run,a.out,a.compressed,a.comparison,a.cutoff,a.experiment)
