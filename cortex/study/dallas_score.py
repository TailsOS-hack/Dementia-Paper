"""WHV-D1. Frozen full-volume inference. No workbook or PET access."""
from __future__ import annotations
import argparse
from pathlib import Path
import time
import numpy as np
import torch
from cortex import anatomy,geometry,inference,networks,readout,scan
from cortex.study import dallas_audit,freeze,harmony_prepare
from cortex.study.cache import private,write_json
from cortex.study.overlap import read
from cortex.study.prepare import digest,require


REGIONS = {'Hippocampus':(17,53),'LatVent':(4,43),'ThalamusProper':(10,49),
           'Amygdala':(18,54),'InfLatVent':(5,44)}
SIZE=957


def physical(labels,matrix):
    geometry.verify(matrix)
    cell=abs(float(np.linalg.det(matrix[:3,:3])))
    require(np.isfinite(cell) and cell>0 and labels.ndim==3,'Invalid voxel volume')
    counts=np.bincount(labels.ravel(),minlength=60)
    return {k:[cell*int(counts[n]) for n in pair] for k,pair in REGIONS.items()}


def process(path,src,model):
    if not src['axes']:
        return dict(accepted=False,failure='Ambiguous release axes')
    try:
        raw,matrix=harmony_prepare.volume(path)
        structures,c=scan.analyze(raw,matrix)
    except ValueError as exc:
        return dict(accepted=False,failure=str(exc)[:200])
    require(c.coverage['brain']==c.coverage['covered'] and c.coverage['acquired']==src['planes'],
            'Brain or frame coverage mismatch')
    x=c.features
    item=model.explain(x)
    seg=physical(structures.original_labels,matrix)
    volumes=x[2:].sum((1,2,3),dtype='d')/x[1].sum(dtype='d')
    explanation=readout.explain_readout(model,x,item.probability)
    return dict(accepted=True,p=item.probability,positive=item.display(x[1]>.1,'AD') is not None,
                coverage=c.coverage,parity=item.error,regions=seg,
                fractions=dict(zip(geometry.CHANNELS[2:],volumes.tolist(),strict=True)),
                readout=explanation)


def signature(root):
    state={'version':'WHV-D1','lock':digest(root/'run/lock.json'),
           'audit':digest(root/'dallas/audit.json'),'atlas':anatomy.MODEL_DIGEST,
           'code':digest(Path(__file__))}
    for m in (anatomy,geometry,scan,networks,inference,readout,harmony_prepare,dallas_audit,freeze):
        state[m.__name__]=digest(Path(m.__file__))
    return state


def verify_case(r,src,proof):
    require(r['digest']==src['digest'] and r['proof']==proof,'Inference inputs changed')
    if r['accepted']:
        c=r['coverage']
        require(c['brain']==c['covered'] and c['acquired']==src['planes'] and
                0<=r['p']<=1 and 0<=r['parity']<=inference.TOLERANCE,'Invalid cached result')
    else:
        require('failure' in r and 'p' not in r,'Failed case with a score')


def complete(out,scans,proof):
    hashes=[]
    for i,src in enumerate(scans):
        p=out/f'{i:04}.json'
        verify_case(read(p),src,proof)
        hashes.append(digest(p))
    require(len(hashes)==SIZE,'Unaccounted scans')
    result=dict(proof=proof,hashes=hashes)
    dest=out/'finished.json'
    if dest.exists():
        require(read(dest)==result,'Earlier result changed')
    else:
        write_json(dest,result)
    return result


def score(root,out,start=0,stride=1):
    require(stride>0 and 0<=start<stride,'Invalid shard')
    private(out)
    torch.set_num_threads(2)
    scans=dallas_audit.validate(root,read(root/'dallas/audit.json'))
    lock=freeze.verify_lock(root/'tensors',root/'run')
    require(lock['candidate']=='E','Unexpected frozen candidate')
    model=inference.Ensemble.load(root/'run/frozen/E.pt',lock['arms']['E']['sha256'])
    state=signature(root)
    status=out/'method.json'
    if status.exists():
        require(read(status)==state,'Run changed. Use a fresh directory.')
    else:
        write_json(status,state)
    proof=digest(status)
    for i in range(start,len(scans),stride):
        src=scans[i]
        path=root/'dallas/images'/src['file']
        entry=out/f'{i:04}.json'
        require(not path.is_symlink() and digest(path)==src['digest'],'Original file changed')
        if entry.exists():
            verify_case(read(entry),src,proof)
            continue
        begin=time.monotonic()
        r=process(path,src,model)
        r.update(digest=src['digest'],proof=proof,seconds=time.monotonic()-begin)
        verify_case(r,src,proof)
        write_json(entry,r)
        print(f'Dallas · item {i+1}/{len(scans)} · {r["seconds"]:.1f} s',flush=True)
    require(signature(root)==state,'Method changed during inference')
    if all((out/f'{i:04}.json').exists() for i in range(len(scans))):
        complete(out,scans,proof)
        print('Dallas scores sealed before workbook join.',flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('out',type=Path)
    cli.add_argument('--start',type=int,default=0)
    cli.add_argument('--stride',type=int,default=1)
    args=cli.parse_args()
    score(args.root,args.out,args.start,args.stride)
