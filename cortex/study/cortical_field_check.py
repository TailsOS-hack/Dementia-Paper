"""WHV-L18. Independent derivatives, logits, signed grids and decision counts."""
from __future__ import annotations

import argparse
from math import fsum, isfinite
from pathlib import Path

import numpy as np
from scipy.ndimage import zoom
import torch

from cortex.study import center_audit as audit, cortical_fields as test
from cortex.study.brainlat_release import packed, store
from cortex.study.overlap import read
from cortex.study.prepare import digest, require


def head(model,means):
    """Differentiate the score in pooled coordinates, including the nonlinear ratio."""
    fc = model.fc.weight.detach().numpy().ravel().astype('d')
    offset = float(model.fc.bias.detach().item())
    weights = model.regional.weight.detach().numpy().ravel().astype('d')
    center = model.centre.detach().numpy().astype('d')
    spread = model.spread.detach().numpy().astype('d')
    require(means.shape==(49,) and fc.shape==(40,) and weights.shape==(6,) and
            model.choice in ('Matched','Temporal') and np.isfinite(means).all(),'Wrong head')
    c,_,v,h,t,a,_,_,s = means[40:].tolist()
    denom = max(h+t,.000001)
    use = model.choice=='Temporal'
    inputs = np.array([-h,-a,-c,v,t/denom,-s if use else 0.])
    limit = np.tanh((inputs-center)/(2.*spread))
    terms = 2.*weights*limit
    image = fsum(fc*means[:40])
    baseline = fsum([image,offset,*terms[:-1]])
    raw = baseline+terms[-1]
    k = weights*(1.-limit**2)/spread
    tissue = np.array([-k[2],0.,k[3],-k[0],0.,-k[1],0.,0.,-k[5] if use else 0.])
    if h+t>=.000001:
        tissue[3] -= k[4]*t/denom**2
        tissue[4] = k[4]*h/denom**2
    else:
        tissue[4] = k[4]/denom
    return float(raw),baseline,np.r_[fc,tissue]


@torch.no_grad()
def analytical(group,x,field):
    result = np.zeros((16,16,16))
    original,removed,errors = [],[],[]
    for model in group:
        score, layer = model(x,field,capture=True)
        no_term = model.read(layer,neutral=True)[0].item()
        means = layer.mean((2,3,4))[0].numpy().astype('d')
        raw,neutral,direction = head(model,means)
        errors.extend([abs(raw-score.item()),abs(neutral-no_term)])
        original.append(score.item())
        removed.append(no_term)
        result += np.einsum('c,cijk->ijk',direction/(3*4096),layer[0].numpy(),optimize=False)
    require(max(errors)<=1.e-4,'Pooled head reconstruction mismatch')
    return result,original,removed,max(errors)


def verify_calls(raw,spec,stored):
    z,p = audit.scores(raw,spec)
    expected = dict(zero=z>=0,balanced=None,threshold=None)
    for key in ('balanced','threshold'):
        if spec[key] is not None:
            require(isfinite(p), 'Missing calibrated comparison')
            expected[key] = p>=spec[key]
    require(raw==stored['seed'] and z==stored['score'] and (p if isfinite(p) else None)==stored['p']
            and expected==stored['calls'],'Changed decision or score')


def inside(field,mask):
    lifted = zoom(field.astype('d'),4,order=1,mode='nearest',prefilter=False,grid_mode=True)
    positive = np.maximum(0.,lifted)
    if not np.any(positive):
        return None
    return 1.-float(positive[~mask].sum()/positive.sum())


def verify_one(group,x,field,spec,item,maps):
    require(maps.shape==(2,16,16,16) and maps.dtype==np.float32 and
            np.isfinite(maps).all(),'Incorrect saved fields')
    a,z,zero,err = analytical(group,x,field)
    b,reverse,_,err2 = analytical(group,x.flip(-1),field.flip(-1))
    for v,k in [(z,'original'),(zero,'neutral'),(reverse,'reversed')]:
        verify_calls(v,spec,item[k])
    other = np.stack([a,b[...,::-1]])
    gap = float(np.abs(other-maps).max())
    require(np.allclose(other,maps,atol=1.e-8,rtol=3.e-5),'Incorrect signed gradient or orientation')
    for k,m in zip(('inside','reversed_inside'),maps,strict=True):
        audit.equal(inside(m,x[0,1].numpy()>0),item[k],tol=2.e-6)
    u,v = maps.reshape(2,-1).astype('d')
    nu,nv = np.linalg.norm(u),np.linalg.norm(v)
    value = float(np.dot(u/nu,v/nv)) if nu and nv else None
    audit.equal(value,item['cosine'])
    return max(err,err2),gap


def distribution(values,doc):
    valid = sorted(v for v in values if v is not None)
    require(len(valid)==doc['defined'] and len(values)==doc['planned'],'Incorrect support')
    if not valid:
        require(doc['mean'] is None and doc['quantiles'] is None,'Absent values replaced')
        return
    audit.equal(fsum(valid)/len(valid),doc['mean'])
    for q,stored in zip((.05,.5,.95),doc['quantiles'],strict=True):
        f = q*(len(valid)-1)
        j = int(f)
        audit.equal(valid[j]+(f-j)*(valid[min(j+1,len(valid)-1)]-valid[j]),stored)


def check_summary(entries,doc):
    available = [v['arms'] for v in entries if v is not None]
    require(len(available)==doc['supported'] and len(entries)==doc['planned'] and
            set(doc['arms'])=={'Matched','Temporal'},'Lost inputs or incorrect arms')
    for arm,item in doc['arms'].items():
        rec = [v[arm] for v in available]
        for k in ('inside','reversed_inside','cosine'):
            distribution([v[k] for v in rec],item[k])
        for change in ('neutral','reversed'):
            diffs = [r[change]['score']-r['original']['score'] for r in rec]
            distribution(diffs,item[change]['change'])
            distribution(np.abs(diffs),item[change]['magnitude'])
            for key in ('threshold','balanced','zero'):
                cases = [r for r in rec if r['original']['calls'][key] is not None]
                changes = sum(r['original']['calls'][key]!=r[change]['calls'][key] for r in cases)
                require(item[change]['decisions'][key]==dict(available=len(cases),different=changes),
                        'Incorrect call changes')
    pairs = [(v['Temporal']['cosine'],v['Matched']['cosine']) for v in available]
    distribution([a-b if None not in (a,b) else None for a,b in pairs],doc['change_in_cosine'])


def run(root):
    torch.set_num_threads(2)
    folder = root/test.OUT
    stamp = digest(folder/'summary.json')
    doc = read(folder/'summary.json')
    require(doc['method']==test.identity(root)==read(folder/'method.json'), 'Wrong field method')
    rows,raw,cuts,_,proofs = test.audit.checked(root)
    directory = test.seal.fit.folder(root,True)
    networks = {m:{arm:test.audit.load_members(directory,proofs[1],m,arm)
                    for arm in ('Matched','Temporal')} for m in (3,5,6)}
    errors = []
    start = digest(root/test.seal.data.INPUT/'method.json')
    for i,(row,record) in enumerate(zip(rows,doc['records'],strict=True)):
        f = folder/f'{i:03}.npz'
        j = f.with_suffix('.json')
        require(not f.is_symlink() and not j.is_symlink(),'Unexpected link')
        if not row['accepted']:
            require(record is None and not f.exists() and not j.exists(),'Map on excluded scan')
            continue
        mask = 7-test.audit.BITS[row['origin']['center']]
        x,field = test.seal.arrays(root,row,start)
        require(read(j)==record and digest(f)==record['fields'] and record['i']==i
                and record['mask']==mask,'Incorrect spatial result')
        with np.load(f,allow_pickle=False) as z:
            require(set(z.files)==set(networks[mask]), 'Unexpected map arrays')
            for arm,group in networks[mask].items():
                rec = record['arms'][arm]
                require(rec['original']['seed']==raw[i][str(mask)][arm], 'Incorrect outer model')
                spec = cuts[str(mask)]['models'][arm]
                errors.append(verify_one(group,x,field,spec,rec,z[arm]))
        if (i+1)%20==0:
            print('L18 · separate gradient checks',i+1,'of',len(rows),flush=True)
    check_summary(doc['records'],doc['summary'])
    require(len(errors)==2*doc['summary']['supported'] and
            stamp==digest(folder/'summary.json'),'Incomplete spatial audit')
    proof = dict(source=stamp,code=digest(Path(__file__)),fields=2*len(errors),
                 scores=6*len(errors),maximum=np.max(errors,axis=0).tolist())
    store(folder/'recheck.json',packed(proof))
    print('L18 · verified signed fields',proof['fields'],'max errors',proof['maximum'])


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    run(cli.parse_args().root)
