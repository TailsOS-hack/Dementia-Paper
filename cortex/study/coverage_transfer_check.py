"""WHV-L19. Independent replay of file changes, mask measurements and paired estimates."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
from math import fsum
from pathlib import Path

import nibabel as nib
import numpy as np

from cortex import anatomy, geometry
from cortex.study import coverage_transfer_report as analysis
from cortex.study.brainlat_release import packed, store
from cortex.study.overlap import read
from cortex.study.prepare import digest, require


SETS = ('clean','zero','noise')
CHECKS = ('outer','variable','quiet')


def equal(a,b):
    if isinstance(b,dict):
        require(type(a) is dict and a.keys()==b.keys(), 'Different recording structure')
        for k,v in b.items():
            equal(a[k],v)
    elif isinstance(b,list):
        require(type(a) is list and len(a)==len(b), 'Missing observations')
        for x,y in zip(a,b,strict=True):
            equal(x,y)
    elif type(b) is float:
        require(type(a) is float and abs(a-b)<1.e-10,'Summary measurement differs')
    else:
        require(type(a) is type(b) and a==b,'Count or recorded decision differs')


def physical(image,mask,matrix,measured):
    require(image.shape==mask.shape and mask.dtype==np.uint8 and
            set(np.flatnonzero(np.bincount(mask.ravel())))<=set(anatomy.LABELS),
            'Bad stored anatomy')
    lo,hi = np.quantile(image,np.array([.1,99.9])/100.,method='linear')
    require(abs(measured['scale']-float(hi-lo))<1.e-9 and len(measured['faces'])==6,
            'Different intensity span or number of faces')
    areas = {k:[] for k in CHECKS}
    for side, panel in enumerate(measured['faces']):
        axis, high = divmod(side,2)
        cols = np.delete(matrix[:3,:3],axis,1)
        unit = float(np.linalg.norm(np.cross(cols[:,0],cols[:,1])))
        require(abs(panel['area']-unit)<=max(1.e-7,unit*1.e-7),'Incorrect physical area')
        pixels = image.swapaxes(axis,0)
        labels = mask.swapaxes(axis,0)
        if high:
            pixels, labels = pixels[::-1],labels[::-1]
        for kind in CHECKS:
            d = 0
            if kind!='outer':
                limit = 0. if kind=='variable' else float(hi-lo)/100.
                while d<len(pixels) and float(pixels[d].max())-float(pixels[d].min())<=limit:
                    d += 1
            if d==len(pixels):
                require(panel['tests'][kind] is None, 'Invented nonconstant plane')
                continue
            width = 1 if kind=='outer' else 3
            sizes = [int(np.sum(p>0)) for p in labels[d:d+width]]
            require(panel['tests'][kind]==dict(depth=d,pixels=max(sizes)),
                    'Different nonconstant edge or mask area')
            areas[kind].append(unit*max(sizes))
    result = {k:bool(max(v)>=180.) if len(v)==6 else None for k,v in areas.items()}
    equal(measured['flags'],result)
    return result


def cut(mask,face):
    a = np.moveaxis(mask,face//2,0)
    if face%2:
        a = a[::-1]
    total = int(np.sum(mask>0))
    n = amount = 0
    while 100*amount<total:
        last = int(np.count_nonzero(a[n]))
        amount += last
        n += 1
    require(0<n<len(a) and 100*(amount-last)<total<=100*amount, 'Wrong extent')
    return dict(depth=n,original=total,removed=amount,prior=amount-last)


def reconstruct(x,idx,face,d,mode):
    if mode=='clean':
        return x
    a = face//2
    dest = [slice(None)]*3
    dest[a] = slice(-d,None) if face%2 else slice(d)
    data = x.copy()
    if mode=='noise':
        v = np.quantile(x,np.array([.1,99.9])/100.)
        shape = (d,)+tuple(n for j,n in enumerate(x.shape) if j!=a)
        gen = np.random.default_rng(190031+idx)
        padding = gen.random(int(np.prod(shape))).reshape(shape)*(.002*(v[1]-v[0]))
        data[tuple(dest)] = np.moveaxis(padding,0,a)
    else:
        require(mode=='zero','Unknown case')
        data[tuple(dest)] = 0
    return data


def review(root,out,record,choice,version):
    idx,face = choice['index'],choice['face']
    file = root/'harmony/images'/record['file']
    require(record['run']==1 and record['accepted'] and digest(file)==record['digest']
            and not file.is_symlink() and file.resolve().is_relative_to((root/'harmony/images').resolve()),
            'Unverified scanner source')
    img = nib.load(file)
    x = np.array(img.get_fdata(dtype=np.float32).T,dtype='f',order='C',copy=True)
    m = img.affine[[2,1,0,3]][:,[2,1,0,3]]
    logs,events = [],{}
    expected = dict(choice)
    depth = None
    for mode in SETS:
        f = out/f'{idx:03}-{mode}.npz'
        log = f.with_suffix('.json')
        require(not log.is_symlink() and not f.is_symlink(),'Unexpected link')
        item = read(log)
        require(item['method']==version and item['plan']==expected and item['mode']==mode,
                'Condition changed')
        data = reconstruct(x,idx,face,depth,mode)
        require(hashlib.sha256(np.ascontiguousarray(data)).hexdigest()==item['pixels'],
                'Altered image did not reproduce')
        outcome = item['outcome']
        if item['labels'] is None:
            require(not f.exists() and mode!='clean' and item['measures'] is None
                    and outcome in ('intensity','empty','extent','geometry'),
                    'Unexpected missing tissue estimates')
            signals = dict.fromkeys(CHECKS)
        else:
            require(digest(f)==item['labels'],'Changed mask')
            with np.load(f,allow_pickle=False) as z:
                require(z.files==['labels'],'Extra scan arrays')
                labels = z['labels']
            signals = physical(data,labels,m,item['measures'])
            try:
                original = geometry.prepare(data,labels,m)
                check = 'prepared'
            except ValueError as e:
                check = analysis.trial.trial.REASONS[str(e)]
            require(check==outcome,'Changed preparation decision')
            if mode=='clean':
                prior = root/'harmony-tensors'/f'{idx:03}.npz'
                require(outcome=='prepared' and digest(prior)==record['hash'] and
                        original.coverage==record['coverage'],'Changed original')
                with np.load(prior,allow_pickle=False) as saved:
                    require(np.array_equal(original.features,saved['x']) and
                            np.array_equal(original.projector.grid,saved['grid']),
                            'Inconsistent reference')
                expected['cut'] = cut(labels,face)
                depth = expected['cut']['depth']
            del labels
        events[mode] = (outcome,signals)
        logs.append(digest(log))
    return dict(person=choice['person'],face=face,loss=expected['cut']['removed']/
                expected['cut']['original'],events=events),logs


def interval(values,draws):
    point = fsum(values)/len(values)
    bootstrap = np.sort(np.sum(draws*np.asarray(values),axis=1)/len(values))
    def at(q):
        where = (len(bootstrap)-1)*q
        j = int(where)
        return float(bootstrap[j]+(bootstrap[min(j+1,len(bootstrap)-1)]-bootstrap[j])*(where-j))
    return dict(people=len(values),estimate=float(point),ci=[at(.025),at(.975)],
                constant=bool(max(values)-min(values)<1.e-12))


def calculate(inputs,n=10000):
    volunteers = sorted(set(r['person'] for r in inputs))
    def count(ids):
        return dict(scans=len(ids),people=len({inputs[i]['person'] for i in ids}))
    slots = {}
    output = {}
    for mode in SETS:
        codes = [r['events'][mode][0] for r in inputs]
        flags = [r['events'][mode][1] for r in inputs]
        ready = {i for i,c in enumerate(codes) if c=='prepared'}
        doc = dict(outcome=dict(Counter(codes)),prepared=count(ready))
        for rule in CHECKS:
            yes = {i for i,s in enumerate(flags) if s[rule] is True}
            unknown = {i for i,s in enumerate(flags) if s[rule] is None}
            doc[rule] = dict(alert=count(yes),missing=count(unknown),caught=count(ready & yes),
                             escaped=count(ready-yes))
            slots[mode,rule] = (yes,ready-yes)
        output[mode] = doc
    rng = np.random.default_rng(190032)
    m = len(volunteers)
    draws = np.asarray([np.bincount(rng.integers(0,m,m),minlength=m) for _ in range(n)])
    def rate(positive,negative=frozenset()):
        values = []
        for v in volunteers:
            indices = {j for j,r in enumerate(inputs) if r['person']==v}
            values.append((len(indices & positive)-len(indices & negative))/len(indices))
        return interval(values,draws)
    results = {}
    for rule in CHECKS:
        results[rule] = dict(difference=rate(slots['zero',rule][0],slots['noise',rule][0]),
                             intact=rate(slots['clean',rule][0]),
                             residual=rate(slots['noise',rule][1]))
    results['variable_minus_quiet'] = rate(slots['noise','variable'][1],slots['noise','quiet'][1])
    return output, results


def run(root):
    out = root/'coverage-transfer'
    start = digest(out/'summary.json')
    data, proof = read(out/'summary.json'),read(out/'complete.json')
    source = read(root/'harmony-tensors/index.json')['scans']
    people = sorted({v['participant'] for v in source if v['run']==1})
    require(len(people)==20 and len(proof['records'])==120 and
            proof['method']==digest(out/'method.json') and data['method']==analysis.identity(root),
            'Wrong scanner release or receipts')
    cases = []
    for n,person in enumerate(people):
        pairs = sorted((v['digest'],i) for i,v in enumerate(source)
                       if v['participant']==person and v['run']==1)
        require(len(pairs)==6 and len({source[i]['scanner'] for _,i in pairs})==6,
                'Incorrect scanner set')
        for side,(_,i) in enumerate(pairs):
            row = source[i]
            choice = dict(person=n,index=i,face=side,eligible=row['accepted'])
            receipts = None
            if row['accepted']:
                item,receipts = review(root,out,row,choice,proof['method'])
                cases.append(item)
            else:
                require(not any(out.glob(f'{i:03}-*')),'Rejected source processed')
            equal(proof['records'][6*n+side],dict(choice,receipts=receipts))
        print('L19 · independent volunteer checks',n+1,'of 20',flush=True)
    require(len(cases)==109,'Expected paired stress sample')
    outcomes,paired = calculate(cases)
    expected = dict(planned=120,original_failed=11,retained=len(cases),people=20,
                    active=len(set(v['person'] for v in cases)),
                    by_face=[sum(r['face']==i for r in cases) for i in range(6)],
                    mean_loss=fsum(c['loss'] for c in cases)/len(cases),results=outcomes,
                    analysis=paired)
    equal(data['summary'],expected)
    require(digest(out/'summary.json')==start,'Different study summary')
    store(out/'recheck.json',packed(dict(summary=start,code=digest(Path(__file__)),planned=120,
          conditions=3*len(cases),draws=10000)))
    print('L19 · separate paired verification complete')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    run(cli.parse_args().root)
