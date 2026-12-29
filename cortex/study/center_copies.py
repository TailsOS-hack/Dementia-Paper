"""WHV-L1D. Local screening of same-grid image contents for numerical copies."""
from __future__ import annotations

import argparse
from collections import Counter,defaultdict
from functools import partial
import hashlib
import itertools
import math
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage

from cortex.study import brainlat_audit as source,brainlat_prepare as prep,center_train as train,fit
from cortex.study.cache import private,write_json
from cortex.study.overlap import read
from cortex.study.prepare import digest,require


FOLDER='center-copies'
PLAN=source.PLAN/'center-copies.md'
THRESHOLD=.002
BUFFER=5.e-9
WIDTH=8
RAW=('full','trimmed')
MODEL=('signal','occupancy','signal_mirror','occupancy_mirror')


def crop(values):
    """Drop only constant outer planes. Retain the full array separately."""
    require(values.ndim==3 and values.size and np.isfinite(values).all(),'Invalid scan')
    support=values!=values[0,0,0]
    box=ndimage.find_objects(support,max_label=1)
    require(box and box[0] is not None,'Constant image')
    return values[box[0]]


def dot(a,b):
    require(a.shape==b.shape and a.dtype==b.dtype==np.float64,'Incompatible comparison grids')
    return float(np.einsum('ijk,ijk->',a,b,optimize=False))


def normalized(x):
    v=np.array(x,dtype='d',order='C',copy=True)
    require(v.ndim==3 and v.size and np.isfinite(v).all(),'Empty or nonfinite scan')
    v-=v.mean()
    scale=dot(v,v)
    require(math.isfinite(scale) and scale>0,'Unusable signal')
    v/=math.sqrt(scale)
    require(abs(dot(v,v)-1.)<1.e-9,'Non-unit input')
    return v


def projection(v):
    """Projection on disjoint block indicators, normalized even at ragged edges."""
    counts=[]
    result=v
    for j in (2,1,0):
        n=v.shape[j]
        boundaries=np.arange(0,n,WIDTH)
        counts.append(np.diff(np.r_[boundaries,n]))
        result=np.add.reduceat(result,boundaries,axis=j)
    size=counts[2][:,None,None]*counts[1][None,:,None]*counts[0][None,None,:]
    result/=np.sqrt(size)
    require(dot(result,result)<=1.+BUFFER,'Projection cannot increase the norm')
    return result


def distance(a,b):
    diff=a-b if dot(a,b)>=0 else a+b
    value=dot(diff,diff)
    require(np.isfinite(value) and value>=0,'Invalid comparison')
    return value


def stream(array,names):
    """Prepare one projection per channel. No clinical or demographic data are needed."""
    for name in names:
        if name=='full':
            yield name,array
        elif name=='trimmed':
            yield name,crop(array)
        else:
            require(name in MODEL and array.ndim==4 and array.shape[0]==10,
                    'Unexpected input to grid screen')
            channel=array[0 if name.startswith('signal') else 1]
            if name.endswith('_mirror'):
                channel=channel[:,:,::-1]
            yield name,channel


def fetch(load,i,pass_name,mirrored):
    key=pass_name.removesuffix('_mirror') if not mirrored else pass_name
    return normalized(next(stream(load(i),(key,)))[1])


def screen(load,n,names,progress=False):
    """Return aggregate counts and private flags. Indices refer to this run only."""
    require(n>=2 and names in (RAW,MODEL),'Unknown comparison series')
    shared={k:defaultdict(list) for k in names}
    for i in range(n):
        for key,x in stream(load(i),names):
            shared[key][x.shape].append((i,projection(normalized(x))))
        if progress and ((i+1)%25==0 or i+1==n):
            print('L1D · normalized input',i+1,'of',n,flush=True)
    possible=math.comb(n,2)
    compared=set()
    flags=defaultdict(list)
    reports={}
    for name in names:
        tested=candidates=hits=0
        fallback=name.removesuffix('_mirror')
        for shape,group in shared[name].items():
            base=shared[fallback][shape]
            require([i for i,_ in base]==[i for i,_ in group],'Unpaired projection list')
            for u,v in itertools.combinations(range(len(group)),2):
                i,x=base[u]
                j,y=group[v]
                tested+=1
                compared.add((i,j))
                bound=distance(x,y)
                if bound>THRESHOLD+BUFFER:
                    continue
                candidates+=1
                a=fetch(load,i,name,False)
                b=fetch(load,j,name,True)
                require(a.shape==b.shape==shape,'Source dimensions changed')
                exact=distance(a,b)
                require(bound<=exact+BUFFER,'Lower bound violated')
                if exact<=THRESHOLD:
                    flags[i,j].append(name)
                    hits+=1
                del a,b
        require(tested==sum(math.comb(len(g),2) for g in shared[name].values()) and
                0<=hits<=candidates<=tested<=possible,'Incomplete projection group')
        reports[name]=dict(grids=len(shared[name]),tested=tested,skipped=possible-tested,
                           directly_compared=candidates,hits=hits)
    require(len(compared)<=possible and set(flags)<=compared,'Invalid comparison accounting')
    return dict(images=n,possible=possible,comparable=len(compared),flagged=len(flags),
                passes=reports),dict(flags)


def raw_file(sources,i):
    row=sources[i]
    f=row['path']
    require(not f.is_symlink() and f.is_file() and digest(f)==row['digest'],'Source changed')
    if row['pilot']:
        with np.load(f,allow_pickle=False) as z:
            values=np.ascontiguousarray(z['volume'])
    else:
        im=nib.as_closest_canonical(source.verify_header(f))
        values=np.ascontiguousarray(im.get_fdata(dtype=np.float32).T)
    require(values.ndim==3 and values.dtype==np.float32 and np.isfinite(values).all() and
            hashlib.sha256(values).hexdigest()==row['pixel'],'Original pixels changed')
    return values


def listing(root):
    bl=root/'bl-development'
    original=read(bl/'audit.json')
    source.validate(root,original)
    files=[]
    for i,r in enumerate(fit.manifest(root/'tensors')):
        if r['split']=='train':
            files.append(dict(pilot=True,pixel=r['pixel'],digest=r['cache'],
                              path=root/'development'/f'case_{i:03}.npz',excluded=False))
    require(len(files)==32,'Wrong historical training set')
    for v in original['scans']:
        require(v['verified'],'Missing intake record')
        files.append(dict(pilot=False,pixel=v['pixel'],digest=v['digest'],
                          path=bl/'images'/f"{v['index']:04}.nii",
                          excluded='duplicate' in v['issues']))
    require(len(files)==436 and len({r['path'] for r in files})==436,'Wrong raw count')
    return files


def known_repeats(files):
    counts=Counter(x['pixel'] for x in files)
    repeated=[i for i,x in enumerate(files) if counts[x['pixel']]>1]
    require(len(repeated)==2 and all((i in repeated)==x['excluded'] for i,x in enumerate(files)),
            'Changed release duplicates')
    return tuple(repeated)


def raw(root):
    files=listing(root)
    known=known_repeats(files)
    summary,flags=screen(partial(raw_file,files),len(files),RAW,True)
    require(flags.get(known)==list(RAW),'Failed control comparison')
    return dict(**summary,known=1,review=len(flags)-1),flags


def model(root):
    records=prep.validate(root)
    good=[r for r in records if r['accepted']]
    require(len({r['i'] for r in good})==len(good),'Duplicate assignment')
    def load(i):
        return train.tensor(root,good[i])
    summary,flags=screen(load,len(good),MODEL,True)
    require(summary['possible']==summary['comparable'],'Not every eligible pair was compared')
    return dict(**summary,known=0,review=len(flags)),flags


def version(root,mode):
    require(mode in ('raw','model'),'Unknown comparison mode')
    return dict(screen=digest(Path(__file__)),plan=digest(PLAN),width=WIDTH,
                threshold=THRESHOLD,buffer=BUFFER,mode=mode,
                roster=digest(root/prep.INPUT/'index.json') if mode=='model' else None,
                pilot=digest(root/'tensors/index.json'),audit=digest(root/'bl-development/audit.json'),
                software={m.__name__:digest(Path(m.__file__)) for m in (source,prep,train,fit)})


def check(root,mode):
    out=root/FOLDER
    private(out)
    require(not out.is_symlink(),'Unexpected output link')
    method=version(root,mode)
    info,flags=(raw if mode=='raw' else model)(root)
    require(version(root,mode)==method,'Study changed during audit')
    report=dict(method=method,aggregate=info)
    for name,body in ((mode,report),(mode+'-private',[dict(pair=list(p),modes=v)
                                                     for p,v in sorted(flags.items())])):
        f=out/(name+'.json')
        require(not f.is_symlink() and not f.with_suffix('.next').is_symlink(),'Invalid report link')
        if not f.exists():
            write_json(f,body)
        require(read(f)==body,'Earlier check differs')
    print('L1D · screen complete',info,flush=True)
    require(info['review']==0,'Additional numerical match requires review')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('mode',choices=('raw','model'))
    opts=cli.parse_args()
    check(opts.root,opts.mode)
