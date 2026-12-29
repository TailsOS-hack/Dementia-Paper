"""WHV-L3. Local mass, intensity and contrast on the verified whole-volume grid.

Feature extraction has no participant, diagnosis, date, site or model inputs.
This module does not modify the application representation.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

from cortex.study.prepare import require


PLAN=Path(__file__).resolve().parents[2]/'docs/whole-volume/local-profiles.md'
BASE=('negative_hippocampus','negative_amygdala','negative_cortex','lateral','horn_ratio')
ANCHORS=('all','limbic','cortex','white')
SHAPE=('fluid','cortex','white','limbic')
SIGNAL=('mean','variance','contrast')
SCALES=(1.5,4.)
DIRECTIONS=tuple(range(len(BASE)))
BLOCKS=(slice(0,5),slice(5,37),slice(37,61))
FEATURES=BASE+tuple(f'{k}_{t}_{a}_{s}' for k,terms in [('shape',SHAPE),('signal',SIGNAL)]
                    for s in SCALES for t in terms for a in ANCHORS)
WIDTH=len(FEATURES)


def fraction(num,den):
    return np.divide(num,den,out=np.zeros_like(num,dtype='d'),where=den>0.)


def weights(a):
    total=a.sum(dtype='d')
    require(np.isfinite(total) and total>0.,'Anatomical support is required')
    return a/total


def verify(array):
    x=np.asarray(array)
    require(x.ndim==4 and x.shape[0]==10 and 1<min(x.shape[1:]) and
            max(x.shape[1:])<=64 and x.dtype in (np.float32,np.float64) and
            np.isfinite(x).all(),'Expected ten finite tissue fields')
    x=x.astype('d',copy=False)
    signal,occ=x[:2]
    require(np.min(x[1:])>=0. and np.all(x[2:].sum(0)<=occ+1.e-5) and
            np.all(x[2:,occ==0.]==0.) and (signal[occ==0.]==0.).all() and
            np.all(signal>=-.25001*occ) and np.all(signal<=1.50001*occ),
            'Broken tissue or normalized intensity mass')
    return x


def smooth(x,sigma):
    return gaussian_filter(x,sigma,mode='constant',cval=0.,radius=int(4*sigma))


def terms(data):
    """Yield one normalized weight and a local field per summary, indexed by FEATURES."""
    x=verify(data)
    signal,occ,cortex,white,lateral,hippo,horn,amygdala,csf,_=x
    limbic=hippo+amygdala
    anchors=tuple(weights(a) for a in (occ,limbic,cortex,white))
    for region,sign in ((hippo,-1.),(amygdala,-1.),(cortex,-1.),(lateral,1.)):
        yield anchors[0],sign*fraction(region,occ)
    both=horn+hippo
    denom=both.sum()
    # A zero hippocampal total would violate upstream quality requirements.
    require(hippo.sum()>0.,'No hippocampal mass')
    yield weights(both),fraction(horn,both)*min(1.,denom/(occ.sum()*1.e-6))
    fields=(lateral+horn+csf,cortex,white,limbic)
    masks=[smooth(occ,s) for s in SCALES]
    for s,den in zip(SCALES,masks,strict=True):
        for a in fields:
            q=fraction(smooth(a,s),den)
            for w in anchors:
                yield w,q
    intensity=fraction(signal,occ)
    second=signal*intensity
    for s,den in zip(SCALES,masks,strict=True):
        first=fraction(smooth(signal,s),den)
        variance=fraction(smooth(second,s),den)-first**2
        require(variance.min()>=-1.e-10,'Negative local variance')
        for q in (first,np.maximum(0.,variance),(intensity-first)**2):
            for w in anchors:
                yield w,q


def profile(data):
    v=np.fromiter((float(np.sum(w*g)) for w,g in terms(data)),dtype='d')
    require(v.shape==(WIDTH,) and np.isfinite(v).all(),'Incorrect profile length')
    return v


def transform(x,model):
    x=np.asarray(x,'d')
    u,s=np.asarray(model['mean'],'d'),np.asarray(model['spread'],'d')
    require(x.ndim in (1,2) and x.shape[-1:]==u.shape==s.shape and u.ndim==1 and
            (s>=.0001).all() and np.isfinite(u).all() and np.isfinite(s).all() and
            np.isfinite(x).all(),'Invalid parameter or measurement')
    return 2.*np.tanh(.5*(x-u)/s)


def logits(x,model):
    z=transform(x,model)
    coeff=np.asarray(model['coef'],'d')
    require(coeff.shape==(z.shape[-1]+1,) and np.isfinite(coeff).all() and
            (coeff[:5]>=0.).all(),'Invalid directional classifier')
    return np.einsum('...j,j->...',z,coeff[:-1],optimize=False)+coeff[-1]


def multiplier(f,u,s,b):
    delta=(f-u)/s
    if delta==0.:
        return b/s
    return (b/s)*(2.*np.tanh(.5*delta)/delta)


def maps(data,x,model):
    """Two additive decompositions, sharing the total logit but changing the subtraction."""
    require(model['kind']=='Pair' and x.shape==(WIDTH,),'Pair profiles required')
    reference=weights(data[1].astype('d'))
    local=np.zeros_like(reference)
    diffuse=np.zeros_like(reference)
    report=[]
    score=logits(x,model)
    expected=transform(x,model)*np.asarray(model['coef'][:-1])
    seq=zip(FEATURES,x,model['mean'],model['spread'],model['coef'][:-1],terms(data),strict=True)
    for i,(key,f,u,s,b,(w,g)) in enumerate(seq):
        actual=(w*g).sum()
        require(abs(actual-f)<1.e-11 and abs(w.sum()-1.)<1.e-11,'Profile or weighting mismatch')
        slope=multiplier(f,u,s,b)
        a=slope*w*(g-u)
        c=slope*(w*g-u*reference)
        require(abs(a.sum()-expected[i])<1.e-9 and abs(c.sum()-expected[i])<1.e-9,
                'Local field did not recover its coefficient')
        report.append(float(expected[i]))
        local+=a
        diffuse+=c
    blocks=[float(expected[k].sum()) for k in BLOCKS]
    intercept=float(model['coef'][-1])
    error=max(abs(v+intercept-score) for v in (sum(report),sum(blocks),local.sum(),diffuse.sum()))
    require(np.isfinite(local).all() and np.isfinite(diffuse).all() and error<1.e-8 and
            np.all(local[reference==0.]==0.) and np.all(diffuse[reference==0.]==0.),
            'Invalid decomposition or unsupported field')
    return local,diffuse,dict(terms=report,blocks=blocks,intercept=intercept,raw=float(score),
                             error=float(error))
