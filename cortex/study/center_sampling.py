"""WHV-L1. Fixed group folds, strictly local sample weighting and control fits."""
from __future__ import annotations

import math
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from cortex.study.brainlat_prepare import GROUPS
from cortex.study.prepare import require


SPLITS=(1,2,4,3,5,6,7)
ALL=7
OUTER=(1,2,4)
CONTROLS=('R','J','M','Q','T','T_all')
AGE_WEIGHTED=('V','J')


def group_key(name):
    require(name in GROUPS,'Unknown development source')
    return 1<<GROUPS.index(name)


def groups(mask):
    require(type(mask)==int and mask in SPLITS,'Unknown group split')
    return [name for name in GROUPS if group_key(name)&mask]


def inner(mask):
    """For each calibration group return the training mask excluding that group."""
    names=groups(mask)
    require(len(names)>=2,'Cannot calibrate a single-center fit')
    return {name:mask^group_key(name) for name in names}


def partition(records,mask,all_ages=False):
    allowed=groups(mask)
    chosen=[i for i,row in enumerate(records) if row['origin']['center'] in allowed
            and (all_ages or row['accepted'])]
    require(chosen and all(records[i]['i']==i for i in chosen),'Inconsistent roster indices')
    codes=[(records[i]['origin']['center'],records[i]['origin']['index']) for i in chosen]
    require(len(codes)==len(set(codes)),'Duplicate development record')
    for group in allowed:
        for label in (0,1):
            require(sum(records[i]['origin']['center']==group and records[i]['origin']['y']==label
                        for i in chosen)>=5,'Too few eligible training people')
    return np.array(chosen,dtype=int)


def parameters(records,indices):
    source=[records[i]['origin'] for i in indices]
    y=np.array([row['y'] for row in source],int)
    center=np.array([row['center'] for row in source])
    age=np.array([row['age'] for row in source],float)
    require(len(y)==len(indices)==len(set(map(int,indices))) and
            set(y)=={0,1} and np.isfinite(age).all() and np.all((age>=18)&(age<=110)) and
            set(center)<=set(GROUPS),'Unusable training subset')
    return y,center,age


def weight(y,center,age,use_age=False):
    """Equal classes within center. Optional soft overlap on training ages only."""
    y,center,age=np.asarray(y),np.asarray(center),np.asarray(age,dtype=float)
    require(y.ndim==1 and y.shape==center.shape==age.shape and set(y)=={0,1} and
            set(center)<=set(GROUPS) and np.isfinite(age).all(),'Invalid weighting input')
    value=np.zeros(len(y),float)
    for name in sorted(set(center)):
        present=center==name
        for label in (0,1):
            subset=present&(y==label)
            other=present&(y!=label)
            require(subset.any() and other.any(),'Missing within-center class')
            if use_age:
                def density(mask):
                    z=(age[subset,None]-age[None,mask])/5.
                    return np.exp(-.5*z*z).mean(1)
                opposite=density(other)
                raw=.25+.75*opposite/(opposite+density(subset))
            else:
                raw=np.ones(int(subset.sum()))
            value[subset]=math.sqrt(present.sum())*(raw/raw.sum())
    value/=value.mean()
    require(np.all(value>0) and np.isfinite(value).all(),'Bad sample weights')
    return value


def effective(weights):
    w=np.asarray(weights,dtype=float)
    require(w.ndim==1 and w.size and np.isfinite(w).all() and (w>0).all(),'Invalid weight vector')
    return float(w.sum()**2/np.dot(w,w))


def shape_terms(r):
    f=np.asarray(r,dtype=float)
    require(f.ndim==2 and f.shape[1]==8 and np.isfinite(f).all()
            and np.min(f)>=0 and np.max(f)<=1,'Bad tissue fractions')
    cortex,_,lateral,hippo,horn,amygdala,_,_=f.T
    return np.column_stack((-hippo,-amygdala,-cortex,lateral,horn/np.maximum(hippo+horn,1.e-6)))


def features(row,x):
    """No age, header or acquisition fields can become an image-model input."""
    origin=row['origin']
    data={'T_all':[origin['age']]}
    if not row['accepted']:
        require(x is None,'Unexpected tensor on failed input')
        return data
    quality=row['metrics']
    require(x is not None and x.shape==(10,64,64,64),'Missing accepted tensor')
    a=x[1].reshape(4,16,4,16,4,16).mean((1,3,5),dtype='d').ravel()
    data.update(R=row['ratios'],J=shape_terms([row['ratios']])[0].tolist(),M=a.tolist(),
                Q=[*row['shape'],*row['spacing'],quality['white'],quality['gray'],quality['fluid']],
                T=[origin['age']])
    require(set(data)==set(CONTROLS) and all(np.isfinite(v).all() for v in data.values()),
            'Missing control features')
    return data


def transform(values,model):
    x=np.asarray(values,float)
    m=np.asarray(model['mean'])
    s=np.asarray(model['spread'])
    require(x.ndim==2 and m.shape==s.shape==(x.shape[1],) and (s>0).all()
            and np.isfinite(x).all(),'Invalid control input')
    standardized=(x-m)/s
    if model['kind']=='J':
        return 2.*np.tanh(standardized/2.)
    return standardized


def logits(x,model):
    z=transform(x,model)
    w=np.asarray(model['coef'])
    require(w.shape==(z.shape[1]+1,) and np.isfinite(w).all(),'Bad coefficient count')
    return np.einsum('ij,j->i',z,w[:-1],optimize=False)+w[-1]


def fit(x,y,w,kind):
    x,y,w=np.asarray(x,'d'),np.asarray(y,int),np.asarray(w,'d')
    require(kind in CONTROLS and x.ndim==2 and y.shape==w.shape==(len(x),)
            and set(y)=={0,1} and np.all(w>0) and np.isfinite(w).all() and np.isfinite(x).all(),
            'Invalid regression sample')
    dim=x.shape[1]
    s=x.std(0)
    if kind=='J':
        s=np.maximum(s,.0001)
    else:
        s[s<1.e-8]=1.
    model=dict(kind=kind,mean=x.mean(0).tolist(),spread=s.tolist())
    design=np.column_stack((transform(x,model),np.ones(len(x))))
    penalty=np.r_[np.full(dim,max(2.,dim/2)),.01]
    bounds=[(0.,None)]*dim+[(None,None)] if kind=='J' else None

    def evaluate(beta):
        z=np.einsum('ij,j->i',design,beta,optimize=False)
        loss=np.sum(w*(np.logaddexp(z,0.)-y*z))+.5*np.dot(penalty,beta**2)
        g=np.einsum('ij,i->j',design,w*(expit(z)-y),optimize=False)+penalty*beta
        return loss,g

    result=minimize(evaluate,np.zeros(dim+1),jac=True,bounds=bounds,method='L-BFGS-B',
                    options=dict(ftol=1.e-13,gtol=1.e-8,maxiter=1000,maxls=50))
    grad=result.jac.copy()
    if kind=='J':
        require((result.x[:-1]>=0.).all(),'Negative direction')
        boundary=(result.x[:-1]==0.)&(grad[:-1]>0)
        grad[np.flatnonzero(boundary)]=0.
    require(result.success and np.isfinite(result.fun) and np.max(np.abs(grad))<1.e-4,
            'Failed control fit')
    model.update(coef=result.x.tolist(),objective=float(result.fun),gradient=float(np.abs(grad).max()))
    return model


def fit_control(records,fields,mask,kind):
    ids=partition(records,mask,kind=='T_all')
    y,center,age=parameters(records,ids)
    w=weight(y,center,age,kind in AGE_WEIGHTED)
    result=fit([fields[i][kind] for i in ids],y,w,kind)
    return dict(kind=kind,mask=mask,indices=ids.tolist(),effective=effective(w),model=result)
