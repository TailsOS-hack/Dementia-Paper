"""WHV-L5 shape readouts with native or paired-grid training."""
from __future__ import annotations

import math

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from cortex.study import center_sampling as groups, grid_shape, local_head
from cortex.study.prepare import require


WIDTH = len(grid_shape.FEATURES)
DIMENSIONS = {'Volume':5, 'Form':WIDTH, 'Guard':WIDTH}
METHODS = tuple(DIMENSIONS)


def transform(values,model):
    d=DIMENSIONS[model['kind']]
    x=np.asarray(values,dtype='d')
    m=np.asarray(model['mean'])
    s=np.asarray(model['spread'])
    require(x.ndim==3 and x.shape[1:]==(2,WIDTH) and m.shape==s.shape==(d,) and
            np.isfinite(x).all() and np.isfinite(m).all() and np.isfinite(s).all() and
            (s>=.0001).all(),'Invalid grid feature scaling')
    return 2.*np.tanh((x[:,:,:d]-m)/(2*s))


def risk(loss,paired):
    """Aggregate losses per person. Log-mean-exp uses derivative softmax."""
    if paired:
        v=np.logaddexp(8*loss[:,0],8*loss[:,1])/8.-math.log(2)/8.
        part=expit(8.*(loss[:,0]-loss[:,1]))
        return v,np.column_stack((part,1.-part))
    return loss[:,0],np.broadcast_to(np.array([1.,0.]),loss.shape)


def cost(b,x,y,w,penalty,paired):
    logits=np.einsum('ivk,k->iv',x,b)
    loss=np.logaddexp(0.,logits)-y[:,None]*logits
    combined,jac=risk(loss,paired)
    residual=(expit(logits)-y[:,None])*w[:,None]*jac
    gradient=np.einsum('ivk,iv->k',x,residual)+penalty*b
    return float(np.sum(w*combined)+.5*np.sum(penalty*b*b)),gradient


def direct(b,x,y,w,penalty,paired):
    """Scalar verification with signed margins and a centered smooth maximum."""
    f=float(.5*np.sum(penalty*b*b))
    g=penalty*b
    for row,label,weight in zip(x,y,w,strict=True):
        fields=[]
        sign=1.-2.*label
        for design in row:
            margin=sign*math.fsum(float(a)*float(beta) for a,beta in zip(design,b,strict=True))
            value=max(margin,0.)+math.log1p(math.exp(-abs(margin)))
            gradient=sign*design*(.5+.5*math.tanh(margin/2.))
            fields.append((value,gradient))
        (a,da),(c,dc)=fields
        if paired:
            # Subtract the largest exponent before combining two losses.
            u=math.exp(-8.*abs(a-c))
            f+=weight*(max(a,c)+math.log((1.+u)/2)/8.)
            g+=weight*((da+dc)+(da-dc)*math.tanh(4.*(a-c)))/2.
        else:
            f+=weight*a
            g+=weight*da
    return f,g


def solve(values,y,w,kind):
    n=len(y)
    require(kind in METHODS and values.shape==(n,2,WIDTH) and np.isfinite(values).all()
            and y.shape==w.shape==(n,) and set(y)=={0,1} and min(w)>0 and np.isfinite(w).all(),
            'Malformed paired design')
    d=DIMENSIONS[kind]
    native=values[:,0,:d]
    model=dict(kind=kind,mean=native.mean(0).tolist(),
               spread=np.maximum(native.std(0),.0001).tolist())
    x=np.concatenate((transform(values,model),np.ones((n,2,1))),axis=2)
    penalty=np.r_[np.full(5,2.5),np.full(d-5,6.),.01]
    params=x,y,w,penalty,kind=='Guard'
    # Diagonal scaling depends on training records on the native grid only.
    scale=np.sqrt(.25*np.sum(w[:,None]*x[:,0]**2,axis=0)+penalty)

    def objective(p):
        v,g=cost(p/scale,*params)
        return v,g/scale

    bounds=[(0.,None)]*5+[(None,None)]*(d-4)
    result=minimize(objective,np.zeros(d+1),jac=True,bounds=bounds,method='L-BFGS-B',
                    options=dict(ftol=2.e-15,gtol=1.e-10,maxiter=2500,maxls=70,maxcor=20))
    b=result.x/scale
    value,g=cost(b,*params)
    other,alternative=direct(b,*params)
    gap,pg=local_head.certificate(b,g,penalty)
    error=max(abs(value-other),float(np.max(abs(g-alternative))))
    require(result.success and np.isfinite(b).all() and np.isfinite(other) and
            np.isfinite(alternative).all() and error<1.e-8 and
            0<=gap<1.e-8 and pg<.0001,'Paired-grid optimization check failed')
    model.update(coef=b.tolist(),gap=gap,projected=pg,error=error,objective=value,
                 iterations=int(result.nit))
    if kind=='Volume':
        prior=groups.fit(native,y,w,'J')
        discrepancy=float(np.max(abs(b-prior['coef'])))
        require(discrepancy<1.e-5 and abs(value-prior['objective'])<1.e-8,
                'Independent directional reference differs')
        model.update(recalculation=discrepancy)
    return model


def fit(records,features,mask):
    ids=groups.partition(records,mask)
    values=np.stack([features[i] for i in ids])
    y,center,age=groups.parameters(records,ids)
    w=groups.weight(y,center,age,True)
    fitted={name:solve(values,y,w,name) for name in METHODS}
    return dict(mask=mask,indices=ids.tolist(),effective=groups.effective(w),models=fitted)


def predict(features,fit_block):
    require(set(fit_block['models'])==set(METHODS),'Missing grid method')
    outputs={}
    for name,m in fit_block['models'].items():
        b=np.asarray(m['coef'])
        require(m['kind']==name and b.shape==(DIMENSIONS[name]+1,) and
                (b[:5]>=0).all() and np.isfinite(b).all(),'Wrong coefficients')
        z=transform(features,m)
        logits=np.einsum('ivk,k->iv',z,b[:-1])+b[-1]
        require(np.isfinite(logits).all(),'Invalid model output')
        outputs[name]=logits
    return outputs
