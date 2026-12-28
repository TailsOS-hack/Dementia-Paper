"""Select and seal WHV-P1 using out-of-fold training predictions only."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.special import expit
import torch

from cortex import inference, networks
from cortex.networks import ARMS, SEEDS, EPOCHS
from cortex.study import statistics as stats
from cortex.study.fit import split_folds, manifest, load_array, signature
from cortex.study.prepare import require, digest
from cortex.study.cache import write_json, private

CONTROLS=('age_code','regional','mask','background','acquisition','age')


def pooled(image):
    return image.reshape(4,16,4,16,4,16).mean((1,3,5)).flatten()


def features(source, rows, subset):
    """Controls use fold-specific means and variances, regularized logistic regression."""
    out = {k:[] for k in CONTROLS}
    for i,r in enumerate(rows):
        if r['split']!=subset:
            continue
        with load_array(source,i,r) as arr:
            out['regional'].append(arr['ratios'])
            out['mask'].append(pooled(arr['x'][1]))
            out['background'].append(pooled(arr['bg']))
            out['acquisition'].append([*r['shape'],r['metrics']['white'],
                                       r['metrics']['gray'],r['metrics']['fluid']])
        require(r['code'] in ('1','2'), 'Unreviewed source category.')
        out['age_code'].append([r['age'],int(r['code']=='2')])
        out['age'].append([r['age']])
    return {k:np.asarray(v,dtype='d') for k,v in out.items()}


def fit_control(x,y):
    center=x.mean(0)
    scale=x.std(0)
    scale[scale<1e-8]=1.
    scaled=(x-center)/scale
    # The penalty scales with dimensionality for a fixed small sample.
    weights = stats.logistic(scaled,y,np.r_[np.full(x.shape[1],max(2.,x.shape[1]*.5)),.01])
    return dict(centre=center.tolist(),scale=scale.tolist(),weights=weights.tolist())


def control_logits(x,model):
    w=np.asarray(model['weights'])
    return ((x-model['centre'])/model['scale']) @ w[:-1] + w[-1]


def control_fit(x,y,folds):
    oof=np.zeros(len(x))
    for fold in range(4):
        train=folds!=fold
        model=fit_control(x[train],y[train])
        oof[~train]=control_logits(x[~train],model)
    calibration,prob=stats.calibrate(y,oof)
    return dict(model=fit_control(x,y),calibration=calibration,
                oof=prob.tolist(),results=stats.evaluate(y,prob,calibration['threshold']))


def assemble(out,arm,y,folds):
    oof=np.full((len(y),3),np.nan)
    final=[]
    audits=[]
    hashes={}
    for j,seed in enumerate(SEEDS):
        for fold in [0,1,2,3,-1]:
            base=('refit' if fold<0 else 'fold'+str(fold))+'_'+str(seed)
            file=out/arm/(base+'.json')
            pkg=out/arm/(base+'.pt')
            rec=json.loads(file.read_text())
            require((rec['fold'],rec['arm'],rec['seed'])==(fold,arm,seed),'Incorrect fit identity')
            require(rec['model_hash']==digest(pkg) and len(rec['history'])==EPOCHS,'Incomplete fit')
            require(rec['training_ids']==np.flatnonzero(folds!=fold).tolist() and
                    rec['excluded_ids']==np.flatnonzero(folds==fold).tolist(),
                    'Fold assignment mismatch')
            hashes[base] = digest(file)
            if fold<0:
                final.append(torch.load(pkg,map_location='cpu',weights_only=True))
            else:
                oof[folds==fold,j] = rec['excluded_logits']
            audits.append({k:rec[k] for k in ('fold','seed','device','seconds','parameters')})
    require(np.isfinite(oof).all() and len(final)==3,'Missing predictions')
    calibration,p=stats.calibrate(y,oof.mean(1))
    bundle=out/'frozen'/f'{arm}.pt'
    torch.save(dict(weights=final,arm=arm,calibration=calibration,seeds=list(SEEDS),version='WHV-P1'),bundle)
    package_hash=digest(bundle)
    inference.Ensemble.load(bundle,package_hash)
    return dict(calibration=calibration,oof=p.tolist(),oof_logits=oof.tolist(),
                results=stats.evaluate(y,p,calibration['threshold']),sha256=package_hash,
                fits=audits,records=hashes)


def choose(fits):
    return max(('D','E'),key=lambda a:(fits[a]['results']['balanced_accuracy'],
                                       -fits[a]['results']['brier'],int(a=='D')))


def freeze(source,out):
    require(not (out/'lock.json').exists(),'Run already sealed.')
    require(json.loads((out/'method.json').read_text())==signature(source),'Method changed.')
    private(out/'frozen')
    rows=manifest(source)
    y=np.array([r['y'] for r in rows if r['split']=='train'])
    folds=split_folds(y)
    fits={arm:assemble(out,arm,y,folds) for arm in ARMS}
    controls={k:control_fit(x,y,folds) for k,x in features(source,rows,'train').items()}
    choice=choose(fits)
    lock=dict(version='WHV-P1',n=len(y),arms=fits,controls=controls,candidate=choice,
              folds=folds.tolist(),method=digest(out/'method.json'),
              stats=digest(Path(stats.__file__)),inference=digest(Path(inference.__file__)),
              freeze=digest(Path(__file__)))
    write_json(out/'lock.json',lock)
    (out/'lock.sha256').write_text(digest(out/'lock.json')+'\n')
    print('Development candidate', choice, '· only training-fold predictions used.')
    print('Frozen manifest SHA-256', digest(out/'lock.json'))


def verify_lock(source,out):
    lock=json.loads((out/'lock.json').read_text())
    require((out/'lock.sha256').read_text().strip()==digest(out/'lock.json'),'Lock mismatch')
    require(json.loads((out/'method.json').read_text())==signature(source) and
            digest(out/'method.json')==lock['method'] and lock['stats']==digest(Path(stats.__file__))
            and lock['inference']==digest(Path(inference.__file__))
            and lock['freeze']==digest(Path(__file__)), 'Method version mismatch')
    require(lock['candidate']==choose(lock['arms']), 'Selection rule mismatch')
    for arm in ARMS:
        require(digest(out/'frozen'/f'{arm}.pt')==lock['arms'][arm]['sha256'],'Model mismatch')
    return lock


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('source',type=Path)
    cli.add_argument('run',type=Path)
    args=cli.parse_args()
    freeze(args.source,args.run)
