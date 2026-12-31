"""WHV-L18. Check paired training membership, losses, optimization and two installations."""
from __future__ import annotations

import argparse
from math import exp, fsum, log1p, sqrt
from pathlib import Path

import numpy as np
from scipy.special import expit
import torch

from cortex.study import cortical_train as train
from cortex.study.brainlat_release import packed, sha, store
from cortex.study.overlap import read
from cortex.study.prepare import digest, require


def assignment(rows, mask):
    included = {v for bit,v in [(1,'Besga'),(2,'COB'),(4,'CLB')] if mask&bit}
    ids = [r['i'] for r in rows if r['accepted'] and r['origin']['center'] in included]
    require(ids and len(ids)==len(set(ids)) and all(rows[i]['i']==i for i in ids),
            'Ambiguous training records')
    src = [rows[i]['origin'] for i in ids]
    y = [x['y'] for x in src]
    weights = np.zeros(len(ids))
    for c in included:
        group = [j for j,v in enumerate(src) if v['center']==c]
        classes = [[j for j in group if y[j]==a] for a in (0,1)]
        require(min(map(len,classes)) >= 5,'Unsupported class size')
        def density(a, js):
            return fsum(exp(-((a-src[j]['age'])**2)/50.) for j in js)/len(js)
        for label, which in enumerate(classes):
            for j in which:
                a = src[j]['age']
                far = density(a,classes[1-label])
                weights[j] = .25+.75*far/(far+density(a,which))
            weights[which] *= sqrt(len(group))/fsum(weights[which])
    weights *= len(ids)/fsum(weights)
    return ids, y, weights


def control(rows, mask, doc):
    ids, y, w = assignment(rows,mask)
    require(doc['indices']==ids and set(doc['models'])==set(train.models.CONTROLS)
            and abs(doc['effective']-len(y)**2/np.sum(w*w))<1.e-9, 'Incorrect control sample')
    features = []
    for i in ids:
        c, _, v, h, t, a, _, _ = rows[i]['ratios']
        features.append([-h,-a,-c,v,t/max(1.e-6,t+h),0.]+[-x for x in rows[i]['cortical']])
    x = np.asarray(features)
    residuals = []
    for label, column in [('J',None),('Blank',5),('JTemporal',6),('Comparison',7),('Assignment',8)]:
        model = doc['models'][label]
        values = x[:,:5] if column is None else np.column_stack((x[:,:5],x[:,column]))
        mean = values.mean(0)
        spread = np.maximum(.0001,values.std(0))
        require(np.allclose(mean,model['mean'],rtol=0,atol=1.e-13)
                and np.allclose(spread,model['spread'],rtol=0,atol=1.e-13),
                'Improper regression scaling')
        design = np.column_stack((2.*np.tanh((values-mean)/spread*.5),np.ones(len(y))))
        beta = np.asarray(model['coef'])
        penalty = np.r_[np.full(values.shape[1],values.shape[1]/2.),.01]
        z = (design*beta).sum(1)
        loss = fsum(w*(np.logaddexp(0.,z)-y*z))+.5*fsum(penalty*beta**2)
        g = np.sum(design*(w*(expit(z)-y))[:,None],axis=0)+penalty*beta
        g[:-1] = np.where((beta[:-1]==0)&(g[:-1]>0),0.,g[:-1])
        err = float(np.max(np.abs(g)))
        require(model['kind']=='J' and np.all(beta[:-1]>=0) and err<1.e-4
                and abs(model['objective']-loss)<1.e-8 and abs(model['gradient']-err)<1.e-8,
                'Control did not meet projected optimum')
        residuals.append(err)
    return max(residuals)


def logistic(z,y):
    return max(0.,z)-z*y+log1p(exp(-abs(z)))


def trajectory(entry, sample, epochs=36):
    ids,y,w = sample
    require(entry['indices']==ids and entry['weights']==w.astype('f').tolist()
            and abs(entry['effective']-len(ids)**2/np.sum(w*w))<1.e-9 and
            len(entry['history'])==len(entry['trace'])==epochs, 'Changed training weights')
    rng = np.random.Generator(np.random.PCG64(entry['seed']+1009*entry['mask']))
    maximum = 0.
    for ep, (metrics,trace) in enumerate(zip(entry['history'],entry['trace'],strict=True),1):
        order = rng.permutation(len(y)).tolist()
        require(trace['order']==sha(packed(order)) and len(trace['logits'])==len(y)
                and len(trace['noise'])==64, 'Unpaired training order')
        hits = 0
        losses = []
        for j, (value, local) in zip(order, trace['logits'], strict=True):
            hits += int((value>=0)==y[j])
            losses.append(entry['weights'][j]*(logistic(value,y[j])+.25*logistic(local,y[j])))
        error = abs(metrics[1]-fsum(losses)/len(losses))
        require(metrics[0]==ep and hits==metrics[2] and error<=2.e-6,
                'Recorded objective disagrees with training logits')
        maximum = max(maximum,error)
    return maximum


def paired(a,b):
    require(a['kind']=='Matched' and b['kind']=='Temporal' and
            all(a[k]==b[k] for k in ('mask','seed','indices','weights','device','parameters')) and
            all(x['order']==y['order'] and x['noise']==y['noise']
                for x,y in zip(a['trace'],b['trace'],strict=True)) and
            a['trace'][0]['logits'][0]==b['trace'][0]['logits'][0],
            'Unpaired training inputs or initial prediction')


def inspect(root,rows,repeat):
    proof, d = train.checked(root,rows,repeat),train.folder(root,repeat)
    control_docs = read(d/'controls.json')
    checks = []
    for mask in train.design.SPLITS:
        sample = assignment(rows,mask)
        gradient = control(rows,mask,control_docs[str(mask)])
        for seed in train.nets.SEEDS:
            entries = [read(d/(train.name(mask,k,seed)+'.json')) for k in train.models.ARMS]
            paired(*entries)
            errors = [trajectory(entry,sample) for entry in entries]
            checks.append(dict(mask=mask,seed=seed,exposures=len(sample[0])*72,
                               residual=gradient,errors=errors))
    require(len(checks)==21,'Incomplete comparison')
    out = d.parent/('history-repeat.json' if repeat else 'history-first.json')
    store(out,packed(dict(source=digest(d/'complete.json'),audit=digest(Path(__file__)),
                          checks=checks)))
    print('L18 · verified',len(checks),'matched comparisons and',
          sum(v['exposures'] for v in checks),'exposures',flush=True)
    return proof


def equal(left, right, a, b):
    return (left.keys()==right.keys() and all(torch.equal(left[k],right[k]) for k in left)
            and {k:v for k,v in a.items() if k not in ('model','seconds')} ==
                {k:v for k,v in b.items() if k not in ('model','seconds')})


def stamp(root):
    d = root/train.data.FOLDER
    source = [digest(d/k/'complete.json') for k in ('first','repeat')]
    histories = [d/f'history-{s}.json' for s in ('first','repeat')]
    code = digest(Path(__file__))
    a,b = map(read,histories)
    require([a['source'],b['source']]==source and a['audit']==code==b['audit']
            and a['checks']==b['checks'] and len(a['checks'])==21, 'Changed histories')
    return dict(source=source,method=code,histories=[digest(p) for p in histories],
                equal_models=42,equal_controls=35)


def compare(root,rows):
    proofs = [inspect(root,rows,v) for v in (False,True)]
    require(all(proofs[0][k]==proofs[1][k] for k in ('method','controls')), 'Different controls')
    for key in train.keys():
        name = train.name(*key)
        paths = [train.folder(root,repeat)/name for repeat in (False,True)]
        states = [train.load(d,key[1],v['fits'][name]).state_dict()
                  for d,v in zip(paths,proofs,strict=True)]
        items = [read(d.with_suffix('.json')) for d in paths]
        require(equal(*states,*items), 'Repeated training disagreement')
    store(root/train.data.FOLDER/'repeated.json',packed(stamp(root)))
    print('L18 · both installations reproduced every network, control and optimizer trace')


def verified(root, rows):
    require(read(root/train.data.FOLDER/'repeated.json') == stamp(root), 'Missing comparison')
    return [train.checked(root,rows,v) for v in (False,True)]


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('mode',choices=('first','compare'))
    args = cli.parse_args()
    torch.set_num_threads(2)
    selected = train.records(args.root)
    if args.mode=='first':
        inspect(args.root,selected,False)
    else:
        compare(args.root,selected)
