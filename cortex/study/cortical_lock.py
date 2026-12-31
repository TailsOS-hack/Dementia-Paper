"""WHV-L18. Repeat held-out-source scoring using paired explicit spatial inputs."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from cortex.study import (center_lock as base, center_sampling as design, cortical_history as history,
                          cortical_input as data, cortical_models as models, cortical_train as fit)
from cortex.study.brainlat_release import packed, store
from cortex.study.cache import private
from cortex.study.overlap import read
from cortex.study.prepare import digest, require


ALL = (*models.ARMS,*models.CONTROLS)


def identity(root):
    return dict(plan=digest(data.PLAN),training=digest(root/data.FOLDER/'repeated.json'),
                code=digest(Path(__file__)),modules={m.__name__:digest(Path(m.__file__))
                    for m in (history,fit,data,models,base,design,base.numeric,base.networks,base.stats)})


def destination(root, repeat):
    d = root/data.FOLDER/('scores-repeat' if repeat else 'scores-first')
    require(not d.is_symlink() and not d.parent.is_symlink(),'Linked score destination')
    return d


def members(root, repeat, proof, mask):
    d = fit.folder(root,repeat)
    return {kind:[fit.load(d/(key:=fit.name(mask,kind,seed)),kind,proof['fits'][key])
                  for seed in fit.nets.SEEDS] for kind in models.ARMS}


def arrays(root,row,stamp):
    require(row['accepted'], 'Deferred scan cannot receive a score')
    entry,pair = data.read_one(root/data.INPUT,row,stamp,True)
    require(entry['data']['native']['shares']==row['cortical'],'Changed cortical measurement')
    x = fit.base.tensor(root,row)
    field = pair[1]
    require(np.all(x[2][field>0]>0),'Cortical signal outside base cortex')
    return torch.from_numpy(x)[None], torch.from_numpy(field)[None,None]


@torch.no_grad()
def explicit(networks,x,field,share):
    require(x.shape==(1,10,64,64,64) and field.shape==(1,1,64,64,64)
            and 0 < share < 1 and abs(field.double().mean().item()-share) <= 1.e-7,
            'Inconsistent inference fields')
    pooled = F.avg_pool3d(x,2)
    scalar = torch.tensor([[share]],dtype=torch.float32)
    full,errors = {},[]
    for arm, group in networks.items():
        require(arm in models.ARMS and len(group)==3 and all(m.choice==arm for m in group),
                'Wrong model for field')
        values = []
        for m in group:
            z, acts = m(x,field,capture=True)
            quick = m.reduced((pooled,scalar))[0]
            err = abs(float(quick.item()-z.item()))
            require(abs(acts[:,-1].double().mean().item()-share)<=1.e-7 and
                    err<=1.e-4 and np.isfinite(z.item()), 'Failure of pooled path equivalence')
            errors.append(err)
            values.append(float(z.item()))
        full[arm] = values
    return full,max(errors)


def assignments(rows,raw):
    for i,(r,v) in enumerate(zip(rows,raw,strict=True)):
        bit = design.group_key(r['origin']['center'])
        require(i==r['i'] and set(v)=={str(m) for m in design.SPLITS if not m&bit}
                and len(v)==3, 'Forbidden or missing source split')
        for scores in v.values():
            require(set(scores)==(set(ALL) if r['accepted'] else set()), 'Unequal support')
            for k,values in scores.items():
                require(len(values)==(3 if k in models.ARMS else 1) and
                        all(type(a) is float for a in values) and np.isfinite(values).all(),
                        'Invalid raw output')


def rules(rows,raw):
    assignments(rows,raw)
    output = {}
    for m in base.CALIBRATE:
        pairs = base.composition(rows,m)
        labels = [rows[i]['origin']['y'] for i,k in pairs]
        models = {key:base.calibrate(labels,[raw[i][str(k)].get(key) for i,k in pairs])
                  for key in ALL}
        require(all(a['n']==len(pairs) and a['available']==sum(rows[i]['accepted'] for i,k in pairs)
                    for a in models.values()),'Different calibration population')
        output[str(m)] = dict(mask=m,source=pairs,models=models)
    return output


def replay(root,rows,proof,repeat):
    directory = fit.folder(root,repeat)
    controls = read(directory/'controls.json')
    nets = {m:members(root,repeat,proof,m) for m in range(1,7)}
    stamp = digest(root/data.INPUT/'method.json')
    outputs,errors = [],[]
    for i,row in enumerate(rows):
        held = design.group_key(row['origin']['center'])
        current = {str(m):{} for m in nets if not m&held}
        if row['accepted']:
            x,field = arrays(root,row,stamp)
            for key in current:
                group = controls[key]
                require(i not in group['indices'], 'Control leakage')
                scores,err = explicit(nets[int(key)],x,field,row['cortical'][0])
                for k,control in group['models'].items():
                    scores[k] = [float(design.logits([models.measures(row,k)],control)[0])]
                current[key] = scores
                errors.append(err)
        outputs.append(current)
        if (i+1)%30==0:
            print('L18 · paired scores',i+1,'of',len(rows),flush=True)
    require(len(errors)==3*sum(v['accepted'] for v in rows),'Missing eligible comparisons')
    return outputs, dict(comparisons=6*len(errors),maximum=max(errors))


def seal(root,repeat):
    torch.set_num_threads(2)
    rows = fit.records(root)
    proof = history.verified(root,rows)[int(repeat)]
    d = destination(root,repeat)
    private(d)
    initial = identity(root)
    raw, check = replay(root,rows,proof,repeat)
    cuts = rules(rows,raw)
    require(initial==identity(root) and fit.checked(root,rows,repeat)==proof and
            fit.records(root)==rows,'Input changed during replay')
    store(d/'omitted.json',packed(raw))
    doc = dict(method=initial,source=digest(fit.folder(root,repeat)/'complete.json'),
               raw=digest(d/'omitted.json'),calibration=cuts,pooled=check)
    store(d/'lock.json',packed(doc))
    store(d.parent/(d.name+'.sha256'), (digest(d/'lock.json')+'\n').encode('ascii'))
    print('L18 · sealed calibration and omitted-source scores. Pooled comparisons',check)


def verify(root):
    rows = fit.records(root)
    proofs = history.verified(root,rows)
    outcomes = []
    for repeat in (False,True):
        d = destination(root,repeat)
        f = d.parent/(d.name+'.sha256')
        require(not any(p.is_symlink() for p in (d/'lock.json',d/'omitted.json',f)) and
                digest(d/'lock.json')==f.read_text().strip(),'Changed score record')
        doc, raw = read(d/'lock.json'),read(d/'omitted.json')
        require(doc['method']==identity(root) and
                doc['source']==digest(fit.folder(root,repeat)/'complete.json') and
                doc['raw']==digest(d/'omitted.json') and rules(rows,raw)==doc['calibration']
                and doc['pooled']['comparisons']==18*sum(v['accepted'] for v in rows)
                and 0<=doc['pooled']['maximum']<=1.e-4,'Changed calibration or score inputs')
        outcomes.append((raw,doc['calibration'],doc['pooled']))
    require(outcomes[0]==outcomes[1],'Repeated scores differ')
    return rows,*outcomes[0],proofs


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--repeat',action='store_true')
    args = cli.parse_args()
    seal(args.root,args.repeat)
