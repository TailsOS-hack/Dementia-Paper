"""WHV-L18. Recompute group membership, scores, operating points and resampled estimates."""
from __future__ import annotations

import argparse
from math import fsum, isfinite, tanh
from pathlib import Path

import numpy as np
import torch

from cortex.study import (center_audit as audit, group_audit as adaptive,
                          cortical_lock as seal, cortical_models as models,
                          cortical_report as report, cortical_train as train)
from cortex.study.brainlat_release import packed, store
from cortex.study.overlap import read
from cortex.study.prepare import digest, require


ARMS = ('Matched','Temporal','J','Blank','JTemporal','Comparison','Assignment')
CONTRASTS = ('Temporal-Matched','Blank-J','JTemporal-Blank','Comparison-Blank','Assignment-Blank',
             'JTemporal-Comparison','JTemporal-Assignment','Temporal-JTemporal','Matched-Blank')
SOURCES = ('Besga','COB','CLB')
BITS = dict(Besga=1,COB=2,CLB=4)


def calibration(rows, raw, cuts):
    accepted = 0
    require(set(cuts) == {'3','5','6','7'}, 'Calibration subsets incomplete')
    for name, cell in cuts.items():
        mask = int(name)
        pairs = [[i,mask-b] for i,r in enumerate(rows) if mask & (b:=BITS[r['origin']['center']])]
        require(cell['mask'] == mask and cell['source'] == pairs and set(cell['models']) == set(ARMS),
                'Calibration source mismatch')
        labels = [rows[i]['origin']['y'] for i,k in pairs]
        for arm, specs in cell['models'].items():
            values = [audit.scores(raw[i][str(k)].get(arm),specs) for i,k in pairs]
            selected = [(z,y) for (z,p),y in zip(values,labels,strict=True) if isfinite(z)]
            hard, second = audit.operating(labels,[p for z,p in values])
            require([specs[k] for k in ('n','ad','available','positive_available')] ==
                    [len(pairs),sum(labels),len(selected),sum(y for _,y in selected)] and
                    (hard,second) == (specs['threshold'],specs['balanced']),
                    'Population or calibration threshold changed')
            if specs['slope'] is None:
                require(specs['offset'] is hard is second is None and specs['failure'],
                        'Incomplete failure reason')
            else:
                z,y = zip(*selected,strict=True)
                audit.certificate(z,y,specs['slope'],specs['offset'])
                require(specs['bounded'] == (specs['slope'] <= .0100001) and
                        specs['failure'] == (None if hard is not None else 'infeasible threshold'),
                        'Calibration bounds incorrect')
            accepted += 1
    return accepted


def check_entries(blocks, table):
    require(set(blocks) == set(table['models']) == set(ARMS) and
            set(table['contrasts']) == set(CONTRASTS), 'Models or contrasts mismatch')
    count = 0
    for key in (*ARMS, *CONTRASTS):
        if key in blocks:
            series = blocks[key]
            entries = table['models'][key]
        else:
            left, right = key.split('-')
            series = {k:v-blocks[right][k] for k,v in blocks[left].items()}
            entries = table['contrasts'][key]
        require(set(series) == set(entries), 'Metrics mismatch')
        for name, v in series.items():
            audit.summary(v,entries[name])
            count += 1
    return count


def statistics(rows, raw, cuts, table, reps=10_000):
    rng = np.random.Generator(np.random.PCG64(180031))
    require(set(table) == {*SOURCES,'overall'}, 'Changed assessment groups')
    checked = 0
    sources = []
    for source in SOURCES:
        mask = str(7-BITS[source])
        group = table[source]
        indices = [i for i,r in enumerate(rows) if r['origin']['center'] == source]
        y = np.asarray([rows[i]['origin']['y'] for i in indices],int)
        age = np.asarray([rows[i]['origin']['age'] for i in indices],float)
        require([group[k] for k in ('n','ad','cn')] == [len(y),int(sum(y)),len(y)-int(sum(y))] and
                set(group['detail']) == set(ARMS), 'Cases or controls lost')
        draws = adaptive.resample(rng,y,reps)
        models = {}
        for arm in ARMS:
            policy = cuts[mask]['models'][arm]
            z,p = np.asarray([audit.scores(raw[i][mask].get(arm),policy) for i in indices],float).T
            require(np.array_equal(np.isfinite(z),[rows[i]['accepted'] for i in indices]),
                    'Score assigned to unsupported image')
            metrics = audit.metrics(y,age,draws,z,p,policy,group['detail'][arm])
            for label,field in ((0,'zero_rule_specificity'),(1,'zero_rule_sensitivity')):
                correct = np.isfinite(z) & (y == label) & ((z >= 0) == label)
                require(np.array_equal(draws[correct].sum(0)/sum(y == label),metrics[field]),
                        'Raw sign or denominator mismatch')
            models[arm] = metrics
        checked += check_entries(models, group)
        sources.append(models)
    combined = {}
    for arm in ARMS:
        fields = {k:sum(group[arm][k] for group in sources)/3 for k in sources[0][arm]}
        worst = np.ones(reps+1)
        for source in sources:
            for key in ('zero_rule_sensitivity','zero_rule_specificity'):
                worst = np.minimum(worst,source[arm][key])
        combined[arm] = dict(**fields,minimum=worst)
    return checked + check_entries(combined,table['overall'])


def control(row, arm, coefficients):
    c,_,v,h,t,a,_,_ = row['ratios']
    f = [-h,-a,-c,v,t/max(t+h,1.e-6)]
    if arm!='J':
        temporal, comparison, assigned = row['cortical']
        f.append(dict(Blank=0.,JTemporal=-temporal,Comparison=-comparison,Assignment=-assigned)[arm])
    b = coefficients['coef']
    args = zip(f,coefficients['mean'],coefficients['spread'],b[:-1],strict=True)
    return fsum([b[-1]]+[2*tanh((x-m)/(2*s))*w for x,m,s,w in args])


def load_members(directory,proof,mask,name):
    group = []
    for seed in (101,307,809):
        k = f'{mask}-{name}-{seed}'
        f = directory/(k+'.pt')
        require(not f.is_symlink() and digest(f)==proof['fits'][k]['weights'],'Changed weight file')
        m = models.Cortical(name)
        m.load_state_dict(torch.load(f,map_location='cpu',weights_only=True),strict=True)
        group.append(m.eval())
    return group


@torch.no_grad()
def networks(root,rows,raw,proof,repeat):
    directory = train.folder(root,repeat)
    nets = {str(m):{k:load_members(directory,proof,m,k) for k in ARMS[:2]} for m in range(1,7)}
    controls = read(directory/'controls.json')
    inputs = root/'cortical-study/inputs'
    records = read(inputs/'index.json')['records']
    totals = dict(neural=0,controls=0)
    for i,(row,scores) in enumerate(zip(rows,raw,strict=True)):
        require(set(scores)=={str(m) for m in range(1,7) if m&BITS[row['origin']['center']]==0},
                'Evaluation source seen in fitting')
        if not row['accepted']:
            require(all(not group for group in scores.values()) and records[i]['reason']
                    and records[i]['file'] is None and 'tensor' not in row,'Deferred case scored')
            continue
        x_path, f_path = root/'center-development'/f'{i:03}.npy',inputs/f'{i:03}.npz'
        require(digest(x_path)==row['tensor'] and digest(f_path)==records[i]['file']
                and records[i]['source']==row['tensor'],'Input digest mismatch')
        x = torch.from_numpy(np.load(x_path,allow_pickle=False))[None]
        with np.load(f_path,allow_pickle=False) as block:
            f = torch.from_numpy(block['field'])[None,None]
        for m,values in scores.items():
            require(set(values)==set(ARMS) and i not in controls[m]['indices'],'Wrong study support')
            for k in ARMS[2:]:
                expected = control(row,k,controls[m]['models'][k])
                require(len(values[k])==1,'Multiple regional outputs')
                audit.equal(expected,values[k][0])
                totals['controls'] += 1
            for k in ARMS[:2]:
                require([float(v(x,f).item()) for v in nets[m][k]]==values[k],
                        'Repeated forward pass differs')
                totals['neural'] += 3
        if (i+1)%30==0:
            print('L18 · score replay',int(repeat)+1,i+1,'of',len(rows),flush=True)
    n = sum(v['accepted'] for v in rows)
    require(totals==dict(neural=18*n,controls=15*n),'Incomplete explicit replay')
    return totals


def identity(root):
    return dict(code=digest(Path(__file__)),source=digest(root/report.OUT/'summary.json'),
                statistics=digest(Path(audit.__file__)),draws=digest(Path(adaptive.__file__)))


def verify(root):
    torch.set_num_threads(2)
    initial = identity(root)
    doc = read(root/report.OUT/'summary.json')
    rows,raw,cuts,pooled,proofs = seal.verify(root)
    flow = doc['coverage']
    require(doc['method']==report.identity(root) and doc['pooled']==pooled
            and flow['planned']==len(rows) and flow['ad']==sum(v['origin']['y'] for v in rows)
            and flow['available_ad']==sum(v['accepted'] and v['origin']['y'] for v in rows)
            and flow['supported']==sum(v['accepted'] for v in rows)
            and flow['lost']==sum(v.get('stage')=='cortical' for v in rows) and
            flow['prior']==flow['lost']+flow['supported'],'Incorrect failure accounting')
    results = [networks(root,rows,raw,p,bool(i)) for i,p in enumerate(proofs)]
    require(results[0]==results[1],'Changed repeat totals')
    c = calibration(rows,raw,cuts)
    n = statistics(rows,raw,cuts,doc['results'])
    require(c==28 and identity(root)==initial,'Incomplete audit')
    receipt = dict(method=initial,calibrations=c,estimates=n,counts=results)
    store(root/report.OUT/'recheck.json',packed(receipt))
    print('L18 · verified both fits and',n,'paired estimates')


def checked(root):
    doc = read(root/report.OUT/'recheck.json')
    require(doc['method']==identity(root) and doc['calibrations']==28 and doc['estimates']>0,
            'Missing paired analysis audit')
    return seal.verify(root)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    verify(cli.parse_args().root)
