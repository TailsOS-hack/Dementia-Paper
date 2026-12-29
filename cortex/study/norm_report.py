"""Evaluate WHV-G1 against locked P2 outputs and technical transfer series."""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import torch

from cortex.study import fit,norm_fit,norm_prepare,norm_score,norm_seal as seal,norm_stats as stats
from cortex.study import paired_report as base,paired_views
from cortex.study.cache import private,write_json
from cortex.study.overlap import read
from cortex.study.prepare import digest,require


def mechanism(root,nets):
    slope = torch.tensor(norm_prepare.verify(root),dtype=torch.float32)
    data = {}
    for a in seal.ALL:
        net = nets[a,-1]
        raw = [float(norm_fit.response(model,slope).detach()) for model in net.models]
        data[a] = dict(raw_per_seed=raw,raw=float(np.mean(raw)),
                       change_in_calibrated_logit=float(np.mean(raw)*net.slope),
                       slope=net.slope,offset=net.offset,threshold=net.threshold)
    return data


def checked_write(dest,record):
    if dest.exists():
        require(read(dest)==record,'Different previous assessment')
    else:
        write_json(dest,record)


def clinical(root,key='g1'):
    from cortex.study import structure_report as anatomy
    require(key in seal.PAIRS,'Invalid clinical analysis')
    arms = ('E','F',*seal.PAIRS[key])
    contrasts = anatomy.CONTRASTS if key=='i1' else stats.CONTRASTS
    dest = root/key/'results'
    private(dest)
    torch.set_num_threads(3)
    lock,paired,models = seal.models(root,range(-1,4),key)
    proof = digest(root/key/'lock.json')
    parent = read(root/'p2/results/summary.json')
    require(parent['selection']==digest(root/'p2/lock.json') and
            parent['assessment']==digest(root/'p2/assessment/index.json'),'Inconsistent P2 results')
    reference = read(root/'p2/results/records.json')
    test = paired_views.inspect(root,root/'p2','assessment')
    variants = {(r['i'],r['view']):r for r in test}
    roster = fit.manifest(root/'tensors')
    records = {}
    summary = {}
    if key=='g1':
        summary.update(mechanism=mechanism(root,models),
                       reference=read(root/'norm/reference/reference.json')['summary'])
    max_error = 0.
    for part in ('train','val'):
        rows = [(i,r) for i,r in enumerate(roster) if r['split']==part]
        y = np.array([r['y'] for i,r in rows])
        saved = reference[part]
        subject = []
        cuts = {arm:[] for arm in arms}
        require(len(rows)==len(saved['people'])==(32 if part=='train' else 11),'Wrong denominator')
        for j,(i,r) in enumerate(rows):
            role = int(lock['roles'][j]) if part=='train' else -1
            other = saved['people'][j]
            require(i==other['i'] and role==other['role'],'Different person or fold')
            item = dict(i=i,role=role)
            for arm in arms:
                threshold = models[arm,role].threshold
                cuts[arm].append(threshold)
                if arm in ('E','F'):
                    require(saved['thresholds'][arm][j]==threshold,'Different threshold')
            for level,x in base.features(root,root/'p2',i,r,variants):
                entry = item[level] = {}
                if x is None:
                    require('failure' in other[level],'Different processing coverage')
                    entry.update(failure=variants[i,level]['failure'])
                    continue
                require(x.shape==(10,64,64,64) and np.isfinite(x).all(),'Changed image shape or values')
                for arm in arms:
                    net = models[arm,role]
                    result = net.explain(x)
                    p = entry[arm] = float(result.probability)
                    max_error = max(max_error,result.error)
                    expected = []
                    if arm in ('E','F'):
                        expected.append(other[level][arm])
                    if level=='clean' and part=='train':
                        which = lock if arm in seal.PAIRS[key] else paired
                        expected.append(which['models'][arm]['probability'][j])
                    for q in expected:
                        max_error = max(max_error,abs(p-q))
                        require((p>=net.threshold)==(q>=net.threshold),'Call changed')
                    if arm in ('E','F'):
                        entry[arm] = other[level][arm]
                    if key=='i1' and level=='clean' and arm in seal.PAIRS[key]:
                        entry[arm+'_detail'] = anatomy.decompose(x,net,result,arm)
                    require(max_error<=1e-6 and result.layer==(16,16,16),'Explanation or replay mismatch')
            subject.append(item)
            print(f'{key} assessment · {part} · {j+1}/{len(rows)}',flush=True)
        records[part] = dict(people=subject,thresholds=cuts)
        section = 'internal' if part=='train' else 'historical_validation'
        data = stats.clinical(y,subject,cuts,contrasts=contrasts)
        require(data['arms']['F']==parent['summary'][section]['arms']['F'] and
                data['arms']['E']==parent['summary'][section]['arms']['E'],'P2 estimates not reproduced')
        if key=='i1':
            data.update(explanations=anatomy.explanations(subject,cuts,y))
        summary[section] = data
    if key=='i1':
        summary['decision'] = anatomy.priority(summary['internal'])
    seal.verify(root,key)
    checked_write(dest/'clinical-records.json',records)
    checked_write(dest/'clinical.json',dict(selection=proof,summary=summary,
                  assessment=parent['assessment'],max_error=max_error,
                  records=digest(dest/'clinical-records.json')))
    print('Completed locked comparisons. No model or clinical decision authorized.',flush=True)


def technical(root):
    dest = root/'g1/results'
    private(dest)
    _,_,models = seal.models(root,(-1,))
    proof = digest(root/'g1/lock.json')
    cuts = {a:models[a,-1].threshold for a in seal.ALL}
    transfer = {}
    sources = {}
    for k,name in enumerate(norm_score.TRANSFER):
        rows = norm_score.collect(root,name,proof)
        sources[name] = [digest(root/'g1'/name/f'{i:03}.json') for i in range(len(rows))]
        if name=='temple':
            subset = [row for row in rows if row['age']>=40]
            require(len(subset)==53,'Inconsistent primary age group')
            transfer['primary'] = stats.technical(subset,cuts)
        transfer[name] = stats.technical(rows,cuts,seed=416702+k)
    checked_write(dest/'technical.json',dict(selection=proof,summary=transfer,records=sources))
    print('Completed prespecified technical transfer comparisons.',flush=True)


def report(root):
    seal.verify(root)
    dest = root/'g1/results'
    technical(root)
    a = read(dest/'clinical.json')
    b = read(dest/'technical.json')
    require(a['selection']==b['selection']==digest(root/'g1/lock.json') and
            a['assessment']==digest(root/'p2/assessment/index.json') and
            a['records']==digest(dest/'clinical-records.json'),'Changed results')
    c,t = a['summary'],b['summary']
    verdict = stats.advance(c['internal'],t['primary'])
    checked_write(dest/'summary.json',dict(selection=a['selection'],clinical=digest(dest/'clinical.json'),
                  technical=digest(dest/'technical.json'),summary=dict(**c,transfer=t,decision=verdict,
                  max_error=a['max_error'])))
    print('WHV-G1 report complete. Eligibility refers only to further research.')


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    mode = dict(clinical=clinical,technical=technical,report=report)
    cli.add_argument('operation',choices=tuple(mode))
    args = cli.parse_args()
    mode[args.operation](args.root)
