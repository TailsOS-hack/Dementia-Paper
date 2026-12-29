"""D2 analysis. Issue no results before the sealed D1 first-run check."""
from __future__ import annotations

import argparse
from collections import Counter
import math
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from cortex.study import dallas_score, reacquisition_score as paired, reacquisition_fetch as source
from cortex.study.cache import private,write_json
from cortex.study.overlap import read
from cortex.study.prepare import digest,require

DRAWS,SEED = 10000,204602


def describe(values):
    a = np.array(values,dtype='d')
    n = len(a)
    require(a.ndim==1 and n<=10 and np.isfinite(a).all(), 'Invalid number or repeated participant')
    out = dict(n=n,mean=None,median=None,ci=None)
    if n:
        out.update(mean=float(a.mean()),median=float(np.median(a)))
    if n>=2:
        draws = np.random.Generator(np.random.PCG64(SEED)).choice(a,size=(DRAWS,n))
        out.update(ci=np.quantile(draws.mean(axis=1),[.025,.975]).tolist())
    return out


def rate(events):
    n = len(events)
    require(all(type(x) is bool for x in events), 'Invalid rate')
    k = sum(events)
    limits = None
    if n:
        bounds = binomtest(k,n).proportion_ci(confidence_level=.95,method='exact')
        limits = [float(bounds.low),float(bounds.high)]
    return dict(n=n,k=k,rate=k/n if n else None,ci=limits)


def transition(available):
    return dict(first_only=available.count((True,False)),second_only=available.count((False,True)),
                both=available.count((True,True)),neither=available.count((False,False)))


def choices(values,threshold):
    require(math.isfinite(threshold) and 0<=threshold<=1 and
            all(0<=v<=1 for pair in values for v in pair),'Invalid prediction')
    rises = sum(a<threshold<=b for a,b in values)
    falls = sum(a>=threshold>b for a,b in values)
    difference = rate([(a>=threshold)!=(b>=threshold) for a,b in values])
    require(difference['k']==rises+falls,'Threshold count changed')
    return dict(up=rises,down=falls,changed=difference)


def compare(values):
    diff = [second-first for first,second in values]
    return dict(signed=describe(diff),absolute=describe([abs(v) for v in diff]))


def aggregate(pairs,threshold,quality_cut):
    require(len(pairs)==10 and len({q['index'] for q in pairs})==10,'Missing or repeated visit')
    released = [tuple(s['accepted'] for s in q['scans']) for q in pairs]
    quality_ok = [tuple(s['quality']['available'] for s in q['scans']) for q in pairs]
    require(all(len(v)==2 and all(type(k) is bool for k in v) for v in released+quality_ok),
            'Unknown availability')
    usable = [p['scans'] for p in pairs if all(s['accepted'] for s in p['scans'])]
    passed = [p['scans'] for p in pairs if all(s['quality']['available'] for s in p['scans'])]
    scores = [(a['p'],b['p']) for a,b in usable]
    qvalues = [(a['quality']['index'],b['quality']['index']) for a,b in passed]
    outcomes = dict(availability=transition(released),values=compare(scores),**choices(scores,threshold))
    outcomes['large'] = rate([abs(b-a)>=.05 for a,b in scores])
    outcomes['stops'] = [dict(Counter(p['scans'][j]['failure'] for p in pairs
                                      if not p['scans'][j]['accepted'])) for j in range(2)]
    monitor = dict(availability=transition(quality_ok),values=compare(qvalues),**choices(qvalues,quality_cut))
    monitor['stops'] = [sum(not row[j] for row in quality_ok) for j in range(2)]
    regions = {'intracranial':compare([(a['icv'],b['icv']) for a,b in usable])}
    for key in ('Hippocampus','LatVent'):
        regions[key] = compare([tuple(sum(v['regions'][key])/1000 for v in both) for both in usable])
    status = [pair['registration'] for pair in pairs]
    for r,both in zip(status,released,strict=True):
        require((r['state']=='missing')==(not all(both)), 'Different pairing for map comparison')
        if r['state']=='aligned':
            require(.85<=r['mask']<=1, 'Bad tissue alignment')
    reg = dict(Counter(r['state'] for r in status))
    require(reg.get('missing',0)+len(usable)==len(pairs) and
            set(reg)<=set(('missing','aligned','overlap','nonfinite','registration')),
            'Availability and alignment disagree')
    fields = {}
    for key in ('rank','dice','mask'):
        values = [v[key] for v in status if v['state']=='aligned' and v[key] is not None]
        require(all((-1 if key=='rank' else 0)<=v<=1 for v in values),'Invalid agreement')
        fields[key] = describe(values)
    return dict(people=10,images=20,prediction=outcomes,quality=monitor,ml=regions,
                maps=dict(states=reg,**fields))


def match(accepted,item):
    signature = {k:v for k,v in item.items() if k not in ('proof','digest','seconds')}
    observed = {k:v for k,v in accepted.items() if k not in ('quality','icv','logits')}
    require(observed==signature,'First-run result changed')


def collect(root):
    folder = root/source.FOLDER/'results'
    d1 = root/'dallas-scores'
    checked = read(d1/'recheck.json')
    require(checked['method']['summary']==digest(d1/'summary.json') and
            checked['method']['seal']==digest(d1/'finished.json') and
            checked['method']['verification']==digest(Path(__file__).with_name('dallas_recheck.py')),
            'D1 recheck required')
    manifest = read(d1/'finished.json')
    first = digest(d1/'method.json')
    require(read(d1/'method.json')==dallas_score.signature(root) and manifest['proof']==first and
            len(manifest['hashes'])==957,'Unsealed comparison')
    roster,_,_,state = paired.signature(root)
    complete = read(folder/'finished.json')
    tag = digest(folder/'method.json')
    require(state==read(folder/'method.json') and tag==complete['method'] and len(complete['receipts'])==10,
            'Study identity changed')
    records = []
    for i,record in enumerate(roster):
        case = folder/f'{i:02}.json'
        require(digest(case)==complete['receipts'][i],'Changed paired result')
        current = paired.load(case,tag,i,record)
        idx = record['index']
        path = d1/f'{idx:04}.json'
        require(manifest['hashes'][idx]==digest(path),'Unsealed comparison scan')
        original = read(path)
        dallas_score.verify_case(original,record['first'],first)
        match(current['scans'][0],original)
        records.append(current)
    proof = dict(method=tag,pairs=digest(folder/'finished.json'),reference=digest(d1/'finished.json'),
                 verified=digest(d1/'recheck.json'),report=digest(Path(__file__)),draws=DRAWS,seed=SEED)
    return records,proof,state


def report(root):
    folder = root/source.FOLDER/'results'
    private(folder)
    rows,stamp,settings = collect(root)
    summary = aggregate(rows,settings['threshold'],settings['quality'])
    write_json(folder/'summary.json',dict(method=stamp,summary=summary))
    print('Verified all ten first-run receipts and computed the paired summaries.')


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('root',type=Path)
    report(cli.parse_args().root)
