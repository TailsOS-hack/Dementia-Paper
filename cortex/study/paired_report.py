"""WHV-P2 post hoc paired training. Report all outcomes, including failure to advance."""
from __future__ import annotations

from collections import Counter
import argparse
from pathlib import Path

import numpy as np
import torch

from cortex import geometry,inference,networks
from cortex.study import fit,freeze,paired_fit as train,paired_seal as seal
from cortex.study import paired_views as views,paired_stats as analysis
from cortex.study.cache import private,write_json
from cortex.study.overlap import read
from cortex.study.prepare import digest, require

LEVELS = ('clean',)+views.TEST


def load_models(root,out,lock,reference,arm,role):
    """F has E's architecture. Keep their training identity and seals distinct."""
    require(arm in ('E','F') and role in (-1,0,1,2,3),'Invalid model')
    if arm=='E' and role<0:
        return inference.Ensemble.load(root/'run/frozen/E.pt',reference['arms']['E']['sha256'])
    cal = (lock['models'][arm]['folds'][str(role)]['calibration'] if role>=0
           else lock['models'][arm]['refit'])
    models = []
    for seed in networks.SEEDS:
        if arm=='E':
            key = f'fold{role}_{seed}'
            folder = root/'run/E'
            record = folder/(key+'.json')
            require(digest(record)==reference['arms']['E']['records'][key],'Original record mismatch')
            wanted = read(record)['model_hash']
        else:
            key = train.name((role,) if role>=0 else (),seed)
            folder = out/'F'
            wanted = lock['fits']['F'][key]['weights']
        path = folder/(key+'.pt')
        require(digest(path)==wanted,'Frozen weight changed')
        net = networks.make_model('E')
        net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True),strict=True)
        require(all(torch.isfinite(w).all() for w in net.state_dict().values()),'Nonfinite weights')
        models.append(net)
    return inference.Ensemble('E',models,cal,fingerprint=f'{views.VERSION}-{arm}-{role}')


def features(root,out,i,ref,conditions):
    with fit.load_array(root/'tensors',i,ref) as a:
        yield 'clean',a['x']
    for level in views.TEST:
        row = conditions[i,level]
        if not row['accepted']:
            yield level,None
            continue
        path = out/'assessment'/f'{level}-{i:03}.npz'
        require(digest(path)==row['archive'],'Stale stress inputs')
        with np.load(path,allow_pickle=False) as a:
            yield level,a['x']


def summarize(y,records,cuts):
    matrices = {arm:[[q[k].get(arm) for k in LEVELS] for q in records] for arm in ('E','F')}
    result = analysis.stressed(y,matrices,cuts,LEVELS)
    groups = analysis.draws(y)
    for k in views.TEST:
        raw = np.array([q['clean']['fractions'] for q in records])
        alt = np.array([q[k].get('fractions',[np.nan]*8) for q in records])
        result.setdefault('fractions',{})[k] = {
            field:dict(signed=analysis.summarize((alt-raw)[:,j],groups),
                       absolute=analysis.summarize(abs(alt-raw)[:,j],groups))
            for j,field in enumerate(geometry.CHANNELS[2:])}
    return result


def evaluate(root,out):
    torch.set_num_threads(3)
    private(out/'results')
    lock = seal.verify(root,out)
    ref = freeze.verify_lock(root/'tensors',root/'run')
    test = views.inspect(root,out,'assessment')
    conditions = {(r['i'],r['view']):r for r in test}
    roster = fit.manifest(root/'tensors')
    models = {(arm,k):load_models(root,out,lock,ref,arm,k) for arm in ('E','F') for k in range(-1,4)}
    result = dict(assessment_failures=dict(Counter(r['failure'] for r in test if not r['accepted'])),
                  acquired=len(test),fit_views=lock['training_views'],fit_failures=lock['training_failures'])
    scores = {}
    maximum = 0.
    max_parity = 0.
    for subset in ('train','val'):
        rows = [(i,r) for i,r in enumerate(roster) if r['split']==subset]
        y = np.array([r['y'] for i,r in rows])
        cuts = {'E':[],'F':[]}
        if subset=='train':
            result['nested'] = analysis.nested_metrics(y,lock['models'])
        else:
            old = read(root/'report/validation.json')
            require(old['lock']==digest(root/'run/lock.json'),'Wrong historical evaluation')
        participants = []
        for j,(i,r) in enumerate(rows):
            role = int(lock['roles'][j]) if subset=='train' else -1
            person = dict(i=i,role=role)
            for arm in cuts:
                cuts[arm].append(models[arm,role].threshold)
            for level,x in features(root,out,i,r,conditions):
                entry = person[level] = {}
                if x is None:
                    entry.update(failure=conditions[i,level]['failure'])
                    continue
                require(x.shape==(10,64,64,64) and np.isfinite(x).all() and x[1].sum()>0,'Wrong features')
                entry['fractions'] = (x[2:].sum(axis=(1,2,3),dtype='d')/x[1].sum(dtype='d')).tolist()
                for arm in ('E','F'):
                    net = models[arm,role]
                    p = float(net.predict(x)[0][0])
                    require(np.isfinite(p) and 0<=p<=1,'Invalid score')
                    entry[arm] = p
                    if level=='clean':
                        item=net.explain(x)
                        max_parity = max(max_parity,item.error,abs(item.probability-p))
                        require(max_parity<=1e-6,'Inconsistent attribution replay')
                        if subset=='train':
                            expected = lock['models'][arm]['probability'][j]
                        elif arm=='E':
                            expected = old['models']['E']['probabilities'][j]
                        else:
                            continue
                        maximum = max(maximum,abs(p-expected))
                        require(maximum<=1e-6 and (p>=net.threshold)==(expected>=net.threshold),
                                'Clean prediction differs from frozen value')
            participants.append(person)
            print(f'P2 locked assessment · {subset} · {j+1}/{len(rows)}',flush=True)
        scores[subset] = dict(people=participants,thresholds=cuts)
        findings = summarize(y,participants,cuts)
        if subset=='train':
            result['internal'] = findings
            result['decision'] = analysis.advance(findings)
        else:
            result['historical_validation'] = findings
    seal.verify(root,out)
    result.update(max_prediction_error=maximum,max_map_replay_error=max_parity)
    write_json(out/'results/records.json',scores)
    write_json(out/'results/summary.json',dict(version=views.VERSION,selection=digest(out/'lock.json'),
               assessment=digest(out/'assessment/index.json'),summary=result))
    print('Paired study complete. No model or threshold has been deployed.')


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('folder',type=Path)
    args = p.parse_args()
    evaluate(args.root,args.folder)
