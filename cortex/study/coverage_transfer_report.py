"""WHV-L19. Record availability and paired volunteer-level technical contrasts."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from cortex.study import coverage_transfer as trial
from cortex.study.brainlat_release import packed, store
from cortex.study.overlap import read
from cortex.study.prepare import digest, require


N = 10000
SEED = 190032


def collect(root):
    home = root/trial.OUT
    schedule,_,spec = trial.manifest(root)
    stamp = digest(home/'method.json')
    proof = read(home/'complete.json')
    require(proof['method']==stamp and read(home/'method.json')==spec,'Provenance changed')
    result = []
    expected = set()
    for item,t in zip(proof['records'],schedule,strict=True):
        require({k:item[k] for k in t}==t,'Allocation changed')
        row = dict(t)
        if t['eligible']:
            events = {}
            plan = dict(t)
            for mode,receipt in zip(trial.MODES,item['receipts'],strict=True):
                f,log = trial.paths(home,t['index'],mode)
                require(digest(log)==receipt,'Unverified outcome')
                rec = trial.verify(home,plan,mode,stamp)
                if rec['labels'] is not None:
                    expected.add(f.name)
                if mode=='clean':
                    require(rec['outcome']=='prepared','Changed reference outcome')
                    with np.load(f,allow_pickle=False) as z:
                        plan['cut'] = trial.trial.depth(z['labels'],t['face']//2,bool(t['face']%2))
                flags = rec['measures']['flags'] if rec['measures'] else dict.fromkeys(trial.RULES)
                require(set(flags)==set(trial.RULES) and all(v is None or type(v) is bool
                        for v in flags.values()),'Unsupported outcome')
                events[mode] = dict(status=rec['outcome'],flags=flags)
            row.update(events=events,loss=plan['cut']['removed']/plan['cut']['original'])
        else:
            require(item['receipts'] is None and
                    all(not p.exists() for k in trial.MODES for p in trial.paths(home,t['index'],k)),
                    'Unexpected altered input')
        result.append(row)
    require({p.name for p in home.glob('*.npz')}==expected, 'Unaccounted anatomy')
    return result


def criterion(row,condition,measure,rule=None):
    event = row['events'][condition]
    prepared = event['status']=='prepared'
    flag = event['flags'].get(rule)
    if measure=='prepared':
        require(rule is None,'Preparation has no additional gate')
        return prepared
    require(rule in trial.RULES and measure in ('alert','missing','caught','escaped'),
            'Unknown measurement')
    return dict(alert=flag is True,missing=flag is None,caught=prepared and flag is True,
                escaped=prepared and flag is not True)[measure]


def counts(rows,mode):
    def count(key,k=None):
        selected = [r for r in rows if criterion(r,mode,key,k)]
        return dict(scans=len(selected),people=len({r['person'] for r in selected}))
    info = dict(outcome=dict(Counter(r['events'][mode]['status'] for r in rows)),
                prepared=count('prepared'))
    for k in trial.RULES:
        findings = {q:count(q,k) for q in ('alert','missing','caught','escaped')}
        require(findings['caught']['scans']+findings['escaped']['scans']==info['prepared']['scans'],
                'Noncomplementary outcomes')
        info[k] = findings
    return info


def summaries(eligible,n=N):
    people = sorted({v['person'] for v in eligible})
    require(people and n>0, 'No eligible subjects')
    groups = [[v for v in eligible if v['person']==i] for i in people]
    rng = np.random.Generator(np.random.PCG64(SEED))
    picks = rng.integers(len(groups),size=(n,len(groups)))
    def compute(mode,event,rule):
        return np.asarray([sum(criterion(r,mode,event,rule) for r in block)/len(block)
                           for block in groups])
    def interval(vector):
        means = vector[picks].mean(1)
        return dict(people=len(groups),estimate=float(vector.mean()),
                    ci=np.quantile(means,[.025,.975],method='linear').tolist(),
                    constant=bool(np.ptp(vector)<1.e-12))
    cells = {}
    for key in trial.RULES:
        cells[key] = dict(difference=interval(compute('zero','alert',key)-compute('noise','alert',key)),
                          intact=interval(compute('clean','alert',key)),
                          residual=interval(compute('noise','escaped',key)))
    cells['variable_minus_quiet'] = interval(compute('noise','escaped','variable')-
                                             compute('noise','escaped','quiet'))
    return cells


def summary(rows,n=N):
    eligible = [v for v in rows if v['eligible']]
    require(eligible and all(v['events']['clean']['status']=='prepared' and
            0.01<=v['loss']<1. for v in eligible),'Invalid original eligibility or tissue loss')
    return dict(planned=len(rows),original_failed=len(rows)-len(eligible),retained=len(eligible),
                people=len({t['person'] for t in rows}),active=len({t['person'] for t in eligible}),
                by_face=[sum(t['face']==j for t in eligible) for j in range(6)],
                mean_loss=float(np.mean([v['loss'] for v in eligible])),
                results={k:counts(eligible,k) for k in trial.MODES},
                analysis=summaries(eligible,n))


def identity(root):
    return dict(source=digest(root/trial.OUT/'complete.json'),code=digest(Path(__file__)),
                plan=digest(trial.PLAN),method=digest(Path(trial.__file__)),seed=SEED,draws=N)


def run(root):
    meta = identity(root)
    report = summary(collect(root))
    require(identity(root)==meta,'Changed source during calculation')
    store(root/trial.OUT/'summary.json',packed(dict(method=meta,summary=report)))
    print('L19 · summarized all original assignments and paired changes by volunteer')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    run(cli.parse_args().root)
