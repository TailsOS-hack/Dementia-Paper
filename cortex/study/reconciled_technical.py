"""WHV-L17. Paired scanner and motion checks for revised 3D models."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from cortex.study import (center_explain as explain, center_replay_check as check,
                          center_technical as paired, group_technical as old,
                          local_technical as prior, reference_fields as volunteers,
                          reconciled_audit as audit, reconciled_lock as seal,
                          reconciled_report as report)
from cortex.study.brainlat_release import packed, store
from cortex.study.cache import private
from cortex.study.overlap import read
from cortex.study.prepare import digest, require


ARMS = ('E','V','AdaptiveE','AdaptiveV')
RUNS = ('first','repeat')
OUT = report.OUT+'/technical'


def identity(root, mode):
    base = root/old.report.OUT/'technical'
    doc = read(base/(mode+'.json'))
    require(doc['method'] == old.signature(root,mode) and all(
            doc[k]['receipt'] == digest(base/(mode+'-'+k+'.json')) for k in RUNS),
            'Unverified original technical comparison')
    return dict(mode=mode, source=digest(base/(mode+'.json')), integrity=audit.validated(root),
                earlier=doc['method'], study=seal.identity(root), code=digest(Path(__file__)),
                modules={m.__name__:digest(Path(m.__file__)) for m in
                         (paired, check, prior, old, volunteers, explain, seal, audit)})


def same(a, b):
    require({k:v for k,v in a.items() if k!='scores'} == {k:v for k,v in b.items() if k!='scores'} and
            ('scores' in a) == ('scores' in b), 'Changed technical input')
    if 'scores' in a:
        require(set(a['scores']) == set(b['scores']) == set(ARMS), 'Incomplete technical scores')


def paired_rows(before, after, left, right):
    """Use the paired evaluator's slots in direction right minus left."""
    require(left in ARMS and right in ARMS, 'Unknown model')
    outcome = []
    for a,b in zip(before,after,strict=True):
        same(a,b)
        if 'scores' in a:
            outcome.append(dict(a,scores={'E':a['scores'][left], 'V':b['scores'][right]}))
        else:
            outcome.append(a)
    return outcome


def comparisons(before, after, old_rules, new_rules, study, links, original, reps=10_000):
    results = {}
    jobs = [(k,k,k,before,old_rules) for k in ARMS]
    jobs += [('within'+k,k,'Adaptive'+k,after,new_rules) for k in ('E','V')]
    for name, a, b, first, rules in jobs:
        records = paired_rows(first,after,a,b)
        summary = paired.evaluate(records,study,links,reps)
        require(all(summary[k] == original[k] for k in ('reps','acquired','failed','scored','replays'))
                and set(summary['conditions']) == set(original['conditions']),
                'Technical sample changed')
        for g, cell in summary['conditions'].items():
            source = original['conditions'][g]
            require({k:v for k,v in cell.items() if k != 'analysis'} ==
                    {k:v for k,v in source.items() if k != 'analysis'} and
                    (cell['analysis'] is None) == (source['analysis'] is None),
                    'Different acquisition pairing')
            if name in ('E','V') and cell['analysis'] is not None:
                require(cell['analysis']['models']['E'] == source['analysis']['models'][a],
                        'Original results did not reproduce')
        verify = check.technical(records,summary,study,{'E':rules[a],'V':new_rules[b]},reps)
        results[name] = dict(summary=summary,checks=verify)
    return results


def load_prior(root, study, run, original):
    data = root/old.report.OUT/'technical'
    doc = read(data/(study+'-'+run+'.json'))
    require(doc['method'] == old.signature(root,study),'Earlier technical method drift')
    for new, a in zip(doc['rows'],original,strict=True):
        clean = dict(new,scores={k:new['scores'][k] for k in ('E','V')}) if 'scores' in new else new
        require(clean == a, 'Original volunteers changed')
    policy = old.lock.verify(root,run=='repeat')[2]['7']['models']
    return doc['rows'], policy


def replay(root, study, before, rows, proof, rules, repeat):
    directory = seal.fit.folder(root,repeat)
    models = seal.predictors(directory,rows,proof,7,ARMS)
    heads = {k:explain.Predictor(models[k], k[-1],rules[k]) for k in ARMS}
    source = volunteers.harmony(root) if study == 'harmony' else volunteers.motion(root)
    updated = []
    for i,(obs,(person, condition, tensor, _, _)) in enumerate(zip(before,source,strict=True),1):
        require((person,condition) == (obs['person'],obs['condition']) and
                ('scores' in obs) == (tensor is not None), 'Changed scan support')
        revised = obs if tensor is None else dict(obs,scores={k:h.score(tensor) for k,h in heads.items()})
        same(obs,revised)
        updated.append(revised)
        if i%30 == 0:
            print('L17 ·',study,1+int(repeat),i,'of',len(before),flush=True)
    return updated


def run(root, study):
    stamp = identity(root,study)
    d = root/OUT
    require(not d.is_symlink(),'Linked technical checks')
    private(d)
    original, links, reference = prior.read_prior(root,study)
    rows, _, calibration, proofs = seal.verify(root)
    new_rules = calibration['7']['models']
    results = []
    for i,label in enumerate(RUNS):
        before, old_rules = load_prior(root,study,label,original)
        after = replay(root,study,before,rows,proofs[i],new_rules,bool(i))
        scores = comparisons(before,after,old_rules,new_rules,study,links,reference)
        f = d/(study+'-'+label+'.json')
        store(f,packed(dict(method=stamp,rows=after)))
        results.append(dict(records=digest(f), results=scores))
    require(results[0] == results[1] and identity(root,study) == stamp,
            'Technical results did not repeat')
    store(d/(study+'.json'),packed(dict(method=stamp,**results[0])))
    print('Verified both revised executions for',study)


def combine(root):
    d = root/OUT
    _,_,calibration,_ = seal.verify(root)
    rules = calibration['7']['models']
    refs = {}
    paired_results = {}
    for mode in ('harmony','motion'):
        doc = read(d/(mode+'.json'))
        require(doc['method'] == identity(root,mode),'Changed technical method')
        original, links, reference = prior.read_prior(root,mode)
        paired_results[mode] = {}
        for label in RUNS:
            f = d/(mode+'-'+label+'.json')
            require(digest(f) == doc['records'] and read(f)['method'] == doc['method'],
                    'Incorrect technical inputs')
            before, previous = load_prior(root,mode,label,original)
            observed = comparisons(before,read(f)['rows'],previous,rules,mode,links,reference)
            require(doc['results'] == observed, 'Paired audit failed')
            paired_results[mode][label] = dict(results={k:observed['within'+k]['summary']
                                                       for k in ('E','V')})
        refs[mode] = digest(d/(mode+'.json'))
    dev = read(root/report.OUT/'summary.json')['updated']
    criteria = report.adaptive.criteria(dev)
    decision = old.recommendation({label:dict(criteria=criteria) for label in RUNS}, paired_results)
    store(d/'recheck.json',packed(dict(method=digest(Path(__file__)), studies=refs,
          report=audit.validated(root), criteria=criteria, decision=decision)))
    print('Rechecked acquisition comparisons. No model promotion.')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('mode',choices=('harmony','motion','combine'))
    args = cli.parse_args()
    torch.set_num_threads(2)
    if args.mode == 'combine':
        combine(args.root)
    else:
        run(args.root,args.mode)
