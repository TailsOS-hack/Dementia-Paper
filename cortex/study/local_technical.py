"""WHV-L3 reproducibility on the volunteer repeats, with no clinical labels."""
from __future__ import annotations
import argparse
from pathlib import Path

import numpy as np
import torch

from cortex.study import (center_technical as original,local_training as job,local_report as report,
                          center_experiments as ex,reference_fields as volunteers)
from cortex.study.cache import private
from cortex.study.overlap import read
from cortex.study.prepare import digest,require


METHODS=(*job.head.METHODS,'J','V')
CONTRASTS=(('Pair','J'),('Pair','V'),('Pair','Signal'),('Signal','Shape'),
           ('Shape','Grid'),('Grid','J'))


def decision(logit,cut):
    p=job.base.probability([float(logit)],cut)
    require(np.isfinite(logit) and ((cut['slope'] is None and cut['threshold'] is None and np.isnan(p))
            or (np.isfinite(p) and 0.<=p<=1.)),'Incorrect technical decision')
    return dict(raw=float(logit),p=float(p) if np.isfinite(p) else None,
                call=None if cut['threshold'] is None else bool(p>=cut['threshold']))


def read_prior(root,study):
    directory=root/job.train.FOLDER/'results'
    rows=read(directory/(study+'-records.json'))
    analysis=read(directory/(study+'.json'))
    require(analysis['method']==original.track(root,study) and
            analysis['records']==ex.canonical(rows) and analysis['reps']==original.stat.REPS,
            'Unexpected source workflow or acquisition subset')
    links=None
    if study=='harmony':
        roster=read(root/'harmony-tensors/index.json')['scans']
        first,same=original.harmony_evaluate.groups(roster)
        people={}
        for item,r in zip(roster,rows,strict=True):
            num=people.setdefault(item['participant'],len(people))
            require((num,item['run'],item['scanner'])==(r['person'],r['run'],r['scanner']),
                    'Wrong technical analysis order')
        links=dict(across={people[k]:v for k,v in first.items()},
                   within={people[k]:v for k,v in same.items()})
    expected=original.evaluate(rows,study,links)
    require(all(analysis[k]==v for k,v in expected.items()),'Earlier technical comparison changed')
    return rows,links,expected


def additional(root,study,rows,profiles):
    path=root/job.train.FOLDER
    base,proof,_,_=job.base.verify(root,path)
    key=str(job.groups.ALL)
    rules=base['calibrations'][key]['models']
    control=read(path/'controls.json')[key]['J']
    require(control['mask']==job.groups.ALL and control['kind']=='J','Not the full L1 comparator')
    net=ex.models(path,proof,base['calibrations'],job.groups.ALL,['V'])['V']
    source=volunteers.harmony(root) if study=='harmony' else volunteers.motion(root)
    more=[]
    for i,(row,(person,condition,x,_,_)) in enumerate(zip(rows,source,strict=True)):
        require((row['person'],row['condition'])==(person,condition) and
                (x is not None)==('scores' in row),'Different technical denominator')
        if x is None:
            more.append(row)
            continue
        require(x.shape==(10,64,64,64) and x.dtype==np.float32 and
                row['scores']['V']==net.score(x),'L1 prediction is not reproduced')
        values=job.fields.profile(x)
        original_j=job.groups.logits(values[None,:5],control['model'])[0]
        scores=dict(V=row['scores']['V'],J=decision(original_j,rules['J']))
        raw=job.head.predict(values[None,:],profiles['models'][key])
        for k,logit in raw.items():
            scores[k]=decision(logit[0],profiles['calibrations'][key]['models'][k])
        more.append({**row,'scores':scores})
        if (i+1)%30==0:
            print('L3 ·',study,i+1,'of',len(rows),'records checked',flush=True)
    return more


def adapt(rows,a,b):
    """The original paired evaluator subtracts the first slot E from the second V."""
    require(tuple(original.KINDS)==('E','V') and a!=b and {a,b}<=set(METHODS),
            'Incorrect technical pair')
    result=[]
    for r in rows:
        if 'scores' not in r:
            result.append(r)
        else:
            require(set(r['scores'])==set(METHODS),'Unmatched technical methods')
            result.append({**r,'scores':{'V':r['scores'][a],'E':r['scores'][b]}})
    return result


def summarize(rows,study,links,reference,reps):
    conditions={}
    fields=('acquired','scored','failed','replays','reps')
    summary={k:reference[k] for k in fields}
    for a,b in CONTRASTS:
        paired=original.evaluate(adapt(rows,a,b),study,links,reps)
        require(all(paired[k]==summary[k] for k in fields),'Denominator changed under pairing')
        for condition,r in paired['conditions'].items():
            base=reference['conditions'][condition]
            values={k:v for k,v in r.items() if k!='analysis'}
            require(values=={k:v for k,v in base.items() if k!='analysis'},'Changed technical pairs')
            result=conditions.setdefault(condition,dict(**values,models={},contrasts={}))
            v=r['analysis']
            if v is None:
                require(base['analysis'] is None,'Unexpected missing summary')
                continue
            for name,slot in ((a,'V'),(b,'E')):
                record=v['models'][slot]
                require(result['models'].setdefault(name,record)==record,'Changed score summary')
            result['contrasts'][a+'-'+b]=v['contrasts']['V-E']
    for k,r in conditions.items():
        if r['models']:
            require(set(r['models'])==set(METHODS) and
                    r['models']['V']==reference['conditions'][k]['analysis']['models']['V'],
                    'Missing method or changed comparator')
    return dict(**summary,conditions=conditions)


def signature(root,study):
    prior=root/job.train.FOLDER/'results'
    current=root/job.FOLDER
    return dict(experiment='WHV-L3',clinical=digest(current/'results'/'clinical.json'),
                comparison=digest(prior/(study+'.json')),fitted=digest(current/'lock.json'),
                code=digest(Path(__file__)),technical=original.track(root,study),
                method=digest(Path(report.__file__)),calculator=digest(Path(original.__file__)))


def run(root,study):
    torch.set_num_threads(2)
    stamp=signature(root,study)
    models=job.check(root)
    rows,links,reference=read_prior(root,study)
    tested=additional(root,study,rows,models)
    summary=summarize(tested,study,links,reference,original.stat.REPS)
    require(signature(root,study)==stamp and models==job.check(root),'Technical inputs changed')
    out=root/job.FOLDER/'results'
    private(out)
    job.cache.store(out/(study+'-records.json'),tested)
    job.cache.store(out/(study+'.json'),dict(method=stamp,records=ex.canonical(tested),**summary))
    print('WHV-L3 ·',study,summary['scored'],'of',summary['acquired'],'rechecked with V.')


def priority(clinical,scanner,motion):
    def passes(result,k):
        r=result['conditions'][k]
        if not r['models']:
            return False
        value=r['contrasts']['Pair-J']['relative']
        return value['estimate'] is not None and value['estimate']<=0.
    health={k:clinical['criteria'][k] for k in ('above_J','above_V','coverage','varied')}
    health.update(scanner=passes(scanner,'across'),motion=passes(motion,original.CONDITIONS[2]))
    return dict(criteria=health,priority=all(health.values()),
                class_targets=clinical['criteria']['class_goals'],external_validation=False)


def combine(root):
    job.check(root)
    out=root/job.FOLDER/'results'
    d=read(out/'clinical.json')
    require(d['method']==report.version(root) and d['criteria']==report.criteria(d['results']),
            'Clinical results changed')
    results={}
    for k in original.SOURCES:
        record=results[k]=read(out/(k+'.json'))
        scores=read(out/(k+'-records.json'))
        require(record['method']==signature(root,k) and record['records']==ex.canonical(scores),
                'Different technical evidence')
        _,links,reference=read_prior(root,k)
        fresh=summarize(scores,k,links,reference,original.stat.REPS)
        require(all(record[a]==v for a,v in fresh.items()),'Technical estimate changed')
    document=priority(d,results['harmony'],results['motion'])
    job.cache.store(out/'decision.json',dict(inputs={k:digest(out/(k+'.json'))
                  for k in ('clinical',*original.SOURCES)},**document))
    print('Checked all prespecified WHV-L3 conditions.')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('study',choices=(*original.SOURCES,'combine'))
    args=cli.parse_args()
    if args.study=='combine':
        combine(args.root)
    else:
        run(args.root,args.study)
