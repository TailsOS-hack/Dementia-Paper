"""Complete arithmetic and file-linkage rehearsal on artificial research tables.

Run from the repository with PYTHONPATH=. Set the ordinary study environment.
This procedure never receives an existing study path.
"""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import contextlib
import os

import numpy as np

from test_technical_recheck import age_fixture, put, challenge
from cortex.study import technical_recheck as review, norm_stats, transfer_report


def lock(root,k,record):
    h=put(root/k/'lock.json',record)
    (root/k/'lock.sha256').write_text(h)
    if k!='run':
        (root/(k+'-selection.sha256')).write_text(h)
    return h


def runtime(root,name,path):
    d=root/'runtime-equivalence'
    h=put(d/'verification.json',dict(name='artificial'))
    (root/'runtime-verified.sha256').write_text(h)
    s=put(d/name/'method.json',dict(stage=name,method=review.digest(review.HERE/'runtime_controls.py'),proof=h))
    trial=put(d/name/'checks/128x160x160.json',dict(observed='fake',reference='fake'))
    put(d/name/'complete.json',dict(method=s,output=review.digest(path),checks={'128x160x160':trial}))


def support(items):
    ok=[q for q in items if q['accepted']]
    return dict(acquired=len(items),scored=len(ok),
                planes=dict(acquired=111*len(ok),brain=87*len(ok),covered=87*len(ok)),
                max_error=0.,mass_error=0.)


def shifted(x,origin,j,ok):
    data=dict(row=j,origin=origin,accepted=ok)
    if ok:
        data.update(scores=x,original_error=0.,mass_error=0.,coverage=dict(brain=87,covered=87,acquired=111))
    return data


def clinical(root,roles,g,t):
    rng=np.random.default_rng(10511)
    meta=[]
    base={}
    age={}
    clean={}
    assessment=[]
    stress=[]
    methods=review.AGE+review.FROZEN[1:]
    for label,n,pos in [('train',32,21),('val',11,7)]:
        y=np.array([int(i<pos) for i in range(n)])
        age[label]=dict(people=[],thresholds={k:[.5]*n for k in review.AGE})
        base[label]=dict(people=[],thresholds={k:[.5]*n for k in 'EF'})
        clean[label]=[]
        patients=[]
        for i in range(n):
            j=len(meta)
            role=roles[i] if label=='train' else -1
            meta.append(dict(y=int(y[i]),split=label))
            first=dict(i=j,role=role)
            second=dict(i=j,role=role)
            test=dict(i=j,role=role)
            for condition in review.paired.LEVELS:
                scores={k:float(rng.uniform()) for k in methods}
                first[condition]={k:scores[k] for k in 'EF'}
                second[condition]={k:scores[k] for k in review.AGE}
                test[condition]={k:scores[k] for k in review.FROZEN}
                if condition=='clean':
                    clean[label].append(dict(i=j,role=role,scores={k:scores[k] for k in review.FROZEN[1:]},
                                             thresholds={k:.5 for k in review.FROZEN[1:]}))
                    continue
                item=dict(i=j,view=condition,source=str(j),accepted=True)
                assessment.append(item)
                origin=dict(verified=item,i=j,role=role,E=scores['E'],source=str(j),
                            condition=condition,accepted=True)
                stress.append(shifted(test[condition],origin,len(stress),True))
            patients.append(test)
            age[label]['people'].append(second)
            base[label]['people'].append(first)
        name='internal' if label=='train' else 'historical_validation'
        g['summary'][name]=norm_stats.clinical(y,age[label]['people'],age[label]['thresholds'])
        t['summary'][label]=norm_stats.clinical(y,patients,{k:[.5]*n for k in review.FROZEN},
            contrasts=[tuple(key.split('_')) for key in review.PAIRS['transfer']])
    put(root/'tensors/index.json',dict(participants=meta))
    put(root/'p2/results/records.json',base)
    source=put(root/'p2/assessment/index.json',dict(rows=assessment))
    records=put(root/'g1/results/clinical-records.json',age)
    g['clinical']=put(root/'g1/results/clinical.json',
                       dict(summary=deepcopy(g['summary']),selection=g['selection'],records=records,assessment=source))
    raw=put(root/'transfer/results/clean-records.json',clean)
    t['clean']=put(root/'transfer/results/clean.json',dict(lock=t['lock'],records=raw))
    t['challenges']['stress']=challenge(root,'stress',stress)
    t['summary']['support']['stress']=support(stress)
    runtime(root,'stress',root/'transfer/stress/index.json')


def replay(root,name,hashes,transfer):
    a=root/'age-replay'/name
    key='f'*64
    p=a/'fields'/(key+'.json')
    p.parent.mkdir(parents=True)
    p.with_suffix('.npy').write_bytes(b'test')
    h=put(p,dict(input=key,labels=review.digest(p.with_suffix('.npy')),rejection=None))
    dest=a/'manifest.json'
    seal=put(dest,dict(original=hashes,spec=dict(cohort=name),fields={key:h}))
    put(a/'manifest-proof.json',dict(digest=seal))
    put(a/'checks'/p.name,dict(mode='recomputed',key=key,receipt=h))
    put(a/'replay.json',dict(link=seal,eligible=len(hashes),challenge=transfer,
                              counts=dict(recomputed=1,reused=0,failed=0)))
    runtime(root,name,dest)


def age(root,g,t):
    info=dict(method=dict(inventory={}),part={})
    ledger={}
    a={}
    b={}
    for j,(name,n) in enumerate([('temple',114),('hongkong',50)]):
        standard,frozen=age_fixture(n,seed=61536+j)
        inventory=[]
        sources=[]
        tests=[]
        records=[]
        for i,(record,item) in enumerate(zip(standard,frozen,strict=True)):
            ok=record['accepted']
            years=float(48+i%19 if name=='hongkong' or i<53 else 18+i%22)
            h=f'{j}-{i}'
            src=dict(digest=h,planes=111)
            sources.append(src)
            inventory.append(dict(participant=str(i),digest=h,age=years))
            record.update(age=years,parity=0.,source=h,lock=g['selection'],cohort=name)
            origin=dict(accepted=ok,source=h,condition=name,age=years,i=i,role=-1,verified=src,
                        E=item.get('scores',{}).get('E'))
            tests.append(shifted(item.get('scores'),origin,i,ok))
            records.append(put(root/'g1'/name/f'{i:03}.json',record))
        ledger[name]=records
        info['method']['inventory'][name]=put(root/'norm'/name/'inventory.json',dict(scans=inventory))
        info['part'][name]=sources
        t['challenges'][name]=challenge(root,name,tests)
        t['summary']['support'][name]=support(tests)
        replay(root,name,records,t['challenges'][name])
        a[name]=norm_stats.technical(standard,{k:.5 for k in review.AGE},seed=416702+j)
        b[name]=transfer_report.technical(tests,{k:.5 for k in review.FROZEN})
        if not j:
            a['primary']=norm_stats.technical(standard[:53],{k:.5 for k in review.AGE})
            b['older']=transfer_report.technical(tests[:53],{k:.5 for k in review.FROZEN})
    put(root/'norm/audit.json',info)
    g['technical']=put(root/'g1/results/technical.json',dict(selection=g['selection'],records=ledger,summary=a))
    g['summary'].update(transfer=a,decision=norm_stats.advance(g['summary']['internal'],a['primary']))
    t['summary'].update(technical=b,decision=transfer_report.decision(t['summary']['train'],b['older']))


def rehearse(root):
    roles=[i%4 for i in range(32)]
    cal=dict(threshold=.5)
    lock(root,'run',dict(candidate='E',arms=dict(E=dict(calibration=cal))))
    lock(root,'p2',dict(roles=roles,models=dict(F=dict(refit=cal))))
    one=lock(root,'g1',dict(roles=roles,models={k:dict(refit=cal) for k in 'GH'}))
    two=lock(root,'transfer',dict(roles=roles,models={k:dict(final=cal,nested=dict(folds={
        str(i):dict(calibration=cal) for i in range(4)})) for k in review.FROZEN[1:]}))
    g=dict(selection=one,summary={})
    t=dict(lock=two,method=review.digest(review.HERE/'transfer_report.py'),
           summary=dict(support={}),challenges={})
    clinical(root,roles,g,t)
    age(root,g,t)
    put(root/'g1/results/summary.json',g)
    put(root/'transfer/results/summary.json',t)
    for stage in ['g1','transfer']:
        review.run(root,stage)
    # Swapping an output in the age analysis must prevent a later verification.
    path=root/'g1/temple/023.json'
    path.write_bytes((root/'g1/temple/024.json').read_bytes())
    with contextlib.suppress(ValueError):
        review.run(root,'g1')
        raise RuntimeError('Changed input was accepted')
    print('Two artificial studies reproduced and the deliberately changed source was rejected.')


if __name__=='__main__':
    os.umask(0o077)
    with TemporaryDirectory() as folder:
        rehearse(Path(folder))
