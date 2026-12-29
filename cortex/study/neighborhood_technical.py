"""WHV-L13. Compare both all-source fits on repeat acquisitions. No diagnoses used."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from cortex.study import (center_experiments as ex, center_capture as store,
                          center_replay_check as second, center_technical as original,
                          reference_fields as volunteers, local_technical as earlier,
                          neighborhood_lock as lock, neighborhood_report as report,
                          neighborhood_audit as audit)
from cortex.study.cache import private
from cortex.study.overlap import read
from cortex.study.prepare import digest, require


METHODS=lock.ARMS
CONTRASTS=report.FOCUS
EXPOSURES=('across',*original.CONDITIONS[1:])


def signature(root,study):
    files=root/lock.vtrain.FOLDER/'results'
    check=files/(study+'-recheck.json')
    review=read(check)
    require(review['code']==digest(Path(second.__file__)) and review['method']==study
            and review['summary']==digest(files/(study+'.json'))
            and review['records']==digest(files/(study+'-records.json')),
            'Earlier technical report not verified')
    out=root/report.FOLDER
    proof=read(out/'recheck.json')
    require(proof['input']==digest(out/'summary.json') and proof['verifier']==digest(Path(audit.__file__))
            and report.version(root)==read(out/'summary.json')['method'], 'Missing development check')
    return dict(study=study,parent=digest(check),clinical=digest(out/'recheck.json'),
                technical=original.track(root,study),software=digest(Path(__file__)),
                functions={m.__name__:digest(Path(m.__file__)) for m in
                           (report,audit,second,earlier,lock,volunteers)})


def controls(x,j):
    """Recalculate tissue fractions on the complete tensor, before the 2 by 2 by 2 mean."""
    require(x.shape==(10,64,64,64) and x.dtype==np.float32, 'Wrong final grid')
    q=x[1:].sum((1,2,3),dtype='d')
    require(np.isfinite(q).all() and q[0]>0 and np.min(q)>=0, 'Missing tissue denominator')
    fractions=q[1:]/q[0]
    offset=float(lock.inputs.offset(j,[fractions])[0])
    # This separate evaluation uses channel totals rather than shape_terms.
    z=np.array([-q[4]/q[0],-q[6]/q[0],-q[1]/q[0],q[3]/q[0],q[5]/max(q[4]+q[5],1.e-6*q[0])])
    terms=np.tanh((z-np.asarray(j['mean']))/(2*np.asarray(j['spread'])))*2
    manual=sum(a*b for a,b in zip(terms,j['coef'][:-1],strict=True))+j['coef'][-1]
    audit.close(offset,manual)
    g=lock.nets.integrate(x,fractions)
    require(np.array_equal(g,audit.eight(x)), 'Independent technical integration changed')
    return g,offset


@torch.no_grad()
def scoring(x,j,nets,heads,expected,rules):
    require(expected==heads.score(x), 'Changed original E score')
    g,z=controls(x,j)
    scores=dict(E=expected,J=earlier.decision(z,rules['J']))
    p=lock.weight(g)
    empty=lock.nets.pools(g)[1]
    errors={}
    for k in lock.nets.ARMS:
        a=lock.array(g,k)
        delta=lock.corrections(nets[k],a,p)
        checked=audit.inputs(g,k)
        values=[audit.direct(checked,m.state_dict())[0] for m in nets[k]]
        audit.close(delta,values,audit.TOL)
        errors[k]=float(np.max(np.abs(np.subtract(delta,values))))
        scores[k]=earlier.decision(lock.combine(z,delta),rules[k])
    return scores,dict(errors=errors,empty=empty)


def evaluate_inputs(root,mode,rows,repeat):
    folder,previous=lock.destinations(root,repeat)
    selection,proof,_,_,_=lock.verify(root,repeat)
    rules=selection['calibrations']['7']['models']
    base,eproof,_,_=lock.base.verify(root,previous)
    for kind in ('E','J'):
        require(rules[kind]==base['calibrations']['7']['models'][kind], 'Changed reference rule')
    e=ex.models(previous,eproof,base['calibrations'],7,['E'])['E']
    j=read(previous/'controls.json')['7']['J']['model']
    final={k:lock.members(folder,proof,7,k) for k in lock.nets.ARMS}
    records,details=[],[]
    source=volunteers.harmony(root) if mode=='harmony' else volunteers.motion(root)
    for i,(r,(person,condition,x,_,_)) in enumerate(zip(rows,source,strict=True)):
        require((r['person'],r['condition'])==(person,condition) and
                (x is not None)==('scores' in r), 'Different technical acquisitions')
        if x is None:
            records.append(r)
            details.append(None)
        else:
            scores,info=scoring(x,j,final,e,r['scores']['E'],rules)
            records.append(dict(r,scores=scores))
            details.append(info)
        if (i+1)%30==0:
            print('L13 · technical replay',mode,'run',int(repeat)+1,i+1,'of',len(rows),flush=True)
    return records,rules,details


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
                    r['models']['E']==reference['conditions'][k]['analysis']['models']['E'],
                    'Missing method or changed comparator')
    return dict(**summary,conditions=conditions)


def validate(rows,study,summary,rules):
    """Recover pairs and absolute and normalized drift from individual acquisitions."""
    verified={}
    for a,b in CONTRASTS:
        view=adapt(rows,a,b)
        reference={k:v for k,v in summary.items() if k!='conditions'}
        reference['conditions']={}
        for name,data in summary['conditions'].items():
            base={k:v for k,v in data.items() if k not in ('models','contrasts')}
            pair=None
            if data['models']:
                pair=dict(models=dict(V=data['models'][a],E=data['models'][b]),
                          contrasts={'V-E':data['contrasts'][a+'-'+b]})
            reference['conditions'][name]=dict(**base,analysis=pair)
        checks=second.technical(view,reference,study,dict(V=rules[a],E=rules[b]),summary['reps'])
        verified[a+'-'+b]=checks
    return verified


def replay(root,study):
    torch.set_num_threads(2)
    stamp=signature(root,study)
    path=root/report.FOLDER/'technical'
    require(not path.is_symlink(),'Unexpected analysis folder')
    private(path)
    rows,links,reference=earlier.read_prior(root,study)
    reports={}
    for key in ('first','second'):
        trial,rules,details=evaluate_inputs(root,study,rows,key=='second')
        summary=summarize(trial,study,links,reference,original.stat.REPS)
        verified=validate(trial,study,summary,rules)
        good=[r for r in details if r is not None]
        require(len(good)==summary['scored'] and good,'Missing technical acquisition check')
        receipt=path/(study+'-'+key+'.json')
        store.store(receipt,dict(rows=trial,verification=details))
        reports[key]=dict(results=summary,verified=verified,input=digest(receipt),
            empty=np.sum([r['empty'] for r in good],axis=0).tolist(),
            errors={k:max(d['errors'][k] for d in good) for k in lock.nets.ARMS})
        print('L13 · verified paired estimates for',key,study,flush=True)
    require(stamp==signature(root,study),'Technical input changed')
    store.store(path/(study+'.json'),dict(method=stamp,**reports))


def decision(criteria,results):
    require(not criteria['external_validation'] and not criteria['replace_application'] and
            criteria['technical_comparison_required'], 'Incorrect development claims')
    passed={}
    for key in ('first','second'):
        checks={}
        for trial,conditions in (('harmony',('across',)), ('motion',EXPOSURES[1:])):
            entries=results[trial][key]['results']['conditions']
            for c in conditions:
                report_=entries[c]
                delta=report_['contrasts'].get('Near-J',{}).get('relative',{}).get('estimate')
                checks[c]=delta is not None and delta<=0
        require(tuple(checks)==EXPOSURES,'Wrong tests for technical stability')
        passed[key]=checks
    stable=all(all(v.values()) for v in passed.values())
    return dict(drift=passed,stable=stable,ranking_and_support=criteria['ranking_and_support'],
                further_comparison=stable and criteria['ranking_and_support'],
                external_validation=False,replace_application=False)


def combine(root):
    torch.set_num_threads(2)
    folder=root/report.FOLDER
    out=folder/'technical'
    preliminary=read(folder/'summary.json')
    audit.gates(preliminary)
    records={}
    for study in ('harmony','motion'):
        item=records[study]=read(out/(study+'.json'))
        require(signature(root,study)==item['method'],'Source changed after technical evaluation')
        _,links,base=earlier.read_prior(root,study)
        for key in ('first','second'):
            receipt=out/(study+'-'+key+'.json')
            require(digest(receipt)==item[key]['input'],'Technical input changed')
            source=read(receipt)
            rows=source['rows']
            folder=lock.destinations(root,key=='second')[0]
            require(digest(folder/'lock.json')==preliminary['method']['lock'][int(key=='second')],
                    'Different all-source rule')
            rules=read(folder/'lock.json')['calibrations']['7']['models']
            expected=summarize(rows,study,links,base,original.stat.REPS)
            require(item[key]['results']==expected and
                    item[key]['verified']==validate(rows,study,expected,rules),'Paired summary changed')
            checked=source['verification']
            good=[a for a in checked if a is not None]
            require(all(('scores' in row)==(d is not None) for row,d in zip(rows,checked,strict=True))
                    and item[key]['empty']==np.sum([r['empty'] for r in good],axis=0).tolist()
                    and all(item[key]['errors'][k]==max(d['errors'][k] for d in good)<=audit.TOL
                            for k in lock.nets.ARMS), 'Altered technical verification')
    result=decision(preliminary['criteria'],records)
    store.store(out/'decision.json',dict(technical={s:digest(out/(s+'.json')) for s in records},
                earlier=digest(folder/'summary.json'),method=digest(Path(__file__)),**result))
    print('L13 · verified both development and technical comparisons.')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('study',choices=(*original.SOURCES,'combine'))
    args=cli.parse_args()
    if args.study=='combine':
        combine(args.root)
    else:
        replay(args.root,args.study)
