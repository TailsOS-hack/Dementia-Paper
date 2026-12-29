"""WHV-L1. Besga synthetic degradation and independent descriptive MCI replay.

The Besga arm uses fits trained and calibrated on the two BrainLat groups only.
The MCI arm uses the final three-group fits and never accepts binary outcomes.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from cortex import inference
from cortex.study import (attribution as xi,center_experiments as exp,center_explain as probe,
                          center_lock as lock,center_train as train,center_sampling as scheme,
                          center_statistics as metric,center_networks as nets,
                          fit,mci,paired_views as views,statistics)
from cortex.study.cache import private
from cortex.study.overlap import read
from cortex.study.prepare import digest,require


CLASSES=nets.ARMS
CONDITIONS=('original',*views.TEST)


def tensor(path,proof):
    require(not path.is_symlink() and path.stat().st_size<32_000_000 and digest(path)==proof,
            'Changed supporting volume')
    with np.load(path,allow_pickle=False) as archive:
        x=archive['x']
    require(x.shape==(10,64,64,64) and x.dtype==np.float32 and np.isfinite(x).all()
            and x[1].sum()>0,'Invalid auxiliary input')
    return x


def stress_inputs(root,records):
    folder=root/'p2'
    directory=folder/'assessment'
    data=read(directory/'index.json')
    require(read(directory/'method.json')==data['method']==views.method(root,folder,'assessment') and
            digest(directory/'index.json')==read(folder/'results/summary.json')['assessment'],
            'Changed set of P2 perturbations')
    roster=fit.manifest(root/'tensors')
    subset=[r for r in records if r['origin']['center']=='Besga']
    known={i for i,row in enumerate(roster) if row['split']=='train'}
    require(len(subset)==len(known)==32 and {r['origin']['index'] for r in subset}==known,
            'Development participants changed')
    lookup={(r['i'],r['view']):r for r in data['rows'] if r['i'] in known}
    require(len(lookup)==96 and set(lookup)=={(i,k) for i in known for k in views.TEST},
            'Wrong number of linked views')
    for r in subset:
        i=r['origin']['index']
        require(r['accepted'] and i in known and r['origin']['digest']==roster[i]['tensor']
                and r['origin']['y']==roster[i]['y'],'Changed original examination')
        result={'original':train.tensor(root,r)}
        for k in views.TEST:
            record=lookup[i,k]
            path=directory/f'{k}-{i:03}.npz'
            require(record==read(path.with_suffix('.json')) and record['source']==roster[i]['cache'],
                    'Unlinked synthetic image')
            result[k]=tensor(path,record['archive']) if record['accepted'] else None
        yield r,result


def score_views(heads,raw,clinical_inputs):
    output=[]
    for r,images in clinical_inputs:
        require(r['origin']['center']=='Besga' and set(images)==set(CONDITIONS)
                and images['original'] is not None,'Original training cohort required')
        mask=exp.mask_for('Besga')
        record=dict(i=r['i'],y=r['origin']['y'],scores={})
        for k,x in images.items():
            record['scores'][k]={}
            if x is None:
                continue
            for arm in CLASSES:
                expected=raw[r['i']][str(mask)][arm] if k=='original' else None
                record['scores'][k][arm]=heads[arm].score(x,expected)
        output.append(record)
    return output


def changes(original,other):
    def series(field,mode):
        return exp.difference([None if b is None else b[field] for b in other],
                              [None if a is None else a[field] for a in original],mode)
    return dict(drift=series('p','absolute'),raw_drift=series('raw','absolute'),
                signed=series('p','signed'),flip=series('call','flip'))


def linked_mean(values):
    """Complete views only. No averaging over a person-specific subset."""
    return [None if None in v else float(np.mean(v)) for v in zip(*values,strict=True)]


def stress_summary(rows,cuts,reps=metric.REPS):
    require(len(rows)==len({r['i'] for r in rows}) and
            all(set(r['scores'])==set(CONDITIONS) and
                all(set(items) in (set(CLASSES),set()) for items in r['scores'].values())
                and set(r['scores']['original'])==set(CLASSES) for r in rows),
            'Unequal stress records')
    y=statistics.labels([r['y'] for r in rows])
    w=metric.counts(y,81432,reps)
    all_results={}
    by_arm={}
    for arm in CLASSES:
        arms={k:[r['scores'][k].get(arm) for r in rows] for k in CONDITIONS}
        recorded={}
        effects={}
        clinical={}
        for key,items in arms.items():
            def vector(field):
                return np.array([a[field] if a is not None else None for a in items],float)
            raw,p=vector('raw'),vector('p')
            v=dict(raw=raw,p=p,threshold=cuts[arm]['threshold'],balanced=cuts[arm]['balanced'])
            m={}
            for name in metric.CUTOFFS:
                measures,d=metric.measures(y,v,w,name)
                if name=='threshold':
                    clinical[key]=measures['balanced_accuracy']
                m[name]=d
            ok=np.isfinite(raw)
            m.update(available=int(ok.sum()),missing=int(len(y)-ok.sum()),
                     auroc=statistics.auc(y[ok],raw[ok]),scores=metric.score_details(y,v))
            if key!='original':
                effect=changes(arms['original'],items)
                effects[key]=effect
                m.update(change={field:exp.describe(vals,w) for field,vals in effect.items()})
                m['change']['flip'].update(changed=sum(v for v in effect['flip'] if v is not None))
            recorded[key]=m
        averaged={field:linked_mean([e[field] for e in effects.values()])
                  for field in ('drift','raw_drift','signed','flip')}
        stressed=np.mean([clinical[k] for k in views.TEST],axis=0)
        details={k:exp.describe(v,w) for k,v in averaged.items()}
        details.update(balance=metric.summary(stressed),
                       difference=metric.summary(stressed-clinical['original']))
        all_results[arm]=dict(conditions=recorded,mean=details)
        by_arm[arm]=dict(**{k:exp.estimate(v,w)[0] for k,v in averaged.items()},
                         stressed=stressed,clean=clinical['original'])
    paired=metric.summarize(by_arm,(('B','A'),('E','B'),('V','E')))
    return dict(people=len(y),ad=int(y.sum()),views=len(views.TEST),reps=reps,
                analysis=all_results,contrasts=paired['contrasts'])


def mci_inputs(root):
    folder=root/'mci'
    source=read(folder/'index.json')
    rows=source['scans']
    require(source['method']==digest(Path(mci.__file__)) and
            source['data']==digest(root/'tensors/index.json') and len(rows)==15 and
            len({r['sha256'] for r in rows})==15,'Unverified secondary roster')
    for i,entry in enumerate(rows):
        require(entry==read(folder/f'{i:02}.json') and 'y' not in entry,'Incorrect MCI assignment')
        yield entry['source'],tensor(folder/f'{i:02}.npz',entry['cache']) if entry['accepted'] else None


def score_mci(heads,cases):
    rows=[]
    for source,x in cases:
        row=dict(source=source,accepted=x is not None)
        if x is not None:
            row.update(scores={k:heads[k].score(x) for k in CLASSES})
            maps={}
            flags={}
            tissue=x[1]>.1
            for arm in probe.SPATIAL:
                head=heads[arm]
                if head.net is None:
                    continue
                item=head.net.explain(x)
                record=row['scores'][arm]
                require(item.error<=inference.TOLERANCE and abs(record['p']-item.probability)<=1.e-6 and
                        (record['call'] is None or record['call']==item.called_ad),'MCI score changed')
                maps[arm]=item.signed
                flags[arm]=dict(parity=item.error,positive=item.display(tissue,'AD') is not None,
                                top=xi.top(item.signed[tissue]) is not None)
            row.update(maps=flags,agreement=xi.agreement(maps['E'],maps['V'],tissue) if len(maps)==2 else None)
        rows.append(row)
    return rows


def descriptive(rows,cuts,reps=metric.REPS):
    require(len(rows)>0 and all(set(r)<=set(('source','accepted','scores','maps','agreement'))
            and (r['accepted']==('scores' in r)) and
            (not r['accepted'] or set(r['scores'])==set(CLASSES)) for r in rows),
            'No outcomes or extra columns in MCI series')
    good=[r for r in rows if r['accepted']]
    data={}
    p={}
    for k in CLASSES:
        values=[r.get('scores',{}).get(k,{}).get('p') for r in rows]
        p[k]=values
        v=np.array(values,float)
        ok=v[np.isfinite(v)]
        t=cuts[k]['threshold']
        calls=statistics.mci_summary(v,t) if t is not None else None
        results=dict(available=len(ok),quartiles=np.quantile(ok,[.25,.5,.75]).tolist() if len(ok) else None,
                     decisions=calls)
        if k in probe.SPATIAL:
            info=[r['maps'][k] for r in good if k in r['maps']]
            results.update(maps=len(info),positive=sum(r['positive'] for r in info),
                           top=sum(r['top'] for r in info),
                           parity=max((r['parity'] for r in info),default=None))
        data[k]=results
    summary={name:xi.summary(exp.column(rows,'agreement.'+name),n=reps) for name in ('rank','dice')}
    contrast={a+'-'+b:xi.summary(exp.difference(p[a],p[b],'signed'),n=reps)
              for a,b in [('B','A'),('V','E')]}
    return dict(eligible=len(rows),accepted=len(good),failed=len(rows)-len(good),models=data,
                maps=summary,paired=contrast)


def stratified_mci(rows,cuts):
    sources=sorted({row['source'] for row in rows})
    require(sorted(sum(row['source']==s for row in rows) for s in sources)==[5,10],
            'Unexpected secondary cohorts')
    return dict(combined=descriptive(rows,cuts),
                private_sources={s:descriptive([v for v in rows if v['source']==s],cuts) for s in sources})


def method(root,study):
    codes=dict(stress=('p2/assessment/index.json','p2/results/summary.json','p2/lock.json'),
               mci=('mci/index.json','tensors/index.json'))
    require(study in codes,'Unknown secondary data')
    return dict(core=exp.signature(root),code=digest(Path(__file__)),study=study,
                inputs={k:digest(root/k) for k in codes[study]},
                helpers={v.__name__:digest(Path(v.__file__)) for v in (views,fit,mci,statistics)})


def run(root,study):
    torch.set_num_threads(2)
    out=root/train.FOLDER
    private(out/'results')
    spec=method(root,study)
    obj,proof,records,raw=lock.verify(root,out)
    mask=exp.mask_for('Besga') if study=='stress' else scheme.ALL
    cuts=obj['calibrations']
    heads=exp.models(out,proof,cuts,mask,CLASSES)
    params=cuts[str(mask)]['models']
    if study=='stress':
        results=score_views(heads,raw,stress_inputs(root,records))
        require(len(results)==32 and sum(r['y'] for r in results)==21,'Incomplete stress comparison')
        summary=stress_summary(results,params)
    else:
        results=score_mci(heads,mci_inputs(root))
        summary=stratified_mci(results,params)
    require(method(root,study)==spec,'Supporting evidence changed')
    target=out/'results'
    exp.pin(target/(study+'-records.json'),results)
    exp.pin(target/(study+'.json'),dict(method=spec,records=exp.canonical(results),**summary))
    print('L1',study,'complete, original participants',len(results))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('study',choices=('stress','mci'))
    args=p.parse_args()
    run(args.root,args.study)
