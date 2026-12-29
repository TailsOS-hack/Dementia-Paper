"""WHV-R3. Secondary replay on common motion inputs after all training locks."""
from __future__ import annotations
from collections import Counter,defaultdict
import argparse
from pathlib import Path
import numpy as np
import torch

from cortex.study import attribution as xi,motion_score,motion_report,norm_seal as seal,quality_holdout
from cortex.study.cache import private,write_json
from cortex.study.motion_fetch import CONDITIONS
from cortex.study.overlap import read
from cortex.study.prepare import digest,require

ARMS = ('E','F','G','H','I','J')
PAIRS = (('F','E'),('G','F'),('H','E'),('I','F'),('I','J'))


def archive(folder,row):
    path = folder/f"{row['i']:03}.npz"
    require(row['explained'] and digest(path)==row['archive'],'Missing or invalid R2 archive')
    with np.load(path,allow_pickle=False) as a:
        x = np.concatenate((a['signal'][None],a['occ'][None],a['tissues']),axis=0)
    require(x.shape==(10,64,64,64) and x.dtype==np.float32 and
            np.isfinite(x).all() and x[1].sum()>0,'Invalid transfer inputs')
    return x


def matched(rows,cuts,condition):
    require(set(cuts)==set(ARMS) and all(0<=v<=1 for v in cuts.values()) and
            condition in CONDITIONS[1:],'Incorrect operating point or condition')
    subjects = defaultdict(dict)
    for r in rows:
        visits = subjects[r['participant']]
        require(r['condition'] in CONDITIONS and r['condition'] not in visits,'Duplicated acquisition')
        visits[r['condition']] = r
        if 'scores' in r:
            require(set(r['scores'])==set(ARMS) and all(0<=v<=1 for v in r['scores'].values()),
                    'Missing arms or invalid score')
    acquired = []
    events = Counter()
    for _,v in sorted(subjects.items()):
        require('standard' in v,'Missing standard scan')
        standard = v['standard']
        if condition not in v:
            events['no_acquisition'] += 1
            continue
        other = v[condition]
        first,second = 'scores' in standard,'scores' in other
        if first and second:
            acquired.append((standard['scores'],other['scores']))
        else:
            events['missing_both' if not (first or second)
                   else 'missing_standard' if not first else 'missing_motion'] += 1
    n = len(acquired)
    require(n+sum(events.values())==len(subjects),'Incomplete flow')
    result = dict(participants=len(subjects),paired=n,missing=dict(events),estimates={},differences={})
    if n==0:
        return result
    for a in ARMS:
        x,y = np.array([(v[a],w[a]) for v,w in acquired],dtype='d').T
        u,v = x>=cuts[a],y>=cuts[a]
        result['estimates'][a] = dict(standard=xi.summary(x),motion=xi.summary(y),
                above_standard=int(u.sum()),above_motion=int(v.sum()),changes=int((u!=v).sum()),
                changes_up=int((v&~u).sum()),changes_down=int((u&~v).sum()),
                absolute=xi.summary(abs(y-x)),signed=xi.summary(y-x),flip=xi.summary(u!=v),
                sd_standard=float(np.std(x,ddof=1)) if n>1 else None)
    for a,b in PAIRS:
        # Compute each difference at person level before resampling participants.
        d = np.array([abs(w[a]-v[a])-abs(w[b]-v[b]) for v,w in acquired])
        s = np.array([int((v[a]>=cuts[a])!=(w[a]>=cuts[a]))-
                      int((v[b]>=cuts[b])!=(w[b]>=cuts[b])) for v,w in acquired])
        result['differences'][a+'_'+b] = dict(absolute=xi.summary(d),flip=xi.summary(s))
    return result


def dependencies(root):
    files = ['p2/lock.json','g1/lock.json','i1/lock.json','motion-scores/index.json',
             'motion-comparison/summary.json']
    return dict(analysis='WHV-R3',input={f:digest(root/f) for f in files},
                code=digest(Path(__file__)),summary=digest(Path(xi.__file__)),
                plan=digest(Path(__file__).resolve().parents[2]/'docs/whole-volume/structure-training.md'))


def evaluate(root):
    out = root/'motion-transfer'
    folder = root/'motion-scores'
    private(out)
    torch.set_num_threads(2)
    method = dependencies(root)
    idx = read(folder/'index.json')
    standard = read(root/'motion-comparison/summary.json')
    require(standard['method']['input']==digest(folder/'index.json') and
            standard['method']['code']==digest(Path(motion_report.__file__)) and
            idx['method']==motion_score.signature(root),'R2 method or record changed')
    _,_,models = seal.models(root,(-1,))
    _,_,comparison = seal.models(root,(-1,),'i1')
    models.update({k:v for k,v in comparison.items() if k[0] in seal.PAIRS['i1']})
    cuts = {a:models[a,-1].threshold for a in ARMS}
    require(cuts['E']==idx['threshold'] and len(idx['rows'])==436,'Incomplete acquisition index')
    stamp = out/'method.json'
    if stamp.exists():
        require(read(stamp)==method,'Different calculation requested')
    else:
        write_json(stamp,method)
    cases = []
    for i,(row,item) in enumerate(zip(idx['rows'],quality_holdout.audit(root),strict=True)):
        require(row['digest']==item['digest'] and row['i']==i and
                read(folder/f'{i:03}.json')==row,'Unmatched R2 acquisition')
        header = dict(participant=item['participant'],condition=item['condition'],
                      origin=row['digest'],i=i)
        dest = out/f'{i:03}.json'
        if not dest.exists():
            record = dict(header)
            if row['explained']:
                x = archive(folder,row)
                scores = {a:float(models[a,-1].predict(x)[0][0]) for a in ARMS}
                error = abs(scores['E']-row['p'])
                require(error<=1e-6 and (scores['E']>=cuts['E'])==(row['p']>=cuts['E']),
                        'R2 replay differs')
                record.update(scores=scores,error=error)
            else:
                record.update(failure=row['failure'],stage=row['stage'])
            write_json(dest,record)
        result = read(dest)
        require(all(result[k]==z for k,z in header.items()) and
                row['explained']==('scores' in result),'Mismatched transfer record')
        cases.append(result)
        if len(cases)%20==0:
            print(f"R3 · {i+1}/{len(idx['rows'])} verified",flush=True)
    result = dict(acquired=len(cases),matched=sum('scores' in r for r in cases),
                  failures=dict(Counter(r['failure'] for r in cases if 'failure' in r)),
                  max_replay=max((r['error'] for r in cases if 'error' in r),default=None),cutoffs=cuts)
    for k in CONDITIONS[1:]:
        tab = matched(cases,cuts,k)
        require(tab['participants']==148,'Participants dropped')
        result[k] = tab
    for k in ('g1','i1'):
        seal.verify(root,k)
    require(dependencies(root)==method,'Inputs changed')
    write_json(out/'summary.json',dict(method=method,summary=result))


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    evaluate(cli.parse_args().root)
