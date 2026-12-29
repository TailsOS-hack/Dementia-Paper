"""WHV-Q1 held-out performance and transport of frozen quality measures."""
from __future__ import annotations
import argparse
from collections import Counter
import csv
from pathlib import Path

import numpy as np

from cortex import quality
from cortex.study import overlap, quality_fit as study, quality_metrics as metrics
from cortex.study import quality_holdout, quality_transfer as cph
from cortex.study.cache import private,write_json
from cortex.study.mind_fetch import read_blob
from cortex.study.overlap import read
from cortex.study.prepare import digest, require

RATERS = ('neuroradiologist_score','radiographer_1_score','radiographer_2_score')


def decode(code):
    if code.strip().lower() in ('n/a','nan','na',''):
        return None
    grade = float(code)
    require(grade in (1,2,3,4,5),'Invalid quality grade')
    return int(grade)


def judgments(rows,entries):
    expected = {(r['participant'],r['sequence']) for r in rows}
    matched = {}
    for r in entries:
        key = r['participant_id'],r['sequence']
        if key not in expected:
            continue
        require(key not in matched,'Repeated observer record')
        matched[key] = [decode(r[k]) for k in RATERS]
    return [matched.get((v['participant'],v['sequence']),[None]*3) for v in rows]


def transport(base):
    root = base/'prospective-motion'
    rows,entries = cph.metadata(root)
    inv = read(root/'inventory.json')
    require(inv['release']==cph.DOI and inv['tree']==cph.COMMIT and
            inv['ratings']==digest(root/'judgments.tsv') and inv['meta']==cph.HASHES and
            inv['lock']==digest(base/'quality/lock.json'),'Unverified transport source')
    read_blob(root/'judgments.tsv',entries[cph.RATINGS])
    with (root/'judgments.tsv').open() as f:
        grades = judgments(rows,csv.DictReader(f,delimiter='\t'))
    for i,(r,q,g) in enumerate(zip(rows,inv['scans'],grades,strict=True)):
        require(q['file']==f'{i:03}.nii' and all(q[k]==v for k,v in r.items()),'Incorrect observer link')
        r.update(q,grade=g[0],observers=g,median=None if None in g else int(np.median(g)))
    return study.extract(rows,root,base/'quality/transport')


def classify(rows,model):
    valid = [r['values'] is not None for r in rows]
    p = np.full(len(valid),np.nan)
    if any(valid):
        p[valid] = quality.score([r['values'] for r in rows if r['values'] is not None],model)
    return p


def analysis(rows,model,transfer=False,oof=False,reps=10000):
    p = np.asarray(model['oof'],'d') if oof else classify(rows,model)
    require(len(p)==len(rows) and np.array_equal(np.isfinite(p),[r['values'] is not None for r in rows]),
            'Missing image-quality score')
    t = model['threshold']
    persons = [q['participant'] for q in rows]
    grades = np.asarray([q['grade'] for q in rows],'d')
    severe = grades<=2 if transfer else grades==3
    y = np.where(np.isnan(grades),np.nan,severe)
    best = grades==(5 if transfer else 1)
    report = metrics.evaluate(persons,y,p,t,best,reps=reps)
    report.update(order=metrics.ordering(grades,p,t),
                  by_run=metrics.describe([r['condition'] for r in rows],p,t),
                  failures=dict(Counter(r['reason'] for r in rows if r['values'] is None)))
    if transfer:
        median = np.asarray([q['median'] for q in rows],'d')
        target = np.where(np.isnan(median),np.nan,median<=2)
        report.update(observer_median=metrics.evaluate(persons,target,p,t,median==5,reps=reps),
                      observers={k:metrics.ordering([r['observers'][i] for r in rows],p,t)
                                 for i,k in enumerate(RATERS)})
    return report,[metrics.finite(v) for v in p]


def evaluate(base):
    root = base/'quality'
    private(root)
    lock = study.verify(base)
    motion = quality_holdout.audit(base)
    other = transport(base)
    n = overlap.guard([*study.prior(base),study.fingerprints(motion),study.fingerprints(other)])
    require(n==1308,'Missing comparison scans')
    write_json(root/'transport.json',other)
    summaries,individual = {},{}
    sets = {'development':[r for r in motion if r['fold']>=0],
            'heldout':[r for r in motion if r['fold']==-1],'external':other}
    for name,model in lock['models'].items():
        summaries[name],individual[name] = {},{}
        for group,rows in sets.items():
            summaries[name][group],individual[name][group] = analysis(
                rows,model,transfer=group=='external',oof=group=='development')
    eligible = all(summaries['full'][key]['eligible'] for key in ('heldout','external'))
    method = {m.__name__:digest(Path(m.__file__)) for m in (cph,metrics,quality_holdout)}
    method.update(lock=digest(root/'lock.json'),code=digest(Path(__file__)),audit=digest(root/'audit.json'),
                  transfer=digest(root/'transport.json'),release=digest(base/'prospective-motion/inventory.json'))
    write_json(root/'indices.json',individual)
    write_json(root/'summary.json',dict(version=study.STUDY,method=method,summary=summaries,eligible=eligible,n=n))
    print(f'Screened {n} images. Warning eligible: {eligible}.')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    evaluate(parser.parse_args().root)
