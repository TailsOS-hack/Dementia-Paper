"""WHV-P6. Compare frozen heads on the historical clinical development samples."""
from __future__ import annotations

import argparse
from fractions import Fraction
from pathlib import Path
import numpy as np

from cortex.study import (fit,motion_fit as training,motion_head as head,
                          motion_augment,paired_report,paired_views,
                          paired_stats,norm_stats,clinical_check)
from cortex.study.cache import private,write_json
from cortex.study.overlap import read
from cortex.study.prepare import digest,require

PAIRS=(('R','Q'),('Q','P'),('R','P'))


def write_once(file,value):
    if file.exists():
        require(read(file)==value,'Refusing to replace an earlier assessment')
    else:
        write_json(file,value)


def confirm(root):
    folder=root/training.DIRECTORY
    lock=training.verify(root)
    require(read(folder/'repeated.json')==dict(code=digest(Path(training.__file__)),
            lock=digest(folder/'lock.json'),fits=33,identical=True),'Check reproduction first')
    return lock


def exact(views,conditions):
    def one(v):
        require(v['tp']<=v['ad'] and v['tn']<=v['cn'] and v['ad']>0 and v['cn']>0,
                'Incorrect class totals')
        return (Fraction(v['tp'],v['ad'])+Fraction(v['tn'],v['cn']))/2
    return sum(one(views[k]) for k in conditions)/len(conditions)


def decision_criteria(section):
    new,old=(section['arms'][k]['views'] for k in ('R','Q'))
    checks={}
    for key,conditions in [('clean',('clean',)),('stressed',paired_views.TEST)]:
        change=exact(new,conditions)-exact(old,conditions)
        recorded=section['differences']['R_Q'][key+'_balanced']['mean']
        require(abs(float(change)-recorded)<1e-12,'Balanced accuracy mismatch')
        checks[key+'_accuracy']=change>=0
    a,b=(views['clean']['auroc'] for views in (new,old))
    checks.update(coverage=all(new[k]['scored']>=old[k]['scored'] for k in paired_report.LEVELS),
                  both_classes=all(not new[k]['collapsed'] for k in paired_report.LEVELS),
                  discrimination=a is not None and b is not None and a>=b-.02)
    return checks


def signature(root):
    source=root/training.DIRECTORY
    return dict(version=motion_augment.VERSION,selection=digest(source/'lock.json'),
                assessment=digest(root/'p2/assessment/index.json'),proof=digest(source/'repeated.json'),
                code=digest(Path(__file__)),reference=digest(root/'p2/results/summary.json'),
                modules={m.__name__:digest(Path(m.__file__)) for m in
                         (clinical_check,paired_report,paired_views,paired_stats,norm_stats,training,head)})


def examine(root):
    out=root/training.DIRECTORY/'results'
    private(out)
    lock=confirm(root)
    meta=signature(root)
    source=read(root/'p2/results/summary.json')
    test=paired_views.inspect(root,root/'p2','assessment')
    roster=fit.manifest(root/'tensors')
    variants={(v['i'],v['view']):v for v in test}
    seen={r['pixel'] for r in motion_augment.collect(root) if 'pixel' in r}
    require(not seen.intersection(r['pixel'] for r in test if 'pixel' in r) and
            source['assessment']==meta['assessment'] and source['selection']==digest(root/'p2/lock.json'),
            'Test linkage or variant overlap failed')
    records={}
    summary={}
    for subset,group in [('train','internal'),('val','historical_validation')]:
        rows=[(i,r) for i,r in enumerate(roster) if r['split']==subset]
        y=np.array([r['y'] for i,r in rows])
        cuts={a:[] for a in head.ARMS}
        samples=[]
        for j,(i,r) in enumerate(rows):
            role=lock['roles'][j] if subset=='train' else -1
            item=dict(i=i,role=role)
            for level,x in paired_report.features(root,root/'p2',i,r,variants):
                if x is None:
                    item[level]=dict(failure=variants[i,level]['failure'])
                    continue
                basis=head.terms(x).reshape(1,-1)
                entry=item[level]=dict(components={})
                for a,trained in lock['models'].items():
                    raw,p,t,parts=training.decision(trained,role,basis)
                    entry[a]=float(p[0])
                    entry['components'][a]=dict(logit=float(raw[0]),terms=parts[0].tolist())
                    if level=='clean':
                        cuts[a].append(t)
                        if role>=0:
                            target=trained['nested']
                            require(entry[a]==target['probability'][j] and t==target['thresholds'][j],
                                    'Nested clinical replay mismatch')
                    else:
                        require(t==cuts[a][j],'Cutoff changed for altered scan')
            samples.append(item)
        require(len(samples)==(32 if subset=='train' else 11),'Wrong sample size')
        report=norm_stats.clinical(y,samples,cuts,contrasts=PAIRS)
        for arm in head.ARMS:
            for name in paired_report.LEVELS:
                require(report['arms'][arm]['views'][name]['scored']==
                        source['summary'][group]['arms']['E']['views'][name]['scored'],
                        'P2 coverage changed')
        require(clinical_check.paired(y.tolist(),samples,cuts,report)==(12,15),
                'Recalculation failed')
        records[subset]=dict(people=samples,thresholds=cuts)
        summary[group]=report
    summary['clinical_criteria']=decision_criteria(summary['internal'])
    require(confirm(root)==lock and meta==signature(root),'Inputs changed during comparison')
    write_once(out/'clinical-records.json',records)
    write_once(out/'clinical.json',dict(**meta,summary=summary,records=digest(out/'clinical-records.json')))
    print('P6 retained 43 participants in separate samples. Verified 24 tables and 30 paired estimates.')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    examine(cli.parse_args().root)
