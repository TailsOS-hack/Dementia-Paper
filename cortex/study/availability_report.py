"""WHV-L1Q. Rank sensitivity and availability of the original L1 procedure."""
from __future__ import annotations
import argparse
from collections import Counter
import os
from pathlib import Path
import numpy as np
import torch

from cortex.study import (center_availability as metric,center_capture,center_report as base,
                          center_lock as lock,uncertainty_report as check)
from cortex.study.cache import private
from cortex.study.prepare import require,digest

PLAN=Path(__file__).resolve().parents[2]/'docs/whole-volume/center-availability.md'
FOLDER='center-availability'
CENTERS=check.CENTERS
RUNS=('initial','repetition')


def flow(rows):
    result={}
    for name in CENTERS:
        people=[v for v in rows if v['origin']['center']==name]
        for row in people:
            mode=row.get('stage')
            require(row['accepted'] is (mode is None) and mode in ('intake','anatomy',None)
                    and bool(row['origin']['issues']) is (mode=='intake'),
                    'Rejection stage or acceptance changed')
        y=[v['origin']['y'] for v in people]
        screened=[v.get('stage')!='intake' for v in people]
        accepted=[v['accepted'] for v in people]
        result[name]=metric.stages(y,screened,accepted)
    return result


def calibration(rows,cuts):
    result={}
    require(set(cuts)=={'3','5','6','7'},'Missing calibration masks')
    for mask in (3,5,6,7):
        batch=cuts[str(mask)]
        require(batch['mask']==mask and batch['source']==lock.composition(rows,mask)
                and set(batch['models'])==set(lock.ALL_KINDS),'Wrong exclusions')
        people=[rows[i] for i,_ in batch['source']]
        ad=[v for v in people if v['origin']['y']==1]
        valid=sum(v['accepted'] for v in ad)
        ceiling=metric.floor(len(ad),valid)
        methods={}
        for name,model in batch['models'].items():
            all_ages=name=='T_all'
            ok=len(ad) if all_ages else valid
            available=len(people) if all_ages else sum(v['accepted'] for v in people)
            possible=metric.floor(len(ad),ok)['possible']
            threshold=model['threshold'] is not None
            fitted=model['slope'] is not None
            require(model['n']==len(people) and model['available']==available and
                    model['ad']==len(ad) and model['positive_available']==ok and
                    ((not threshold) or (possible and fitted)) and
                    (model['failure'] is None)==threshold,'Different sensitivity rule or class counts')
            methods[name]=dict(available=available,scored_ad=ok,sufficient=possible,
                       calibrated=fitted,cutoff=threshold,reason=model['failure'])
        result[str(mask)]=dict(groups=lock.sampling.groups(mask),imaging=ceiling,methods=methods)
    return result


def evaluate(rows,cases,cuts):
    require(set(cases)==set(CENTERS),'Missing comparison group')
    groups=flow(rows)
    table={name:{} for name in metric.SETS}
    result={name:{} for name in metric.SETS}
    for g in CENTERS:
        part=cases[g]
        ids=[i for i,r in enumerate(rows) if r['origin']['center']==g]
        y=np.array([rows[i]['origin']['y'] for i in ids])
        passed=np.array([rows[i].get('stage')!='intake' for i in ids])
        allowed=np.array([rows[i]['accepted'] for i in ids])
        expected=set(lock.ALL_KINDS)|({'P1'} if g!='Besga' else set())
        require(ids==part['ids'] and np.array_equal(y,part['y']) and
                set(part['models'])==expected,'Labels, membership or models differ')
        raw={k:v['raw'] for k,v in part['models'].items()}
        for key,vector in raw.items():
            ok=np.ones_like(allowed) if key=='T_all' else allowed
            require(np.array_equal(np.isfinite(vector),ok),'Changed scoring coverage')
        for name,which in [('planned',np.ones_like(allowed)),('through_intake',passed)]:
            summary,counts=metric.panel(y[which],{k:v[which] for k,v in raw.items()})
            target=groups[g]['pairs']['total' if name=='planned' else 'after_intake']
            require(all(v['all_pairs']==target and
                     v['observed_pairs']==(target if k=='T_all' else groups[g]['pairs']['scored'])
                     for k,v in counts.items()),'Inconsistent case and control pairing')
            result[name][g]=dict(**metric.show(summary),counts=counts)
            table[name][g]=summary
    for name in metric.SETS:
        for key,which in (('overall',CENTERS),('brainlat',CENTERS[1:])):
            result[name][key]=metric.average(table[name],which)
    return dict(stages=groups,calibration=calibration(rows,cuts),bounds=result)


def confirm(report,earlier):
    for group,result in report['bounds']['planned'].items():
        source=earlier[group]
        for section in ['models','contrasts']:
            if section=='models':
                require(set(result[section])==set(source[section]),'Changed previous model roster')
            for name,interval in result[section].items():
                metric.verified_value(interval,source[section][name]['auroc'])
        if group in CENTERS:
            for name,counts in result['counts'].items():
                previous=source['detail'][name]
                pairs=previous['all_pairs']
                require(counts['all_pairs']==source['ad']*source['cn'] and
                        counts['observed_pairs']==pairs['pairs'] and counts['ties']==pairs['ties'],
                        'Different L1 pair counts')
                if name!='P1':
                    mask=str(7^lock.sampling.group_key(group))
                    method=report['calibration'][mask]['methods'][name]
                    require(method['cutoff'] is (previous['threshold'] is not None),
                            'Cutoff status differs')


def run(root):
    torch.set_num_threads(2)
    require(root.is_dir() and not root.is_symlink(),'Unknown study folder')
    signature,paired,clinical=check.inputs(root)
    trials=[lock.verify(root,root/(base.train.FOLDER+tail)) for tail in ('','-repeat')]
    rows,raw,other=check.verify_pair(paired,*trials)
    require(len(rows)==281 and Counter((r['origin']['center'],r['origin']['y']) for r in rows)==
            Counter({(g,k):check.COUNTS[g][k] for g in CENTERS for k in (0,1)}) and
            base.flow(rows)==clinical['flow'],'Different group composition')
    method=dict(source=signature,plan=digest(PLAN),code=digest(Path(__file__)),
                metrics=digest(Path(metric.__file__)),statistics=digest(Path(metric.statistics.__file__)))
    summaries=[]
    for label,trial,outputs in zip(RUNS,trials,(raw,other),strict=True):
        check.roster(rows,outputs)
        cuts=trial[0]['calibrations']
        cases=base.assemble(rows,outputs,cuts)
        base.historical(root,cases,rows)
        record=evaluate(rows,cases,cuts)
        if label=='initial':
            confirm(record,clinical['results'])
        summaries.append(record)
    same=summaries[0]==summaries[1]
    require((raw!=other or same) and signature==check.inputs(root)[0],'Changed inputs or computation')
    folder=root/FOLDER
    require(not folder.is_symlink(),'Invalid output folder')
    private(folder)
    center_capture.store(folder/'summary.json',dict(method=method,summary=summaries[0],
                         repeat_equal=same,repeat=None if same else summaries[1]))
    print('Verified availability and rank endpoints on both runs and both denominators.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    os.umask(0o077)
    run(parser.parse_args().root)
