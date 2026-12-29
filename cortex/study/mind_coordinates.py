"""Post hoc scanner vs aligned coordinate sensitivity on the fixed Michigan sample."""
from __future__ import annotations

import argparse
from collections import Counter
from itertools import product
from pathlib import Path
import time

import nibabel as nib
import numpy as np
import torch

from cortex import anatomy,geometry,inference,scan
from cortex.study import attribution as xi, mind, mind_stats as stats, harmony_prepare
from cortex.study.cache import private,write_json
from cortex.study.freeze import verify_lock
from cortex.study.overlap import read
from cortex.study.prepare import digest,require

CODES = ('scanner','aligned')
EPS = .0002


def transforms(image):
    """Allow only an interpretable difference between the two coded spaces."""
    q,qcode = image.get_qform(coded=True)
    s,scode = image.get_sform(coded=True)
    require(qcode==1 and scode==2 and q is not None and s is not None,
            'Unsupported NIfTI transform codes')
    step = geometry.verify(q)
    require(np.allclose(geometry.verify(s),step,atol=EPS,rtol=0) and
            np.allclose(image.header.get_zooms()[:3],step,atol=EPS,rtol=0),'Voxel size mismatch')
    require(nib.aff2axcodes(q)==nib.aff2axcodes(s),'Different axis directions')
    rotation = (s @ np.linalg.inv(q))[:3,:3]
    require(np.allclose(rotation.T @ rotation,np.eye(3),atol=EPS,rtol=0) and
            abs(np.linalg.det(rotation)-1.)<=EPS,'Transform is not a proper rigid motion')
    points = np.array(list(product(*[(0,n-1) for n in image.shape])))
    delta = nib.affines.apply_affine(q,points)-nib.affines.apply_affine(s,points)
    distance = float(np.linalg.norm(delta,axis=1).max())
    require(distance<=20,'Corner shift over 20 mm')
    order = [2,1,0,3]
    return {k:m[np.ix_(order,order)] for k,m in zip(CODES,(q,s))},distance


def analyze(raw,matrix,meta,nets,seed):
    row = dict(meta,accepted=False,arms={})
    try:
        structures,case = scan.analyze(raw,matrix)
    except ValueError as error:
        return dict(row,failure=str(error)[:180])
    require(case.coverage['brain']==case.coverage['covered'],'Support loss')
    x = case.features
    del structures
    mask = x[1]>.1
    noise = np.random.default_rng(seed).normal(0,.04,mask.shape).astype('f')*(x[1]>0)
    row.update(accepted=True,coverage=case.coverage)
    maps = {}
    for k,net in nets.items():
        try:
            item,field = mind.describe_features(x,net,noise)
        except ValueError as error:
            row.setdefault('scoring_failures',{})[k]=str(error)[:180]
            continue
        row['arms'][k] = item
        if k in ('D','E') and field is not None:
            maps[k] = field
    if set(maps)=={'D','E'}:
        row['d_e'] = xi.signed_rank(maps['D'][mask],maps['E'][mask])
    return row


def compare(paired,cut):
    errors = [abs(p-q) for p,q in paired]
    changes = [(p>=cut)!=(q>=cut) for p,q in paired]
    return dict(absolute=xi.summary(errors),shift=xi.summary([q-p for p,q in paired]),
                changed=sum(changes),frequency=xi.summary(changes))


def run(root,out):
    private(out)
    torch.set_num_threads(2)
    lock = verify_lock(root/'tensors',root/'run')
    require(lock['candidate']=='E','Unexpected model selection')
    primary = root/'mind-scores'
    main = read(primary/'summary.json')
    require(main['version']=='WHV-M2' and main['session']['code']==digest(Path(mind.__file__)) and
            main['session']['lock']==digest(root/'run/lock.json'),'Different primary scoring')
    method = dict(original=digest(primary/'summary.json'),code=digest(Path(__file__)),
                  releases=digest(root/'mind/inventory.json'),atlas=anatomy.MODEL_DIGEST,
                  sources={m.__name__:digest(Path(m.__file__)) for m in
                           (mind,geometry,scan,anatomy,stats,xi,inference,harmony_prepare)})
    subjects = mind.audit(root)
    thresholds = main['summary']['thresholds']
    nets = {k:inference.Ensemble.load(root/'run/frozen'/(k+'.pt'),lock['arms'][k]['sha256'])
            for k in stats.ARMS}
    require(thresholds=={k:v.threshold for k,v in nets.items()},'Threshold change')
    rows = {k:[] for k in CODES}
    registered = []
    original = []
    for i,source,meta in subjects:
        first = read(primary/f'{i:03}.json')
        require(all(first[k]==v for k,v in meta.items()),'Unmatched primary image')
        registered.append(digest(primary/f'{i:03}.json'))
        original.append(first)
    method['records'] = registered
    require(stats.summarize(original,thresholds)=={k:v for k,v in main['summary'].items()
            if k!='failures'},'Original statistics changed')
    log = out/'method.json'
    if log.exists():
        require(read(log)==method,'Review sensitivity method')
    else:
        write_json(log,method)
    exclusions = Counter()
    paired = []
    differences = 0
    for i,source,meta in subjects:
        first = original[i]
        if first.get('failure')!='Ambiguous release axes':
            for key in CODES:
                rows[key].append(first)
            continue
        differences += 1
        im = nib.load(source)
        try:
            matrices,distance = transforms(im)
        except ValueError as error:
            exclusions[str(error)] += 1
            for key in CODES:
                rows[key].append(dict(first,failure=str(error)))
            continue
        raw = None
        for key in CODES:
            entry=out/f'{key}-{i:03}.json'
            if not entry.exists():
                begin = time.monotonic()
                if raw is None:
                    raw=np.ascontiguousarray(im.get_fdata(dtype=np.float32).T)
                result = analyze(raw,matrices[key],meta,nets,42010+i)
                write_json(entry,dict(result,transform=key,distance=distance))
                print(f'MiND coordinates · {differences}/137 · {key} · {time.monotonic()-begin:.1f} s',
                      flush=True)
            row = read(entry)
            require(all(row[k]==v for k,v in meta.items()) and row['transform']==key and
                    row['distance']==distance,'Incorrect sensitivity row')
            rows[key].append(row)
        if all('E' in rows[key][-1]['arms'] for key in CODES):
            paired.append(tuple(rows[key][-1]['arms']['E']['p'] for key in CODES))
    require(differences==137 and all(len(z)==282 for z in rows.values()),'Release changed')
    result = {key:stats.summarize(records,thresholds) for key,records in rows.items()}
    result.update(differences=differences,excluded=dict(exclusions),paired=compare(paired,thresholds['E']))
    write_json(out/'summary.json',dict(version='WHV-M2S',method=method,summary=result))
    print('Both coordinate definitions retained. No change to the original analysis.')


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('out',type=Path)
    args = cli.parse_args()
    run(args.root,args.out)
