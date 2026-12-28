"""WHV-M2. A single designated T1 per MiND MCI or CN participant.

Process each source once, discard the image arrays and keep private status files.
No DAT image, classification performance endpoint or follow-up visit is used.
"""
from __future__ import annotations
import argparse
from collections import Counter
import json
from pathlib import Path
import time

import nibabel as nib
import numpy as np
import torch

from cortex import anatomy, geometry, scan
from cortex.inference import Ensemble
from cortex.study import attribution as xi
from cortex.study import mind_fetch as release
from cortex.study import mind_stats as stats
from cortex.study import overlap
from cortex.study.cache import private, write_json
from cortex.study.freeze import verify_lock
from cortex.study.harmony_prepare import volume
from cortex.study.prepare import require, digest


def read(path):
    return json.loads(path.read_text())


def audit(root):
    folder = root/'mind'
    table, paths, _ = release.metadata(folder)
    inventory = read(folder/'inventory.json')
    require(inventory['tree']==release.COMMIT and inventory['meta']==release.HASHES and
            inventory['release']==release.DOI, 'Wrong Michigan version')
    check = read(root/'overlap/complete.json')
    require(check['release']==digest(folder/'inventory.json') and
            check['basis']==digest(root/'overlap/basis.json') and
            check['method']==digest(Path(overlap.__file__)) and check['checked']==806,
            'Complete the cross-release content screen')
    scans = inventory['scans']
    require(len(scans)==len({s['digest'] for s in scans})==len(check['records'])==len(paths),
            'Incorrect scan count')
    rows = []
    for i,(meta,path) in enumerate(zip(scans,paths)):
        key = path.split('/')[0]
        require(meta['file']==f'{i:03}.nii.gz' and meta['participant']==key and
                meta['digest']==check['records'][i][0], 'Unverified linkage')
        sidecar = folder/'sidecars'/f'{i:03}.json'
        require(digest(sidecar)==meta['sidecar'], 'Acquisition metadata changed')
        tags = read(sidecar)
        require(tags['MagneticFieldStrength']==3 and tags['Manufacturer']=='GE'
                and tags['PulseSequenceType']=='3D SPGR BRAVO', 'Review structural acquisition')
        source = folder/'images'/meta['file']
        require(digest(source)==meta['digest'], 'Source changed since receipt')
        image = nib.load(source)
        require(image.ndim==3 and np.prod(image.shape)<=30_000_000 and
                len(image.header.extensions)==0, 'Review source header')
        person = {k:table[key][k] for k in release.KEEP}
        require(person['group'] in ('MCI','CN'), 'Wrong cognitive group')
        person.update(digest=meta['digest'],pixel=check['records'][i][1])
        rows.append((i,source,person))
    return rows


def describe_features(features, net, noise):
    data = features if net.arm=='E' else features[:1]
    prob = net.predict(data)[0].item()
    require(np.isfinite(prob) and 0<=prob<=1, 'Unexpected frozen prediction')
    item = dict(p=prob)
    try:
        explanation = net.explain(data)
    except ValueError:
        item['map_failure'] = True
        return item,None
    require(abs(explanation.probability-prob)<=1e-6, 'Different explanation prediction')
    signed = explanation.signed
    mask = features[1]>.1
    support = explanation.display(mask,'AD')
    sensitivity = xi.mass_profile(signed,mask)
    item.update(parity=explanation.error,positive=support is not None,outside=sensitivity['outside'])
    modified = data.copy()
    modified[0] += noise
    try:
        second = net.explain(modified)
    except ValueError:
        item['stability_failure'] = True
        return item,signed
    change = xi.agreement(signed,second.signed,mask)
    item.update(stability=change['rank'],dice=change['dice'])
    return item,signed


def evaluate_one(source, meta, nets, seed):
    row = dict(meta,accepted=False,arms={})
    try:
        raw, matrix = volume(source)
        anatomy_estimate, case = scan.analyze(raw,matrix)
    except ValueError as exc:
        row['failure'] = str(exc)[:180]
        return row
    require(case.coverage['brain']==case.coverage['covered'], 'Incomplete plane coverage')
    del raw, anatomy_estimate
    x = case.features
    mask = x[1]>.1
    noise = np.random.default_rng(seed).normal(0,.04,mask.shape).astype('f')*(x[1]>0)
    row.update(accepted=True,coverage=case.coverage)
    fields = {}
    for k, net in nets.items():
        try:
            result, field = describe_features(x,net,noise)
        except ValueError as exc:
            row.setdefault('scoring_failures',{})[k] = str(exc)[:180]
            continue
        row['arms'][k] = result
        if k in ('D','E') and field is not None:
            fields[k] = field
    if set(fields)=={'D','E'}:
        row['d_e'] = xi.signed_rank(fields['D'][mask],fields['E'][mask])
    return row


def score(root,out):
    private(out)
    torch.set_num_threads(2)
    run = root/'run'
    lock = verify_lock(root/'tensors',run)
    require(lock['candidate']=='E', 'Review changed selection')
    session = dict(release=digest(root/'mind/inventory.json'),checks=digest(root/'overlap/complete.json'),
                   code=digest(Path(__file__)),lock=digest(run/'lock.json'),atlas=anatomy.MODEL_DIGEST,
                   modules={m.__name__:digest(Path(m.__file__)) for m in
                            (anatomy,geometry,scan,stats,xi,release,overlap)})
    method = out/'method.json'
    if method.exists():
        require(read(method)==session,'Inputs changed. Preserve the prior run.')
    else:
        write_json(method,session)
    roster = audit(root)
    nets = {k:Ensemble.load(run/'frozen'/(k+'.pt'),lock['arms'][k]['sha256']) for k in stats.ARMS}
    rows = []
    for i, source, meta in roster:
        status = out/f'{i:03}.json'
        if status.exists():
            row = read(status)
            require(all(row[k]==v for k,v in meta.items()) and set(row['arms'])<=set(stats.ARMS),
                    'Cached participant mismatch')
        else:
            t0 = time.monotonic()
            row = evaluate_one(source,meta,nets,seed=42010+i)
            row['seconds'] = time.monotonic()-t0
            write_json(status,row)
            print(f'MiND · {i+1}/{len(roster)} recorded · {row["seconds"]:.1f} s',flush=True)
        rows.append(row)
    require(len(rows)==282 and len({r['pixel'] for r in rows})==282,'Invalid release')
    summary = stats.summarize(rows,{k:model.threshold for k,model in nets.items()})
    summary['failures'] = dict(Counter(r['failure'] for r in rows if not r['accepted']))
    write_json(out/'summary.json',dict(version='WHV-M2',session=session,summary=summary))
    print('Completed descriptive MCI and CN comparison. No accuracy estimate.',flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('out',type=Path)
    args = cli.parse_args()
    score(args.root,args.out)
