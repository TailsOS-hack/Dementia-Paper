"""Compare WHV-P2, I1 and G1 retraining across two independent work directories.

All checks except wall time and its dependent provenance fields are exact.
Both copies must first pass their own, unmodified, full integrity checks.
"""
from __future__ import annotations
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path

from cortex.study import paired_seal,norm_seal,paired_views
from cortex.study.cache import private,write_json
from cortex.study.overlap import read
from cortex.study.prepare import require,digest

MODELS = dict(p2='ABCDENF',i1='IJ',g1='GH')


def canonical(data):
    binary = json.dumps(data,sort_keys=True,allow_nan=False,separators=(',',':')).encode('utf8')
    return hashlib.sha256(binary).hexdigest()


def normalized_record(record):
    """Remove only elapsed time. Preserve every epoch, output, role and checkpoint."""
    item = dict(record)
    seconds = item.pop('seconds')
    require(type(seconds) in (int,float) and math.isfinite(seconds) and seconds>0,'Invalid duration')
    require(len(item['history'])==36,'Partial training history')
    return canonical(item)


def normalize_parent(data,key,old_parent,new_parent):
    """Resolve the P2 dependency only at known fields, after verifying both runs."""
    out = copy.deepcopy(data)
    if key=='p2':
        require(old_parent is None and new_parent is None,'Unexpected upstream dependency')
        return out
    require(key in ('i1','g1') and old_parent and new_parent,'Missing upstream lock')
    m = out['method']
    require(m['paired']==old_parent and set(m['methods'])==set(MODELS[key]),'Upstream lock mismatch')
    m['paired'] = new_parent
    for arm in MODELS[key]:
        method = m['methods'][arm]
        require(method['p2']==old_parent,'Different upstream training lock')
        method['p2'] = new_parent
    return out


def check(root,key,parent):
    base = root/key
    if key=='p2':
        paired_views.inspect(root,base,'train')
        lock = paired_seal.verify(root,base)
    else:
        lock,_ = norm_seal.verify(root,key)
    local = digest(base/'lock.json')
    require((root/(key+'-selection.sha256')).read_text().strip()==local,'Unverified external receipt')
    previous = digest(root/'p2/lock.json') if key!='p2' else None
    normalized = normalize_parent(lock,key,previous,parent)
    require(set(normalized['fits'])==set(MODELS[key]),'Incorrect model set')
    totals = {}
    for arm,collection in normalized['fits'].items():
        totals[arm] = len(collection)
        require(len(collection)==(33 if arm in 'FGHIJ' else 18),'Missing scheduled fits')
        for name,meta in collection.items():
            path = base/arm/(name+'.json')
            r = read(path)
            require(r['arm']==arm and meta['record']==digest(path) and
                    r['model_hash']==meta['weights']==digest(path.with_suffix('.pt')),
                    'Checkpoint or record changed')
            meta['record'] = normalized_record(r)
    return dict(lock=local,normalized=canonical(normalized),models=canonical(lock['models']),
                counts=totals,checkpoints=sum(totals.values()),
                weights=canonical({a:{n:m['weights'] for n,m in f.items()} for a,f in lock['fits'].items()}))


def compare(first,second,destination,keys):
    require(first.resolve()!=second.resolve() and keys and keys[0]=='p2' and
            len(set(keys))==len(keys) and set(keys)<=set(MODELS),'Invalid reproduction request')
    private(destination.parent)
    require(not destination.exists(),'Preserve existing receipt')
    info = {}
    parent = None
    for key in keys:
        require(not (first/key/'lock.json').samefile(second/key/'lock.json'),'Same artifact twice')
        a,b = (check(p,key,parent) for p in (first,second))
        require(a['counts']==b['counts'],'Fit denominators differ')
        matches = {k:a[k]==b[k] for k in ('normalized','models','weights')}
        info[key] = dict(original=a,repeat=b,identical=matches)
        if not all(matches.values()):
            break
        if key=='p2':
            parent = a['normalized']
    success = len(info)==len(keys) and all(all(v['identical'].values()) for v in info.values())
    total = sum(v['original']['checkpoints'] for v in info.values())
    write_json(destination,dict(method=digest(Path(__file__)),requested=list(keys),results=info,
                                compared=total,passed=success))
    require(success,'Training reproduction failed. Preserve its receipt for investigation.')
    print('Verified',total,'checkpoints, complete training histories, predictions and calibration.')


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('first',type=Path)
    cli.add_argument('second',type=Path)
    cli.add_argument('destination',type=Path)
    cli.add_argument('--studies',nargs='+',choices=tuple(MODELS),default=list(MODELS))
    args = cli.parse_args()
    compare(args.first,args.second,args.destination,args.studies)
