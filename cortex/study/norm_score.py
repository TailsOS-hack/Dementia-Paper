"""Independent G1 technical study after locking. No refits, pooling or diagnoses."""
from __future__ import annotations
import argparse
from pathlib import Path
import time
import numpy as np
import torch

from cortex import scan
from cortex.study import harmony_prepare,norm_audit,norm_seal as seal
from cortex.study.cache import private,write_json
from cortex.study.overlap import read
from cortex.study.prepare import digest,require

TRANSFER = ('temple','hongkong')


def features(path,source):
    require(not path.is_symlink() and digest(path)==source['digest'],'Technical source changed')
    if not source['axes']:
        return None,dict(accepted=False,failure='Ambiguous release axes')
    try:
        raw,matrix = harmony_prepare.volume(path)
        _,case = scan.analyze(raw,matrix)
    except ValueError as exc:
        return None,dict(accepted=False,failure=str(exc)[:160])
    require(case.coverage['brain']==case.coverage['covered']>0 and
            case.coverage['acquired']==source['planes'],'Incomplete spatial support')
    return case.features,dict(accepted=True,coverage=case.coverage)


def get_header(i,name,row,lock):
    require(name in TRANSFER,'Never score the age reference')
    return dict(index=i,cohort=name,source=row['digest'],age=row['age'],lock=lock)


def validate(case,header):
    require(all(case[k]==v for k,v in header.items()),'G1 linkage changed')
    if case['accepted']:
        c = case['coverage']
        scores = case['scores']
        require(c['brain']==c['covered']>0 and c['acquired']>=c['brain'] and
                set(scores)==set(seal.ALL) and all(0<=q<=1 for q in scores.values()) and
                case['parity']<=1e-6,'Invalid model output')
    else:
        require(case['failure'] and 'scores' not in case,'Unsupported failure')


def collect(root,name,lock):
    require(name in TRANSFER,'Technical sources only')
    folder,rows,_,_ = norm_audit.source(root,name)
    target = root/'g1'/name
    records = []
    for i,row in enumerate(rows):
        entry = read(target/f'{i:03}.json')
        validate(entry,get_header(i,name,row,lock))
        records.append(entry)
    return records


def score(root,names,start=0,stride=1):
    require(names and set(names)<=set(TRANSFER) and len(names)==len(set(names)) and
            0<=start<stride, 'Invalid technical sources or shard')
    torch.set_num_threads(2)
    scans = norm_audit.validate(root,read(root/'norm/audit.json'))
    _,_,nets = seal.models(root,(-1,))
    lock = digest(root/'g1/lock.json')
    for name in names:
        dest = root/'g1'/name
        private(dest)
        folder,rows,_,_ = norm_audit.source(root,name)
        for i in range(start,len(rows),stride):
            output = dest/f'{i:03}.json'
            row,src = rows[i],scans[name][i]
            header = get_header(i,name,row,lock)
            if not output.exists():
                begin = time.monotonic()
                x,result = features(folder/'images'/src['file'],src)
                if x is not None:
                    scores = {}
                    error = 0.
                    for arm in seal.ALL:
                        net = nets[arm,-1]
                        item = net.explain(x)
                        scores[arm] = float(item.probability)
                        error = max(error,float(item.error))
                        require(np.isfinite(item.signed).all() and item.layer==(16,16,16),
                                'Invalid attribution map')
                    result.update(scores=scores,parity=error)
                complete = dict(**header,**result)
                validate(complete,header)
                write_json(output,complete)
                print(f'G1 · {name} {i+1}/{len(rows)} recorded · {time.monotonic()-begin:.1f} s',
                      flush=True)
            validate(read(output),header)
    seal.verify(root)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('sources',nargs='+',choices=TRANSFER)
    cli.add_argument('--start',type=int,default=0)
    cli.add_argument('--stride',type=int,default=1)
    args = cli.parse_args()
    score(args.root,args.sources,args.start,args.stride)
