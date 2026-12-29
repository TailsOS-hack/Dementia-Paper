"""WHV-T1 restricted feature cache. The validation partition requires a separate sealed fit."""
from __future__ import annotations
import argparse
import hashlib
import time
from pathlib import Path
import numpy as np
import torch
from cortex import geometry,anatomy
from cortex.study import fit,freeze,paired_seal,transfer_encoder as enc
from cortex.study.cache import private,write_json
from cortex.study.prepare import require,digest
from cortex.study.overlap import read


def signature(root,group):
    require(group in ('train','val'),'Unexpected development split')
    freeze.verify_lock(root/'tensors',root/'run')
    paired_seal.verify(root,root/'p2')
    require((root/'p2-selection.sha256').read_text().strip()==digest(root/'p2/lock.json'),
            'Unverified P2 parent')
    source = dict(study='WHV-T1',split=group,run=digest(root/'run/lock.json'),
                  plan=digest(Path(__file__).resolve().parents[2]/'docs/whole-volume/transfer.md'),
                  data=digest(root/'tensors/index.json'),p2=digest(root/'p2/lock.json'),
                  artifact=enc.WEIGHTS,pretraining=enc.RELEASE,torch=str(torch.__version__),
                  cache=digest(Path(__file__)),encoder=digest(Path(enc.__file__)),
                  geometry=digest(Path(geometry.__file__)))
    if group=='val':
        from cortex.study import transfer_fit
        transfer_fit.verify(root)
        source['locked'] = digest(root/'transfer/lock.json')
    return source


def source(root,i,r):
    file = root/'development'/f'case_{i:03}.npz'
    require(not file.is_symlink() and digest(file)==r['cache'],'Different source artifact')
    with np.load(file,allow_pickle=False) as z:
        raw,labels = z['volume'],z['labels']
        require(str(z['source'])==r['sha256'] and str(z['atlas'])==anatomy.MODEL_DIGEST and
                hashlib.sha256(np.ascontiguousarray(raw)).hexdigest()==r['pixel'],'Original scan mismatch')
    return raw,labels


def create(root,i,r,file,models):
    raw,labels = source(root,i,r)
    geometry.qc(raw,labels,np.eye(4))
    processed = enc.prepare(raw,labels,np.eye(4))
    result = enc.encode(processed,models)
    with fit.load_array(root/'tensors',i,r) as z:
        require(np.allclose(z['ratios'],result['tissues'].mean((1,2,3)),atol=1e-6,rtol=0.),
                'Anatomical integral changed')
    with file.with_suffix('.tmp').open('wb') as f:
        np.savez_compressed(f,**result)
    file.with_suffix('.tmp').replace(file)
    return dict(i=i,source=r['cache'],sha=digest(file),coverage=processed['coverage'],
                spacing=processed['spacing'],relative_mass_error=processed['relative_mass_error'])


def inspect(root,group,weights=None):
    out = root/'transfer'/group
    private(out)
    method = signature(root,group)
    stamp = out/'method.json'
    if not stamp.exists():
        require(weights is not None,'Missing transfer features')
        write_json(stamp,method)
    require(read(stamp)==method,'Stale feature calculation')
    roster = [(i,r) for i,r in enumerate(fit.manifest(root/'tensors')) if r['split']==group]
    require(len(roster)==(32 if group=='train' else 11),'Invalid feature denominator')
    entries = []
    models = None
    for i,r in roster:
        start = time.monotonic()
        path = out/f'{i:03}.npz'
        record = path.with_suffix('.json')
        if not record.exists():
            require(weights is not None,'Missing encoding')
            if models is None:
                models = enc.load(weights)
            row = create(root,i,r,path,models)
            write_json(record,row)
        entry = read(record)
        require(entry['i']==i and entry['source']==r['cache'] and entry['sha']==digest(path) and
                all(entry['coverage'][k]==r['coverage'][k] for k in ('acquired','brain','covered')),
                'Encoding or coverage mismatch')
        entries.append(entry)
        if weights is not None:
            print(f'WHV-T1 {group} · {len(entries)}/{len(roster)} · {time.monotonic()-start:.1f} s',flush=True)
    index = dict(method=method,records=entries)
    require(method==signature(root,group),'Preparation changed')
    if weights is not None and not (out/'index.json').exists():
        write_json(out/'index.json',index)
    require(index==read(out/'index.json'),'Changed transfer index')
    return entries


def load(root,group,entry):
    path = root/'transfer'/group/('%03d.npz'%entry['i'])
    require(digest(path)==entry['sha'],'Changed features')
    with np.load(path,allow_pickle=False) as ar:
        result = {k:ar[k] for k in ar.files}
    require(set(result)=={'mask','tissues','K','K0','grid'} and
            result['mask'].shape==enc.SIZE and result['mask'].dtype==bool and
            result['tissues'].shape==(8,*enc.FINAL) and
            result['K'].shape==result['K0'].shape==(64,*enc.FINAL) and
            all(np.isfinite(v).all() for v in result.values()),'Malformed transfer features')
    return result


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('group',choices=('train','val'))
    cli.add_argument('weights',type=Path)
    args = cli.parse_args()
    torch.set_num_threads(2)
    inspect(args.root,args.group,args.weights)
