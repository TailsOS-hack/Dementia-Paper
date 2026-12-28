"""Unlabeled technical-repeat intake. No model, score, diagnosis or tuning."""
from __future__ import annotations
import argparse
from collections import Counter
import json
from pathlib import Path
import time
import nibabel as nib
import numpy as np
from cortex import geometry, scan, anatomy
from cortex.study.harmony_fetch import DOI
from cortex.study.prepare import digest, require
from cortex.study.cache import private, write_json


def audit(root):
    metadata=json.loads((root/'inventory.json').read_text())
    scans=metadata['scans']
    require(metadata['release']==DOI and len(scans)==165,'Version mismatch')
    require(digest(root/'participants.tsv')==metadata['participants'],'Demographics file changed')
    require(len(set(r['digest'] for r in scans))==165,'Duplicated scans')
    require(len({(r['participant'],r['scanner'],r['run']) for r in scans})==165,
            'Repeats are not uniquely keyed.')
    first=Counter(s['participant'] for s in scans if s['run']==1)
    require(len(first)==20 and all(n==6 for n in first.values()),'Baseline missing')
    require(Counter(Counter(s['participant'] for s in scans).values())=={6:11,11:9},'Repeats missing')
    return scans


def volume(path):
    im=nib.load(path)
    require(im.ndim==3 and np.allclose(im.get_qform(),im.get_sform(),atol=.02),
            'Ambiguous release axes')
    # Copy floating-point intensities and the affine only. No header text enters caches.
    v=np.ascontiguousarray(im.get_fdata(dtype=np.float32).transpose(2,1,0))
    return v, im.affine[np.ix_([2,1,0,3],[2,1,0,3])]


def preprocess(root,out):
    private(out)
    scans=audit(root)
    sig=dict(release=digest(root/'inventory.json'),geometry=digest(Path(geometry.__file__)),
             scan=digest(Path(scan.__file__)),atlas=anatomy.MODEL_DIGEST,
             segmentation=digest(Path(anatomy.__file__)),prepare=digest(Path(__file__)))
    if (out/'method.json').exists():
        require(json.loads((out/'method.json').read_text())==sig,'Use a fresh preprocessing cache.')
    else:
        write_json(out/'method.json',sig)
    rows=[]
    for i,item in enumerate(scans):
        status=out/f'{i:03}.json'
        cache=out/f'{i:03}.npz'
        src=root/'images'/item['file']
        require(src.resolve().is_relative_to((root/'images').resolve()) and
                digest(src)==item['digest'],'Source integrity failure')
        if status.exists():
            row=json.loads(status.read_text())
            if row['accepted']:
                require(digest(cache)==row['hash'],'Cache mismatch')
        else:
            start=time.monotonic()
            row=dict(item,accepted=False)
            raw,matrix=volume(src)
            try:
                structures,case=scan.analyze(raw,matrix)
                with cache.with_suffix('.tmp').open('wb') as stream:
                    np.savez_compressed(stream,x=case.features,grid=case.projector.grid)
                cache.with_suffix('.tmp').replace(cache)
                row.update(accepted=True,hash=digest(cache),coverage=case.coverage)
                del case,structures
            except ValueError as exc:
                # Expected technical rejections only. Keep every file in the denominator.
                row['failure']=str(exc)[:200]
            del raw
            row['seconds']=time.monotonic()-start
            write_json(status,row)
        rows.append(row)
        print(f'{i+1}/165 complete · {sum(r["accepted"] for r in rows)} passed · '
              f'{row["seconds"]:.1f} s',flush=True)
    write_json(out/'index.json',{'method':sig,'scans':rows})


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('source',type=Path)
    cli.add_argument('output',type=Path)
    args=cli.parse_args()
    preprocess(args.source,args.output)
