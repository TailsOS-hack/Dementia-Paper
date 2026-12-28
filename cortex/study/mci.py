"""Secondary prediction-only analysis. Do not open any historical binary test scan."""
from __future__ import annotations
from pathlib import Path
import argparse
import json
import hashlib
import time

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi
from scipy.stats import spearmanr
import torch

from cortex.inference import Ensemble
from cortex.scan import analyze
from cortex.study.cache import private, write_json
from cortex.study.prepare import digest, require, read_rows
from cortex.study.statistics import mci_summary
from cortex.study.freeze import verify_lock
from cortex.study.harmony_prepare import volume

ARMS=('A','B','C','D','E')


def candidates(root):
    """Cross-check the two releases and the two historical prediction-only rosters."""
    harvard=root/'dataverse_29352'
    h=json.loads((harvard/'acquisition.json').read_text())
    require(h['dataset_doi']=='10.7910/DVN/29352' and h['dataset_version']=='2.0'
            and h['license']=='CC0-1.0','Review Harvard version and rights')
    hrows=json.loads((harvard/'scan_manifest.json').read_text())
    expected={r['provider_subject_id']:r for r in hrows if r['modality']=='structural' and
              r['diagnosis']=='aMCI' and r['provider_individual_file_md5_matched']}
    table=read_rows(root/'clinical_harvard29352_v1/subjects_private.csv')
    out=[]
    for r in table:
        if r['diagnosis']!='MCI':
            continue
        require(r['provider_group']=='MCI' and r['status']=='processed','Unverified Harvard group')
        release=expected[r['provider_subject_id']]
        p=harvard/'structural_extracted'/Path(r['source']).name
        out.append(('Harvard',r['provider_subject_key'],p,release['sha256']))
    require(len(expected)==len(out)==10,'Unexpected Harvard MCI count')
    op=root/'openneuro_ds007561_v1'
    info=json.loads((op/'dataset_description.json').read_text())
    require(info['DatasetDOI']=='doi:10.18112/openneuro.ds007561.v1.0.0' and
            info['License']=='CC0','Review OpenNeuro release and rights')
    from csv import DictReader
    with (op/'participants.tsv').open() as f:
        participants=list(DictReader(f,delimiter='\t'))
    expected={s['path']:s['expected_sha256'] for s in
              json.loads((op/'source_inventory.json').read_text())['files']}
    ix=read_rows(root/'clinical_t1_preprocessed_v1/clinical_slices.csv')
    previously={s['subject_id'] for s in ix if s['cohort']=='openneuro_ds007561' and s['diagnosis']=='MCI'}
    for r in participants:
        if r['diagnosis']!='MCI':
            continue
        person=r['participant_id']
        require(person in previously and Path(person).name==person,'Unknown MCI identity')
        files=list((op/person).rglob('*T1w.nii.gz'))
        require(len(files)==1,'Ambiguous OpenNeuro T1 linkage')
        out.append(('OpenNeuro',person,files[0],expected[str(files[0].relative_to(op))]))
    require(len(out)==15 and len({(s,p) for s,p,_,_ in out})==15 and
            len({h for _,_,_,h in out})==15,'Duplicate or missing MCI record')
    for site,_,path,wanted in out:
        require(path.resolve().is_relative_to(root.resolve()) and not path.is_symlink()
                and digest(path)==wanted,'MCI file integrity failed')
        yield site,path,wanted


def preprocess(root,source,out):
    private(out)
    metadata=json.loads((source/'index.json').read_text())
    previous={r['sha256'] for r in metadata['participants']}
    pixels={r['pixel'] for r in metadata['participants']}
    rows=[]
    for i,(site,path,wanted) in enumerate(candidates(root)):
        start=time.monotonic()
        require(wanted not in previous,'Training file overlap')
        raw,matrix=volume(path)
        canon=nib.as_closest_canonical(nib.load(path))
        pixel=hashlib.sha256(np.ascontiguousarray(canon.get_fdata(dtype=np.float32).T)).hexdigest()
        require(pixel not in pixels,'Pixel overlap')
        pixels.add(pixel)
        status=out/f'{i:02}.json'
        cache=out/f'{i:02}.npz'
        if status.exists():
            r=json.loads(status.read_text())
            require(r['sha256']==wanted and (not r['accepted'] or digest(cache)==r['cache']),
                    'Unverified MCI cache')
        else:
            r=dict(source=site,accepted=False,sha256=wanted)
            try:
                structures,case=analyze(raw,matrix)
                with cache.with_suffix('.tmp').open('wb') as f:
                    np.savez_compressed(f,x=case.features,grid=case.projector.grid)
                cache.with_suffix('.tmp').replace(cache)
                r.update(accepted=True,coverage=case.coverage,cache=digest(cache))
                del structures,case
            except ValueError as exc:
                r.update(failure=str(exc)[:200])
            write_json(status,r)
        rows.append(r)
        print(f'MCI preparation {i+1}/15 · {sum(i["accepted"] for i in rows)} supported · '
              f'{time.monotonic()-start:.1f} s',flush=True)
    write_json(out/'index.json',dict(scans=rows,method=digest(Path(__file__)),data=digest(source/'index.json')))


def score_mci(source,run,out):
    torch.set_num_threads(4)
    lock=verify_lock(source,run)
    index=json.loads((out/'index.json').read_text())
    require(index['data']==digest(source/'index.json') and index['method']==digest(Path(__file__)),
            'Review changed input manifest or code')
    rows=index['scans']
    require(len(rows)==15,'MCI roster changed')
    summary={}
    for arm in ARMS:
        net=Ensemble.load(run/'frozen'/f'{arm}.pt',lock['arms'][arm]['sha256'])
        for i,r in enumerate(rows):
            if not r['accepted']:
                continue
            path=out/f'{i:02}.npz'
            require(digest(path)==r['cache'],'MCI tensor changed')
            with np.load(path,allow_pickle=False) as f:
                base=f['x']
            x=base if arm=='E' else base[:1]
            e=net.explain(x)
            mask=base[1]>.1
            raw=e.target('AD')
            support=e.display(mask,'AD')
            noisy=x.copy()
            noisy[0]+=np.random.default_rng(140+i).normal(0,.04,mask.shape)*(base[1]>0)
            q=net.explain(noisy)
            comparison=q.target('AD')
            rank=None
            if support is not None and q.display(mask,'AD') is not None:
                a,b=raw[mask],comparison[mask]
                if np.ptp(a)>0 and np.ptp(b)>0:
                    rank=float(spearmanr(a,b).statistic)
            r[arm]=dict(p=e.probability,above=e.called_ad,ad_map=support is not None,
                        stability=rank,parity=e.error)
            np.savez_compressed(out/f'map_{arm}_{i:02}.npz',signed=e.signed)
    for site in ('Harvard','OpenNeuro'):
        local=[r for r in rows if r['source']==site]
        ss={}
        for arm in ARMS:
            scores=[r[arm]['p'] if r['accepted'] else np.nan for r in local]
            st=[r[arm]['stability'] for r in local if r['accepted'] and r[arm]['stability'] is not None]
            ss[arm]=mci_summary(scores,lock['arms'][arm]['calibration']['threshold'])
            ss[arm].update(maps=sum(r['accepted'] and r[arm]['ad_map'] for r in local),
                           stability_n=len(st),stability_median=float(np.median(st)) if st else None)
        diffs=[r['B']['p']-r['A']['p'] for r in local if r['accepted']]
        ss['paired_shift_B_A']=float(np.median(diffs)) if diffs else None
        summary[site]=ss
    write_json(out/'predictions.json',dict(scans=rows,aggregate=summary,lock=digest(run/'lock.json')))
    print('Secondary MCI scoring complete. No binary accuracy calculated.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['prepare','score'])
    parser.add_argument('source',type=Path,help='Private Besga tensor directory')
    parser.add_argument('out',type=Path)
    parser.add_argument('input',type=Path,help='Private data root for prepare or locked run for score')
    args=parser.parse_args()
    if args.mode=='prepare':
        preprocess(args.input,args.source,args.out)
    else:
        score_mci(args.source,args.input,args.out)
