"""WHV-L17. Test revised spatial explanations with matched local interventions."""
from __future__ import annotations

import argparse
import io
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter
import torch

from cortex.study import (center_explain as explain, center_statistics as stats,
                          group_report as bootstrap, reconciled_audit as evidence,
                          reconciled_lock as seal, reconciled_report as report)
from cortex.study.brainlat_release import packed, store
from cortex.study.cache import private
from cortex.study.overlap import read
from cortex.study.prepare import digest, require


OUT = report.OUT+'/fields'
ARMS = ('E','V','AdaptiveE','AdaptiveV')
VARIANTS = ('all','intensity')
FIELDS = ('high','random','low','relative','vs_low','absolute','dose','matched_dose')
SEED = 170039
REPS = 10_000


def identity(root):
    return dict(analysis=evidence.validated(root), method=seal.identity(root), seed=SEED, reps=REPS,
                code=digest(Path(__file__)), dependencies={m.__name__:digest(Path(m.__file__))
                for m in (explain, explain.xi, stats, bootstrap, seal, evidence, report)})


def heads(root, rows, proof, cuts):
    d = seal.fit.folder(root,False)
    result = {}
    for mask in (3,5,6):
        models = seal.predictors(d,rows,proof,mask,ARMS)
        result[str(mask)] = {name:explain.Predictor(items,name[-1],cuts[str(mask)]['models'][name])
                             for name,items in models.items()}
    return result


def capture(root, model, index, row, expected):
    x = seal.fit.base.tensor(root,row)
    blurred = gaussian_filter(x,(0,1.5,1.5,1.5),mode='constant',cval=0.)
    data, grids = {}, []
    for arm in ARMS:
        item, signed = explain.inspect(model[arm],x,expected[arm],731003+index,blurred)
        require(signed is not None and signed.shape == (64,64,64) and np.isfinite(signed).all() and
                item['map']['parity'] <= 1e-6 and item['map']['error'] <= 1e-6,
                'Unsupported or inconsistent spatial explanation')
        data[arm] = item
        grids.append(signed)
    buf = io.BytesIO()
    np.save(buf,np.stack(grids),allow_pickle=False)
    return data,buf.getvalue()


def prepare(root, rows, raw, cuts, proof):
    models = heads(root,rows,proof,cuts)
    directory = root/OUT
    records, hashes = [], []
    for i,r in enumerate(rows):
        f = directory/f'{i:03}.npy'
        receipt = f.with_suffix('.json')
        require(not f.is_symlink() and not receipt.is_symlink(),'Linked map')
        if not r['accepted']:
            require(not f.exists() and not receipt.exists() and all(not z for z in raw[i].values()),
                    'Excluded scan received a field')
            records.append(None)
            hashes.append(None)
            continue
        mask = str(7 ^ seal.design.group_key(r['origin']['center']))
        expected = {k:raw[i][mask][k] for k in ARMS}
        if not receipt.exists():
            details, buf = capture(root,models[mask],i,r,expected)
            store(f,buf)
            store(receipt,packed(dict(models=details,array=digest(f), index=i, mask=mask,
                                      tensor=r['tensor'],prediction=expected)))
        value = read(receipt)
        require(value['mask'] == mask and value['tensor'] == r['tensor'] and value['array'] == digest(f)
                and value['index'] == i and value['prediction'] == expected and
                set(value['models']) == set(ARMS), 'Field inputs or outputs changed')
        records.append(value['models'])
        hashes.append(digest(receipt))
        if (i+1)%15 == 0:
            print('L17 · 3D maps and interventions',i+1,'of',len(rows),flush=True)
    return records,hashes


def summarize(rows, observations, reps=REPS):
    require(len(rows) == len(observations) and
            all(r['accepted'] == (d is not None) for r,d in zip(rows,observations,strict=True)),
            'Missing record disposition')
    rng = np.random.Generator(np.random.PCG64(SEED))
    groups, counts, support = {}, {}, {}
    for g in report.GROUPS:
        ids = [i for i,r in enumerate(rows) if r['origin']['center'] == g]
        y = np.array([rows[i]['origin']['y'] for i in ids],int)
        counts[g] = dict(n=len(ids), available=sum(rows[i]['accepted'] for i in ids))
        w = bootstrap.draws(rng,y,reps)
        groups[g] = {}
        support[g] = {}
        for arm in ARMS:
            edits = [observations[i][arm]['edit'] if observations[i] else None for i in ids]
            ok = np.array([e is not None for e in edits])
            support[g][arm] = int(ok.sum())
            total = w[:,ok].sum(1)
            output = {}
            for k in VARIANTS:
                for metric in FIELDS:
                    x = np.array([v[k][metric] for v in edits if v is not None],float)
                    require(np.isfinite(x).all(), 'Nonfinite intervention effect')
                    output[k+'_'+metric] = stats.ratio((w[:,ok]*x).sum(1),total)
            groups[g][arm] = output
    means = stats.average(groups,report.GROUPS)
    return dict(counts=counts,support=support,
                models=stats.summarize(means,comparisons=())['models'])


def run(root):
    torch.set_num_threads(2)
    d = root/OUT
    require(not d.is_symlink(),'Linked spatial output')
    private(d)
    stamp = identity(root)
    store(d/'method.json',packed(stamp))
    rows,raw,cuts,proofs = seal.verify(root)
    records,hashes = prepare(root,rows,raw,cuts,proofs[0])
    summary = summarize(rows,records)
    require(identity(root) == stamp, 'Changing evidence during attribution')
    store(d/'summary.json',packed(dict(method=stamp,summary=summary,receipts=hashes)))
    print('Spatial effects computed. Repeat-model checks required.')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    run(cli.parse_args().root)
