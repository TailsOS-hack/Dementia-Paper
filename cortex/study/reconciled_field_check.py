"""WHV-L17. Recheck signed derivative maps and local edits using the second fits."""
from __future__ import annotations

import argparse
from math import fsum
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
import torch

from cortex.study import (attribution, center_audit as audit, center_explain as explain,
                          center_map_check as review, group_audit as replay,
                          reconciled_fields as study, reconciled_lock as seal)
from cortex.study.brainlat_release import packed, store
from cortex.study.overlap import read
from cortex.study.prepare import digest, require


ARMS = ('E','V','AdaptiveE','AdaptiveV')
MEASURES = ('high','random','low','relative','vs_low','absolute','dose','matched_dose')


def smoothing(x):
    v = x
    for i in (1,2,3):
        v = gaussian_filter1d(v,1.5,axis=i,mode='constant',cval=0.)
    return v


def controls(x, field, position, detail):
    blocks = attribution.Blocks(x,field)
    high = blocks.highest(.1)
    if high is None:
        require(detail is None, 'Intervention targets invented')
        return []
    require(detail is not None and len(high) == detail['count'] and
            blocks.fraction(high) == detail['fraction'], 'Wrong intervention extent')
    rng = np.random.Generator(np.random.PCG64(731003+position))
    matches = [blocks.control(high,rng,low=j==0) for j in range(5)]
    require(matches[0][1] == detail['low'], 'Wrong low-activation comparison')
    for k,v in detail['random'].items():
        audit.equal(v,fsum(d[k] for _,d in matches[1:])/4)
    masks = []
    for indices in [high,*[p for p,_ in matches]]:
        # Expand the block identifiers without using the primary mask function.
        shape = tuple(s//4 for s in field.shape)
        present = np.zeros(shape,dtype=bool)
        present[np.unravel_index(indices,shape)] = True
        mask = np.kron(present,np.ones((4,4,4),bool))
        require(mask.shape == field.shape and mask.sum() == 64*len(high) and
                (not masks or not np.any(masks[0] & mask)), 'Incorrect or overlapping intervention')
        masks.append(mask)
    return masks


def verify_effect(scores, dose, base, doc):
    require(len(scores) == len(dose) == 6 and all(0 <= p <= 1 for p in scores) and
            all(d >= 0 for d in dose), 'Invalid edit comparison')
    a,b = base-scores[0],base-scores[1]
    reference = base-fsum(scores[2:])/4
    expected = dict(high=a,low=b,random=reference,relative=a-reference,vs_low=a-b,
                    absolute=abs(a)-fsum(abs(base-p) for p in scores[2:])/4,
                    dose=dose[0],matched_dose=fsum(dose[2:])/4)
    require(set(expected) == set(doc), 'Incomplete intervention report')
    for k,v in expected.items():
        review.close(v,doc[k])


@torch.no_grad()
def verify_one(ensemble, policy, x, blurred, index, name, doc, field, raw):
    review.verify_map(doc,name[-1],raw,policy)
    array = torch.from_numpy(x)[None]
    pairs = [m(array,capture=True) for m in ensemble]
    p = audit.scores(raw,policy)[1]
    require(raw == [float(v.item()) for v,h in pairs] and doc['full']['p'] == p,
            'The repeated model scored a different input')
    reference = sum(explain.independent(m,h,p,policy['slope'])
                    for m,(_,h) in zip(ensemble,pairs,strict=True))
    error = float(np.max(np.abs(field-reference)))
    require(error <= 1e-6 and abs(error-doc['map']['error']) <= 1e-12 and
            abs(float(np.abs(reference).max())-doc['map']['peak']) <= 1e-12,
            'Repeated model derivative field does not match')
    masks = controls(x,field,index,doc['edit'])
    for variant, channels in (('intensity',1),('all',10)):
        if not masks:
            break
        values, dose = [], []
        for selected in masks:
            changed = x.copy()
            np.copyto(changed[:channels],blurred[:channels],where=selected[None])
            amount = np.abs(x-changed).sum(dtype=float)
            dose.append(float(amount))
            logits = [float(net(torch.from_numpy(changed)[None]).item()) for net in ensemble]
            values.append(audit.scores(logits,policy)[1])
        verify_effect(values,dose,p,doc['edit'][variant])
    return error,2*len(masks)


def validate_table(rows,records,doc,reps=10_000):
    rng = np.random.Generator(np.random.PCG64(170039))
    names = ('Besga','COB','CLB')
    require(set(doc['models']) == set(ARMS) and set(doc['counts']) == set(doc['support']) == set(names),
            'Changed map population')
    computed = {k:{} for k in ARMS}
    for g in names:
        idx = [i for i,v in enumerate(rows) if v['origin']['center'] == g]
        m = doc['counts'][g]
        require(m == dict(n=len(idx),available=sum(records[i] is not None for i in idx)) and
                set(doc['support'][g]) == set(ARMS), 'Wrong number of maps')
        y = np.asarray([rows[i]['origin']['y'] for i in idx],int)
        w = replay.resample(rng,y,reps)
        for name in ARMS:
            seen = [j for j,i in enumerate(idx) if records[i] and records[i][name]['edit'] is not None]
            require(len(seen) == doc['support'][g][name], 'Changed intervention denominator')
            total = w[seen].sum(axis=0)
            for variant in ('all','intensity'):
                for metric in MEASURES:
                    values = np.zeros(reps+1)
                    for j in seen:
                        value = records[idx[j]][name]['edit'][variant][metric]
                        values += value*w[j]
                    out = audit.quotient(values,total)
                    computed[name].setdefault(variant+'_'+metric,[]).append(out)
    verified = 0
    for arm, summaries in computed.items():
        require(set(doc['models'][arm]) == set(summaries),'Unverified effect estimates')
        for name, parts in summaries.items():
            audit.summary(sum(parts)/len(names),doc['models'][arm][name])
            verified += 1
    return verified


def verify(root):
    torch.set_num_threads(2)
    out = root/study.OUT
    f = out/'summary.json'
    before = digest(f)
    doc = read(f)
    require(doc['method'] == study.identity(root) == read(out/'method.json'),
            'Unverified spatial calculation')
    rows,raw,cuts,proofs = seal.verify(root)
    models = {str(m):seal.predictors(seal.fit.folder(root,True),rows,proofs[1],m,ARMS)
              for m in (3,5,6)}
    records = []
    errors, interventions = [],0
    for i,(r,token) in enumerate(zip(rows,doc['receipts'],strict=True)):
        image = out/f'{i:03}.npy'
        receipt = image.with_suffix('.json')
        if not r['accepted']:
            require(token is None and not image.exists() and not receipt.exists(),
                    'Excluded scan has attribution results')
            records.append(None)
            continue
        require(not receipt.is_symlink() and not image.is_symlink() and digest(receipt) == token,
                'Changed saved attribution')
        value = read(receipt)
        key = str(7-audit.BITS[r['origin']['center']])
        expected = {arm:raw[i][key][arm] for arm in ARMS}
        require(value['index'] == i and value['mask'] == key and value['tensor'] == r['tensor'] and
                value['prediction'] == expected and set(value['models']) == set(ARMS) and
                image.stat().st_size < 8_400_000 and value['array'] == digest(image),
                'Incorrect attribution inputs')
        signals = np.load(image,allow_pickle=False)
        require(signals.shape == (4,64,64,64) and np.isfinite(signals).all(), 'Invalid spatial fields')
        x = seal.fit.base.tensor(root,r)
        blurred = smoothing(x)
        for arm, field in zip(ARMS,signals,strict=True):
            err,n = verify_one(models[key][arm],cuts[key]['models'][arm],x,blurred,i,arm,
                               value['models'][arm],field,expected[arm])
            errors.append(err)
            interventions += n
        records.append(value['models'])
        if (i+1)%15 == 0:
            print('L17 · verified repeat interventions',i+1,'of',len(rows),flush=True)
    checked = validate_table(rows,records,doc['summary'])
    require(before == digest(f) and checked == 64 and
            len(errors) == 4*sum(r['accepted'] for r in rows) and
            interventions == 12*sum(sum(s.values()) for s in doc['summary']['support'].values()),
            'Incomplete attribution audit')
    proof = dict(source=before, verifier=digest(Path(__file__)), estimates=checked, maps=len(errors),
                 effects=interventions, worst_error=max(errors),
                 dependencies={m.__name__:digest(Path(m.__file__)) for m in
                               (audit,explain,attribution,review,replay,seal)})
    store(out/'recheck.json',packed(proof))
    print('Spatial estimates and full intervention replay checked.')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    verify(cli.parse_args().root)
