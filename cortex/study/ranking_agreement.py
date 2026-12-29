"""Post hoc P4 agreement check after noticing equal mean concordances.

Use the original five-year comparison only. Return only aggregate counts.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from cortex.study import age_rank_certificate as cert, matched_ranking as p4
from cortex.study import paired_ranking as p3, freeze, fit
from cortex.study.overlap import read
from cortex.study.prepare import digest, require


NAMES=('A','B','E','regional','regional_only','spatial_only')


def compare(votes,reference):
    columns=reference['columns']
    values=reference['groups']['5']
    n=values['pairs']
    scores=values['all_pairs']['estimate']
    require(len(set(columns))==len(columns)==len(scores) and
            set(NAMES)<=set(columns) and set(votes)==set(NAMES) and
            type(n) is int and n>0,'Incomplete agreement controls')
    results={}
    for k in NAMES:
        z=votes[k]
        require(z.shape==(n,) and np.isin(z,[0.,.5,1.]).all(),'Invalid votes')
        lookup=columns.index(k)
        require(float(z.mean())==scores[lookup],'Original mean differs')
        results[k]=dict(higher=int((z==1).sum()),tied=int((z==.5).sum()),
                        lower=int((z==0).sum()),disagree_E=int((z!=votes['E']).sum()))
    return results


def replay(root):
    review=root/cert.FOLDER/'summary.json'
    proof=read(review)
    signature=cert.method(root)
    before=digest(review)
    require(proof['method']==signature and proof['controls']==1386 and
            proof['age']['checked']==231 and proof['complete']==9,'Earlier review required')
    path,data,work,_,y=p4.setup(root)
    models=read(path/'proof.json')
    axial,device,checks=p4.verified_p3(root)
    matrix={key:fit.Partition(root/'tensors',key,'train') for key in ('A','B')}
    require(all(c.ids==data.ids and torch.equal(c.x,data.x[:,:1])
                and torch.equal(c.y,data.y) for c in matrix.values()),'Axial inputs differ')
    tissue=freeze.features(root/'tensors',fit.manifest(root/'tensors'),'train')['regional']
    all_votes={k:[] for k in NAMES}
    require(len(work)==48 and len(models)==144,'Wrong matching group')
    for k,pair,_,_ in work:
        logits={key:[] for key in NAMES if key!='regional'}
        for seed in p4.networks.SEEDS:
            v,record=p4.replay(path,k,pair,seed,data,y)
            require(record==models[p3.stem(path,k,'E',seed).name],'3D receipt mismatch')
            for key,values in v.items():
                logits[key].append(values)
            for key,input_data in matrix.items():
                z,record=p3.replay(axial,k,key,seed,input_data,y,pair,device)
                require(record==checks[p3.stem(axial,k,key,seed).name],'Axial receipt mismatch')
                logits[key].append(z)
        for key,items in logits.items():
            require(len(items)==3,'Incomplete ensemble')
            all_votes[key].append(float(p3.vote(np.mean(items,axis=0))))
        all_votes['regional'].append(float(p3.vote(p3.controls(tissue,y,pair))))
    summary=compare({k:np.asarray(v) for k,v in all_votes.items()},read(path/'summary.json')['summary'])
    require(digest(review)==before and signature==cert.method(root),'Review changed')
    cert.base.store.store(review.with_name('agreement.json'),dict(review=before,
                          software=digest(Path(__file__)),pairs=len(work),summary=summary))
    print('Matched ranking agreement checked against the six original estimates.')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    args=cli.parse_args()
    torch.set_num_threads(4)
    replay(args.root)
