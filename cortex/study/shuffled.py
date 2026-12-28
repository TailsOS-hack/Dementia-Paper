"""Label-permutation control only. Never eligible for model selection or release."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import torch
import numpy as np

from cortex.inference import Ensemble
from cortex.networks import SEEDS
from cortex.study.cache import private, write_json
from cortex.study.fit import Partition, run_fit
from cortex.study.freeze import verify_lock
from cortex.study.prepare import digest,require


def shuffle(data):
    perm=np.random.default_rng(22931).permutation(len(data.y))
    require(data.folds is not None and len(perm)==32,'Training partition required')
    data.y=data.y[perm].clone()
    return perm


def control(source,run,out):
    private(out)
    torch.set_num_threads(4)
    lock=verify_lock(source,run)
    arm=lock['candidate']
    path=out/'permuted.pt'
    card=out/'permuted.json'
    require(not card.exists(),'Permutation control already completed')
    data=Partition(source,arm,'train')
    y=data.y.numpy().copy()
    order=shuffle(data)
    require(np.sum(data.y.numpy()!=y)>0 and np.array_equal(np.sort(y),np.sort(data.y.numpy())),
            'Invalid permutation')
    records=[]
    states=[]
    for seed in SEEDS:
        model,rec=run_fit(data,seed,-1,'cpu')
        records.append(rec)
        states.append(model.state_dict())
        print('Permutation control',arm,seed,'complete',flush=True)
    torch.save(states,path)
    write_json(card,dict(arm=arm,seed=22931,order=order.tolist(),lock=digest(run/'lock.json'),
                         code=digest(Path(__file__)),hash=digest(path),records=records))


def load_control(source,run,out):
    from cortex.networks import make_model
    lock=verify_lock(source,run)
    arm=lock['candidate']
    path=out/'permuted.pt'
    rec=json.loads((out/'permuted.json').read_text())
    require(rec['lock']==digest(run/'lock.json') and rec['code']==digest(Path(__file__))
            and rec['arm']==arm and rec['hash']==digest(path),'Permutation control changed')
    nets=[]
    for state in torch.load(path,map_location='cpu',weights_only=True):
        model=make_model(arm)
        model.load_state_dict(state,strict=True)
        nets.append(model)
    return Ensemble(arm,nets,lock['arms'][arm]['calibration'],'permutation-control')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for k in ('source','run','out'):
        cli.add_argument(k,type=Path)
    a=cli.parse_args()
    control(a.source,a.run,a.out)
