"""Rehearse participant pairing and resampling on 436 fabricated records.

No external files, models, diagnoses, volunteer data or study paths are used.
"""
from copy import deepcopy
from unittest.mock import patch

import numpy as np
from test_motion_recheck import fabricated, cuts
from cortex.study import (motion_recheck as verify, motion_report as primary,
                          motion_transfer as extra, motion_penalty as penalty,
                          weight_motion as attention)
from cortex.study.prepare import require


def scenario():
    samples=fabricated(148,missing=[(i,1) for i in range(7)]+[(7,2)])
    rows=samples['R2']
    grid=np.arange(4096,dtype='f').reshape(16,16,16)
    def read(r):
        x=grid if r['condition']=='standard' else np.roll(grid,3,axis=1)
        return dict(signed=x-2400,occ=grid>0,step=1.,signal=x)
    def align(fixed,moving):
        return dict(mask_dice=1.,usable=True,signed=moving['signed'],mask=moving['occ']>.1)
    def measure(first,second):
        a,b=read(first),read(second)
        return dict(registered=True,mask=1.,
                    **verify.agreement(a['signed'][grid>0],b['signed'][grid>0]))
    with patch.object(primary.register,'align',side_effect=align):
        tab,pairs=primary.summarize(rows,.5,read)
    require(tab['n']==148 and tab['total']==436 and tab['triplets']['acquired']==140,'Bad roster')
    verify.same(tab,verify.primary(rows,.5,pairs,measure))
    print('Primary tables and map summaries agree')
    totals={'R2':tab}
    for key,fn in (('R3',extra.matched),('P5',attention.matched),('P6',penalty.compare)):
        table=dict(cutoffs=cuts(key))
        for cond in verify.LEVELS[1:]:
            table[cond]=fn(samples[key],cuts(key),cond)
            checked=verify.supplemental(samples[key],cuts(key),cond,key)
            verify.same(table[cond],checked)
            altered=deepcopy(checked)
            altered['paired']-=1
            try:
                verify.same(table[cond],altered)
            except ValueError:
                continue
            raise ValueError('Missed a wrong denominator')
        totals[key]=table
        print(key,'two contrasts agree, both changed denominators rejected')
    return totals


if __name__=='__main__':
    scenario()
