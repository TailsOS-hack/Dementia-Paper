"""Compare actual Cortex QC decisions against L8 on artificial tissue fields."""
from __future__ import annotations

import itertools
import numpy as np

from cortex import geometry
from cortex.study import boundary_loss, boundary_check, boundary_study
from cortex.study.prepare import require


def fixture():
    labels = np.zeros((108,108,108),np.uint8)
    for i,k in enumerate((2,3,41,42)):
        labels[4:104,4:104,4+25*i:29+25*i] = k
    for i,k in enumerate((4,43,17,53)):
        labels[42:53,51:70,18+20*i:29+20*i] = k
    intensity = np.zeros(61,np.float32)
    intensity[[2,41]] = 103
    intensity[[3,42]] = 84
    intensity[[4,43]] = 39
    intensity[[17,53]] = 91
    return labels,intensity


def main():
    field,scale = fixture()
    results = []
    for spacing in ((1.,1.,1.),(1.5,1.,.8)):
        transform = np.diag([*spacing,1.])
        for axis,side in itertools.product(range(3),(0,-1)):
            face = np.prod(spacing)/spacing[axis]
            for difference in (-1,0,1):
                count = round(180/face)+difference
                labels = field.copy()
                plane = labels.swapaxes(0,axis)[side]
                i,j = np.unravel_index(np.arange(count),(18,18))
                plane[i+7,j+17] = 16
                try:
                    geometry.qc(scale[labels],labels,transform)
                    accepted = True
                except ValueError as problem:
                    require(str(problem)==boundary_study.REASON,'Unexpected simulation failure')
                    accepted = False
                reading = boundary_loss.measure(labels,transform,accepted)
                n = boundary_check.record(reading)
                require(n==(24 if accepted else 6) and len(reading['flagged'])==int(not accepted),
                        'Incorrect face warning')
                results.append(reading)
    data = boundary_loss.summarize(results)
    boundary_check.challenge(results,data)
    require(data['examined']==36 and data['failed']>0 and data['accepted']>0, 'Missing boundary outcome')
    print('Actual QC agreed on all',len(results),'synthetic fields, including',data['failed'],
          'warnings. Verified',sum(k['crops'] for k in data['challenges']),'fixed-label cuts.')


if __name__=='__main__':
    main()
