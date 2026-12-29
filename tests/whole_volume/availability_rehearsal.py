"""Rehearse equal and different repetitions with 281 artificial participants."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from cortex.study import availability_report as report
from cortex.study.overlap import read
from cortex.study.prepare import require
from test_center_availability import artificial


def rehearse(root,change):
    rows,raw,cuts,cases=artificial()
    for r in rows:
        r.update(brain_axes=[50,48,60],shape=[72,76,92],mass_error=0.)
    other=deepcopy(raw)
    if change:
        other[0]['6']['B']=[99.]*3
    trial=dict(method=dict(training='artificial'),calibrations=cuts)
    second=dict(trial,calibrations=report.lock.compute(rows,other))
    verification=dict(controls=42,fits={i:dict(weights=i) for i in range(84)})
    trials={root/report.base.train.FOLDER:(trial,verification,rows,raw),
            root/(report.base.train.FOLDER+'-repeat'):(second,verification,rows,other)}
    prior=dict(flow=report.base.flow(rows),
               results=report.base.report.compare(cases,report.CENTERS,10000))
    pair=dict(n=84,scores_equal=raw==other,
              calibrations_equal=trial['calibrations']==second['calibrations'],identical=84)

    def reference(folder,current,source):
        require(folder==root and source==rows,'Wrong artificial source')
        for k in report.CENTERS[1:]:
            current[k]['models']['P1']=cases[k]['models']['P1']

    with patch.object(report.check,'inputs',return_value=({'simulated':True},pair,prior)),\
         patch.object(report.lock,'verify',side_effect=lambda folder,path:trials[path]),\
         patch.object(report.base,'historical',side_effect=reference):
        report.run(root)
        path=root/report.FOLDER/'summary.json'
        record=read(path)
        require(record['repeat_equal'] is not change and (record['repeat'] is None) is not change,
                'Repetition status differs')
        summary=record['summary']
        require(summary['calibration']['5']['imaging']['shortfall']>0 and
                summary['bounds']['planned']['CLB']['models']['E']['width']>0,
                'Missing simulated rejection')
        report.run(root)
        require(read(path)==record,'Report changed on replay')
        return record


if __name__=='__main__':
    torch.set_num_threads(2)
    for change in (False,True):
        with TemporaryDirectory() as folder:
            rehearse(Path(folder),change)
    print('Equal and unequal analytic repetitions completed with artificial upstream records.')
