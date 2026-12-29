"""Entire WHV-L14 calculation on artificial scores. No actual study records or saved output."""
import torch

from test_center_availability import artificial
from cortex.study import rank_endpoint_report as resample, rank_endpoint_audit as verify
from cortex.study.prepare import require


def run():
    torch.set_num_threads(2)
    rows, raw, cuts, models = artificial()
    for item in rows:
        item.update(brain_axes=[50,48,60], shape=[72,76,92], mass_error=0.)
    prior = resample.prior
    original = prior.evaluate(rows, models, cuts)
    clinical = dict(flow=prior.base.flow(rows),
                    results=prior.base.report.compare(models, prior.CENTERS, 10000))
    prior.confirm(original, clinical['results'])
    results = resample.analyze(rows, models, original, clinical)
    compared = verify.validate(rows, raw, cuts, results)
    require(compared == 50, 'Missed a comparison in the full artificial replay')
    print('Artificial check matched all 150 intervals, 100 variances and 50 sign tables.')


if __name__=='__main__':
    run()
