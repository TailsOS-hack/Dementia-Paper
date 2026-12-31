"""WHV-L18. Paired comparisons, preserving support and unsupported operating points."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from cortex.study import (center_report as clinical, center_statistics as stats,
                          cortical_lock as seal, group_report as groups)
from cortex.study.brainlat_release import packed, store
from cortex.study.cache import private
from cortex.study.prepare import digest, require


SOURCES = ('Besga','COB','CLB')
PAIRS = (('Temporal','Matched'), ('Blank','J'), ('JTemporal','Blank'), ('Comparison','Blank'),
         ('Assignment','Blank'), ('JTemporal','Comparison'), ('JTemporal','Assignment'),
         ('Temporal','JTemporal'), ('Matched','Blank'))
RATES = ('zero_rule_sensitivity','zero_rule_specificity')
SEED, REPS = 180031, 10_000
OUT = Path(seal.data.FOLDER)/'results'


def evaluate(rows,raw,cuts,reps=REPS):
    seal.assignments(rows,raw)
    require(set(v['origin']['center'] for v in rows)==set(SOURCES), 'Unexpected source population')
    rng = np.random.Generator(np.random.PCG64(SEED))
    source,all_cells = {},{}
    for name in SOURCES:
        mask = str(7^seal.design.group_key(name))
        ids = [i for i,v in enumerate(rows) if v['origin']['center']==name]
        require(not set(ids).intersection(i for i,k in cuts[mask]['source']),
                'Calibration used the evaluation source')
        y = np.asarray([rows[i]['origin']['y'] for i in ids],int)
        age = np.asarray([rows[i]['origin']['age'] for i in ids],float)
        draws = groups.draws(rng,y,reps)
        cells,detail = {},{}
        for arm in seal.ALL:
            values = [raw[i][mask].get(arm) for i in ids]
            decoded = clinical.decode(values,cuts[mask]['models'][arm])
            require(np.array_equal(np.isfinite(decoded['raw']),[rows[i]['accepted'] for i in ids]),
                    'Score coverage differs across study arms')
            score,threshold = stats.decision(decoded,'zero')
            require(np.array_equal(score>=threshold,decoded['raw']>=0), 'Changed raw decision')
            cells[arm],detail[arm] = stats.assess(y,age,decoded,draws)
        source[name] = dict(n=len(ids),ad=int(y.sum()),cn=int(len(y)-y.sum()),detail=detail,
                            **stats.summarize(cells,PAIRS))
        all_cells[name] = cells
    overall = stats.average(all_cells,SOURCES)
    for arm in seal.ALL:
        rates = [all_cells[s][arm][r] for s in SOURCES for r in RATES]
        overall[arm]['minimum'] = np.minimum.reduce(rates)
    source['overall'] = stats.summarize(overall,PAIRS)
    return source


def flow(rows):
    n = len(rows)
    qualified = [v for v in rows if v['accepted']]
    before = sum(r['accepted'] or r['stage']=='cortical' for r in rows)
    return dict(planned=n, prior=before, supported=len(qualified), lost=before-len(qualified),
                ad=sum(r['origin']['y'] for r in rows),
                available_ad=sum(r['origin']['y'] for r in qualified))


def identity(root):
    return dict(plan=digest(seal.data.PLAN),code=digest(Path(__file__)),seed=SEED,repetitions=REPS,
                source=[digest(seal.destination(root,k)/'lock.json') for k in (False,True)],
                dependencies={m.__name__:digest(Path(m.__file__)) for m in
                              (seal,groups,clinical,stats)})


def analyze(root):
    torch.set_num_threads(2)
    folder = root/OUT
    require(not folder.is_symlink() and not folder.parent.is_symlink(), 'Linked output')
    private(folder)
    rows,raw,cuts,pooled,_ = seal.verify(root)
    stamp = identity(root)
    result = evaluate(rows,raw,cuts)
    require(stamp==identity(root),'Input changed during paired analysis')
    doc = dict(method=stamp,coverage=flow(rows),pooled=pooled,results=result)
    store(folder/'summary.json',packed(doc))
    print('L18 · recorded paired estimates across three omitted groups and 10,000 resamples.')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    analyze(cli.parse_args().root)
