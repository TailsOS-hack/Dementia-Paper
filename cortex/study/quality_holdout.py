"""WHV-Q1. Check the seal and account for every label before analysis of held-out data."""
from __future__ import annotations
from pathlib import Path
import argparse

from cortex.study import overlap, quality_fit as study
from cortex.study.cache import private, write_json
from cortex.study.overlap import read
from cortex.study.prepare import digest, require


def audit(root):
    lock = study.verify(root)
    path = root/'quality'
    record = read(path/'audit.json')
    require(record['lock']==digest(path/'lock.json') and record['method']==digest(Path(__file__)) and
            record['holdout']==digest(path/'holdout.json'),'Stale quality test set')
    first,second = read(path/'development.json'),read(path/'holdout.json')
    require(len(first)==294 and len(second)==142 and
            not {r['participant'] for r in first}.intersection(r['participant'] for r in second),
            'Unverified partition')
    by_digest = {v['digest']:v for v in first+second}
    ordered = [by_digest[r['digest']] for r in lock['rows']]
    require(all(all(r[k]==v for k,v in ref.items()) for r,ref in zip(ordered,lock['rows'],strict=True)),
            'Test set linkage failure')
    checked = overlap.guard([*study.prior(root),study.fingerprints(ordered)])
    require(checked==1242==record['n'],'Image inventory changed')
    return ordered


def extract_test(root):
    lock = study.verify(root)
    path = root/'quality'
    private(path)
    rows = [v for v in lock['rows'] if v['fold']==-1]
    require(len({r['participant'] for r in rows})==48,'Unexpected evaluation size')
    measurements = study.extract(rows,root/'motion',path/'measurements')
    n = overlap.guard([*study.prior(root),study.fingerprints(read(path/'development.json')),
                       study.fingerprints(measurements)])
    write_json(path/'holdout.json',measurements)
    write_json(path/'audit.json',dict(lock=digest(path/'lock.json'),method=digest(Path(__file__)),
               n=n,holdout=digest(path/'holdout.json')))
    audit(root)
    print(f'Inspected all {n} authorized images including 48 held-out people.')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    extract_test(parser.parse_args().root)
