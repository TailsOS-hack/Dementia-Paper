"""Build normalized arrays in the private study directory, without patient keys."""
from pathlib import Path
import time
import json
import argparse
import os
import numpy as np
from cortex.geometry import prepare, CHANNELS
from cortex.study.prepare import digest, require
from cortex import geometry


def private(out):
    os.umask(0o077)
    require(not out.resolve().is_relative_to(Path(__file__).resolve().parents[2]),
            'Research data must stay outside the checkout')
    out.mkdir(exist_ok=True, parents=True, mode=0o700)


def write_json(path, obj):
    temp = path.with_suffix('.next')
    temp.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + '\n')
    temp.replace(path)


def write_case(src, dest):
    with np.load(src, allow_pickle=False) as sample:
        p = prepare(sample['volume'], sample['labels'], study=True)
    with dest.with_suffix('.tmp').open('wb') as f:
        np.savez(f, x=p.features, native=p.native, bg=p.outside, ratios=p.regions,
                 grid=p.projector.grid, coverage=json.dumps(p.coverage),
                 metrics=json.dumps(p.metrics), source=digest(src), version=digest(Path(geometry.__file__)))
    dest.with_suffix('.tmp').replace(dest)


def main(root, out, watch=False):
    private(out)
    version = digest(Path(geometry.__file__))
    for i in range(43):
        src = root / f'case_{i:03}.npz'
        dest = out / src.name
        until = time.monotonic() + 7200
        while watch and not src.exists() and time.monotonic() < until:
            time.sleep(5)
        if not dest.exists():
            write_case(src, dest)
        with np.load(dest, allow_pickle=False) as a:
            require(str(a['version']) == version and str(a['source']) == digest(src),
                    'Input or method changed. Use a new output directory.')
        print(f'Coverage and quality checks passed {i+1}/43', flush=True)
    while watch and not (root / 'index.json').exists() and time.monotonic() < until:
        time.sleep(1)
    records = json.loads((root / 'index.json').read_text())
    require(len(records) == 43, 'Invalid development index')
    for i, row in enumerate(records):
        dest = out / f'case_{i:03}.npz'
        with np.load(dest, allow_pickle=False) as a:
            require(row['cache'] == str(a['source']), 'Invalid cache linkage')
            row['coverage'] = json.loads(str(a['coverage']))
            row['metrics'] = json.loads(str(a['metrics']))
        row['tensor'] = digest(dest)
    write_json(out / 'index.json', dict(participants=records, geometry=version, channels=CHANNELS))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('input', type=Path)
    cli.add_argument('output', type=Path)
    cli.add_argument('--watch', action='store_true', help='Process each file as preparation finishes')
    args = cli.parse_args()
    main(args.input, args.output, args.watch)
