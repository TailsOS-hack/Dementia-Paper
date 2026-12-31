"""WHV-L17. Immutable, integrity-only evidence for the complete T1 inventory."""
from __future__ import annotations

import argparse
from collections import defaultdict
from functools import partial
from itertools import combinations
from pathlib import Path

from cortex.study import (brainlat_audit as initial, brainlat_release as src, center_copies as copies,
                          competing_release as extra, overlap, release_remainder as rem)
from cortex.study.overlap import read
from cortex.study.prepare import digest, require


STORES = ('bl-development', extra.OUTPUT, rem.OUT)
SIZES = (404, 115, 68)
PILOT = 32


def manifests(root):
    rows = (src.roster(root/STORES[0]), extra.roster(root), rem.roster(root))
    require(tuple(map(len,rows)) == SIZES and
            len({r['archive'] for block in rows for r in block}) == sum(SIZES) and
            len({r['key'] for block in rows for r in block}) == sum(SIZES) and
            sum(len(r['paths']) for block in rows for r in block)==1173, 'Different T1 inventory')
    return rows


def identity(root):
    base = root/rem.OUT
    proof = read(base/'received.json')
    require(proof['method'] == rem.signature(root) == read(base/'method.json') and
            len(proof['receipts']) == rem.UNSEEN, 'Unverified extra inputs')
    return dict(analysis='WHV-L17', plan=digest(rem.PLAN), intake=digest(base/'received.json'),
                initial=digest(root/STORES[0]/'audit.json'), extra=digest(root/STORES[1]/'audit.json'),
                earlier=digest(root/'tensors/index.json'), source=digest(Path(__file__)),
                dependencies={m.__name__:digest(Path(m.__file__)) for m in
                              (initial, src, copies, extra, overlap, rem)})


def pairs(records):
    """A T1 alias repeated within one source row is counted only once."""
    occurrences = defaultdict(set)
    for i, row in enumerate(records):
        require(src.ident(row['clean']) and src.ident(row['pixel']) and
                len(row['objects']) in (1,2) and all(map(src.ident, row['objects'])),
                'Incomplete source digests')
        for k in ('clean', 'pixel'):
            occurrences[k,row[k]].add(i)
        for tag in row['objects']:
            occurrences['file',tag].add(i)
    result = defaultdict(set)
    for (kind, value), members in occurrences.items():
        for a,b in combinations(sorted(members), 2):
            result[a,b].add(kind)
    return [dict(pair=[a,b], matches=sorted(tags)) for (a,b),tags in sorted(result.items())]


def earlier_matches(records, past):
    files = {v for v,p in past}
    pixels = {p for v,p in past}
    return [i for i,r in enumerate(records) if files.intersection(r['objects']) or
            r['clean'] in files or r['pixel'] in pixels]


def location(root, item):
    return root/STORES[item['store']]/'images'/f"{item['index']:04}.nii"


def original_inputs(root):
    data = read(root/STORES[0]/'audit.json')
    initial.validate(root, data)
    extra.validate(root)
    return [data['scans'], read(root/STORES[1]/'audit.json')['scans'],
            read(root/rem.OUT/'received.json')['receipts']]


def link(root, rows, base, i, row):
    folder = root/STORES[base]/'images'
    receipt = folder/f'{i:04}.json'
    f = folder/f'{i:04}.nii'
    require(not folder.parent.is_symlink() and not folder.is_symlink()
            and not receipt.is_symlink() and not f.is_symlink() and row['index'] == i,
            'Reordered entry or linked source')
    original = rows[base][i]
    stamp = original['receipt'] if base < 2 else original
    require(digest(receipt) == stamp, 'Changed image receipt')
    proof = src.verify(row, folder)
    require(proof['accepted'] and proof['clean'] == digest(f), 'Unresolved image conflict')
    if base < 2:
        require(original['verified'] and original['files'] == proof['objects'] and
                original['digest'] == proof['clean'] and original['source'] == row['archive'],
                'Older image does not agree')
        pixel = original['pixel']
    else:
        initial.verify_header(f)
        pixel = overlap.pixel(f)
    return dict(store=base, index=i, source=proof['archive'], receipt=stamp,
                objects=proof['objects'], clean=proof['clean'], pixel=pixel)


def scan(root):
    out = root/rem.OUT
    source = identity(root)
    receipts = original_inputs(root)
    all_rows = []
    for ix, rows in enumerate(manifests(root)):
        for i, row in enumerate(rows):
            all_rows.append(link(root, receipts, ix, i, row))
            if len(all_rows) % 50 == 0:
                print('L17 · full inventory',len(all_rows),'of',sum(SIZES),flush=True)
    require(len(all_rows) == sum(SIZES), 'Changed number of files')
    protected = initial.earlier(root)
    require(len(protected) == 2532, 'Different earlier population')
    result = dict(method=source, records=all_rows, matches=pairs(all_rows),
                  earlier=earlier_matches(all_rows,protected))
    src.store(out/'index.json', src.packed(result))
    print('Verified release contents. No prediction made.')


def files(root, rows):
    retained = copies.listing(root)[:PILOT]
    require(len(retained)==PILOT and all(r['pilot'] for r in retained),
            'Unexpected pilot images')
    new = [dict(pilot=False, pixel=v['pixel'], digest=v['clean'], path=location(root,v))
           for v in rows]
    require(len(new)==sum(SIZES) and len({r['path'] for r in new})==len(new),
            'Missing or repeated image path')
    return retained+new


def transformed(root):
    base = root/rem.OUT
    doc = read(base/'index.json')
    require(doc['method'] == identity(root) and pairs(doc['records']) == doc['matches'],
            'Different duplicate report')
    data = files(root,doc['records'])
    summary, flags = copies.screen(partial(copies.raw_file,data), len(data), copies.RAW,True)
    marked = [dict(pair=[i,j], views=views) for (i,j),views in sorted(flags.items())]
    result = dict(source=digest(base/'index.json'), report=summary, flagged=marked)
    src.store(base/'transformed.json', src.packed(result))
    print('Checked canonical and trimmed grids. Independent review required.')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('mode', choices=('scan','transformed'))
    args = cli.parse_args()
    (scan if args.mode == 'scan' else transformed)(args.root)
