"""WHV-L17. Verify the additional flags and show they cannot enter either analysis."""
from __future__ import annotations

import argparse
from collections import Counter
import filecmp
from math import comb
from pathlib import Path

import nibabel as nib
import numpy as np

from cortex.study import (brainlat_prepare as prepared, brainlat_release as src,
                          release_integrity as source, release_recheck as strict,
                          release_remainder as rem, release_projection as repeat)
from cortex.study import release_arithmetic as arithmetic
from cortex.study.overlap import read
from cortex.study.prepare import digest, require


RECEIPT = 'reviewed.json'


def assess(entries, pairs, flagged, included, skip=32):
    """Every extra pair must be disjoint from the clinical, competing and pilot groups."""
    direct = {tuple(z['pair']) for z in pairs}
    holds = [set(g) for g in strict.exclude(entries,pairs)]
    used = set()
    extras = []
    for flag in flagged:
        a,b = (k-skip for k in flag['pair'])
        require(0 <= a < b < len(entries) and a not in used and b not in used,
                'Pilot or overlapping match requires further review')
        used.update((a,b))
        if (a,b) in direct:
            require(flag['views'] == ['full','trimmed'], 'Exact copy missing in either view')
            direct.remove((a,b))
            continue
        left,right = entries[a],entries[b]
        require(flag['views'] in (['full'],['full','trimmed']) and
                left['pixel'] != right['pixel'] and left['clean'] != right['clean'] and
                left['source'] != right['source'] and
                not set(left['objects']).intersection(right['objects']) and
                {left['store'],right['store']} == {0,2}, 'Unexpected transformed match')
        for v in (left,right):
            require((v['store'],v['index']) not in included, 'New match inside a planned analysis')
            holds[v['store']].add(v['index'])
        extras.append(dict(pair=[a,b],views=flag['views']))
    require(not direct and extras and sum(map(len,holds)) == len(used),
            'Missing exact comparison or unaccounted endpoint')
    return [sorted(k) for k in holds],extras


def membership(root):
    origins = [o for o in prepared.origins(root) if o['center'] != 'Besga']
    selected = {(0,o['index']) for o in origins}
    planned = {(1,r['index']) for r in source.extra.roster(root)}
    require(len(selected)==len(origins)==249 and len(planned)==115 and
            all(0<=i<404 for group,i in selected), 'Missing assignment from a planned sample')
    return selected | planned


def physical(left,right,views):
    """Compare geometry locally. No origins or other header values enter the report."""
    require(np.allclose(left.affine,right.affine,rtol=0,atol=.001) and
            left.shape == right.shape, 'Different physical frames require review')
    a,b = [np.ascontiguousarray(im.get_fdata(dtype=np.float32).T) for im in (left,right)]
    x,y = repeat.interior(a),repeat.interior(b)
    v = repeat.direct(a,b)
    require(v['equal'] < v['total'] and v['distance'] <= repeat.LIMIT and 'full' in views,
            'Numerical relationship is unresolved')
    trimmed = repeat.direct(x,y) if x.shape==y.shape else None
    flagged = trimmed is not None and trimmed['distance']<=repeat.LIMIT
    require(flagged == ('trimmed' in views),'Trimmed pair did not confirm')
    margin = None
    if trimmed is not None and not flagged:
        margin = arithmetic.verify(a,b,x,y)
    return dict(full=v,trimmed=trimmed,margin=margin)


def evidence(root,entries,extra):
    detail = []
    second = read(root/rem.OUT/'second-search.json')['report']
    for row in extra:
        a,b = (entries[i] for i in row['pair'])
        images = [nib.as_closest_canonical(strict.previous.verify_header(source.location(root,v)))
                  for v in (a,b)]
        result = physical(*images,row['views'])
        arithmetic.recorded(result,row,second)
        detail.append(dict(**row,**result))
    return detail


def previous(root,entries,pairs):
    old = strict.previous.earlier(root)
    known = {d for a,b in old for d in (a,b)}
    require(len(old)==2532 and all(not known.intersection(r['objects']+[r['clean'],r['pixel']])
                                   for r in entries), 'Overlap with earlier scans')
    for row in pairs:
        a,b = [entries[i] for i in row['pair']]
        x,y = (source.location(root,r) for r in (a,b))
        require(a['source'] != b['source'] and not x.samefile(y) and
                filecmp.cmp(x,y,shallow=False) == ('clean' in row['matches']),
                'Direct file evidence changed')


def version(root):
    f = root/rem.OUT/'second-search.json'
    require(not f.is_symlink(), 'Linked second search')
    return dict(search=repeat.identity(root), source=digest(f), code=digest(Path(__file__)),
                membership=digest(Path(prepared.__file__)), prior=digest(Path(strict.__file__)),
                supplement=digest(Path(arithmetic.__file__)),
                clarification=digest(rem.PLAN.with_name('release-margin.md')))


def inputs(root):
    base = root/rem.OUT
    method = version(root)
    second = read(base/'second-search.json')
    first = read(base/'transformed.json')
    study = read(base/'index.json')
    require(second['method'] == method['search'] and first['source'] == digest(base/'index.json')
            and study['method'] == source.identity(root) and not study['earlier'] and
            second['report']['images']==619 and second['report']['possible']==comb(619,2),
            'Different numerical review inputs')
    repeat.compare(first,second['report'])
    entries = study['records']
    require(len(entries)==587 and Counter(r['store'] for r in entries)=={0:404,1:115,2:68},
            'Incomplete release data')
    for k,rows in enumerate(source.manifests(root)):
        subset = [e for e in entries if e['store'] == k]
        require([r['archive'] for r in rows] == [v['source'] for v in subset] and
                [v['index'] for v in subset] == list(range(len(rows))), 'Altered source order')
    pairs = strict.literal(entries)
    require(pairs == study['matches'], 'Full enumeration disagrees')
    held, extra = assess(entries,pairs,first['flagged'],membership(root))
    return method,entries,pairs,held,extra


def verified(root):
    f = root/rem.OUT/RECEIPT
    require(not f.is_symlink(), 'Linked review')
    doc = read(f)
    stamp,entries,pairs,held,extra = inputs(root)
    require(doc['method']==stamp and doc['checked']==len(entries) and
            doc['comparisons']==comb(587,2) and doc['exact']==len(pairs) and
            doc['unavailable']==held and len(doc['extra'])==len(extra),
            'Inconsistent resolution')
    second = read(root/rem.OUT/'second-search.json')['report']
    for item,flag in zip(doc['extra'],extra,strict=True):
        arithmetic.recorded(item,flag,second)
        require(all(item[k]==v for k,v in flag.items()) and
                item['full']['equal'] < item['full']['total'] and
                0 <= item['full']['distance'] <= repeat.LIMIT,
                'Unverified additional pair')
    return [frozenset(v) for v in held]


def review(root):
    stamp,entries,pairs,held,extra = inputs(root)
    strict.compare_records(root,entries)
    previous(root,entries,pairs)
    checks = evidence(root,entries,extra)
    require(stamp == version(root), 'Changed source between comparisons')
    receipt = dict(method=stamp,checked=len(entries),comparisons=comb(len(entries),2),
                   exact=len(pairs),unavailable=held,extra=checks)
    src.store(root/rem.OUT/RECEIPT,src.packed(receipt))
    verified(root)
    print('L17 · release review complete. Additional flags outside both analysis samples.')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    review(cli.parse_args().root)
