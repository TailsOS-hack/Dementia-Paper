"""WHV-L17. Second same-grid search with separate lower bounds and arithmetic."""
from __future__ import annotations

import argparse
from collections import defaultdict
from itertools import combinations
from math import comb, sqrt
from pathlib import Path

import numpy as np

from cortex.study import release_recheck as original, release_integrity as source
from cortex.study.brainlat_release import packed, store
from cortex.study.overlap import read
from cortex.study.prepare import digest, require


BOX = (5,9,7)
LIMIT = .002
BUFFER = 5.e-9
VIEWS = ('full','trimmed')
PLAN = original.rem.PLAN.with_name('release-flags.md')


def interior(x):
    """Find the bounding box using three separate projections onto array axes."""
    active = x != x[0,0,0]
    limits = []
    for axis in (0,1,2):
        a = np.flatnonzero(active.any(axis=tuple(i for i in range(3) if i != axis)))
        require(len(a)>0, 'Constant array')
        limits.append(slice(a[0],a[-1]+1))
    return x[tuple(limits)]


def project(x, size=BOX):
    """Disjoint complete boxes. Discard residual margins only in this lower bound."""
    require(x.ndim == 3 and np.isfinite(x).all() and len(size)==3 and
            all(type(k) is int and k>0 for k in size), 'Invalid projection')
    cells = [n//k for n,k in zip(x.shape,size,strict=True)]
    offsets = [(n%k)//2 for n,k in zip(x.shape,size,strict=True)]
    part = x[tuple(slice(i,i+k*n) for i,k,n in zip(offsets,size,cells,strict=True))]
    count = int(np.prod(size))
    scale = float(x.std(dtype=np.float64))
    require(np.isfinite(scale) and scale>0, 'No variation in T1')
    parts = tuple(v for pair in zip(cells,size,strict=True) for v in pair)
    sums = part.reshape(parts).sum((1,3,5),dtype=np.float64)
    vec = ((sums-x.mean(dtype=np.float64)*count)/(scale*sqrt(x.size*count))).ravel()
    require(np.sum(vec**2)<=1+BUFFER, 'Excess projected energy')
    return vec


def bound(a,b):
    require(a.shape == b.shape,'Different projected shapes')
    return min(float(np.square(a-b).sum()),float(np.square(a+b).sum()))


def direct(a,b):
    """Full-array Pearson coefficient. Chunk the covariance to limit working memory."""
    require(a.shape == b.shape and a.ndim == 3,'Incompatible direct comparison')
    ma, mb = a.mean(dtype=np.float64), b.mean(dtype=np.float64)
    aa = bb = ab = 0.
    identical = 0
    for i in range(0,len(a),8):
        x = a[i:i+8].astype(np.float64)
        y = b[i:i+8].astype(np.float64)
        identical += int(np.count_nonzero(x==y))
        x -= ma
        y -= mb
        aa += float((x*x).sum())
        bb += float((y*y).sum())
        ab += float((x*y).sum())
    require(aa>0 and bb>0 and abs(ab)<=sqrt(aa*bb)*(1+1.e-12), 'Invalid correlation')
    r = min(1.,max(-1.,ab/sqrt(aa*bb)))
    return dict(correlation=r, distance=2*(1-abs(r)), equal=identical, total=a.size)


def view(x,key):
    require(key in VIEWS, 'Unknown resolution')
    return x if key=='full' else interior(x)


def screen(load,n,progress=False):
    groups = {k:defaultdict(list) for k in VIEWS}
    for i in range(n):
        x = load(i)
        for label in VIEWS:
            a = view(x,label)
            groups[label][a.shape].append((i,project(a)))
        del a,x
        if progress and (i+1)%25==0:
            print('L17 · alternative projections',i+1,'of',n,flush=True)
    result, hits, checked = {}, defaultdict(list), set()
    for key, buckets in groups.items():
        tested = 0
        exact = []
        for shape, items in buckets.items():
            for (i,a),(j,b) in combinations(items,2):
                tested += 1
                checked.add((i,j))
                lower = bound(a,b)
                if lower > LIMIT+BUFFER:
                    continue
                x,y = (view(load(k),key) for k in (i,j))
                require(x.shape == y.shape == shape, 'Geometry changed')
                final = direct(x,y)
                require(lower <= final['distance']+BUFFER and
                        abs(final['distance']-LIMIT) > 1.e-10, 'Unresolved boundary or bad projection')
                exact.append(dict(pair=[i,j],bound=lower,**final))
                if final['distance'] <= LIMIT:
                    hits[i,j].append(key)
                del x,y
        result[key] = dict(tested=tested, skipped=comb(n,2)-tested, grids=len(buckets),
                           exact=exact, hits=sum(key in v for v in hits.values()))
    return dict(images=n,possible=comb(n,2),comparable=len(checked),passes=result,
                flagged=[dict(pair=list(p),views=hits[p]) for p in sorted(hits)])


def compare(earlier, second):
    first = earlier['report']
    require(earlier['flagged'] == second['flagged'] and first['flagged'] == len(second['flagged'])
            and all(first[k] == second[k] for k in ('images','possible','comparable'))
            and set(first['passes']) == set(second['passes']) == set(VIEWS),
            'Independent screens disagree')
    for key in VIEWS:
        before, after = first['passes'][key], second['passes'][key]
        require(all(before[k] == after[k] for k in ('tested','skipped','grids','hits')) and
                before['tested']+before['skipped']==second['possible'] and
                before['hits']<=before['directly_compared']<=before['tested'],
                'Screening coverage differs')
        confirmed = [entry['pair'] for entry in after['exact'] if entry['distance']<=LIMIT]
        expected = [entry['pair'] for entry in earlier['flagged'] if key in entry['views']]
        require(sorted(confirmed) == sorted(expected) and len(confirmed) == after['hits'],
                'Incomplete independent comparisons')


def identity(root):
    return dict(protocol=digest(PLAN), intake=original.version(root), code=digest(Path(__file__)),
                dimensions=list(BOX), limit=LIMIT, buffer=BUFFER)


def run(root):
    out = root/original.rem.OUT
    stamp = identity(root)
    doc = read(out/'index.json')
    prior = read(out/'transformed.json')
    require(prior['source']==digest(out/'index.json') and doc['method']==source.identity(root),
            'Different release')
    files = source.files(root,doc['records'])
    require(len(files)==619,'Not the specified inventory')
    result = screen(lambda i:source.copies.raw_file(files,i),len(files),True)
    compare(prior,result)
    require(identity(root) == stamp,'Source changed during comparison')
    store(out/'second-search.json',packed(dict(method=stamp,report=result)))
    print('Both searches agree. Review membership separately.')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    run(cli.parse_args().root)
