"""Flow-based second calculation of WHV-L10. Never writes a match list."""
from __future__ import annotations

import argparse
import heapq
from math import isfinite
from pathlib import Path

from cortex.study import matched_demographics as main
from cortex.study.prepare import digest, require


def flow(left, right, edges, sign):
    """Maximize flow, then minimize (years, signed doubled points) exactly.

    Shortest augmenting paths use lexicographic integer costs. No cardinality
    reward, forbidden-edge price, dummy controls or finite age multiplier.
    """
    s, t = left+right, left+right+1
    graph = [[] for _ in range(t+1)]

    def add(u, v, a=0, b=0):
        j, k = len(graph[u]), len(graph[v])
        graph[u].append([v, k, 1, a, b])
        graph[v].append([u, j, 0, -a, -b])

    for i in range(left):
        add(s, i)
    for j in range(right):
        add(left+j, t)
    for i, j, years, points in edges:
        require(0 <= i < left and 0 <= j < right and 0 <= years <= 3 and -2 <= points <= 2,
                'Invalid flow edge')
        # Add two units per pair for nonnegative initial arc costs.
        add(i, left+j, years, 2+sign*points)
    potentials = [(0,0)]*len(graph)
    size = age = cost = 0
    while True:
        dist = [None]*len(graph)
        path = [None]*len(graph)
        dist[s] = (0,0)
        queue = [(0,0,s)]
        while queue:
            x, y, u = heapq.heappop(queue)
            if dist[u] != (x,y):
                continue
            a, b = potentials[u]
            for index, (v, _, cap, gap, value) in enumerate(graph[u]):
                if not cap:
                    continue
                p, q = potentials[v]
                change = (gap + a - p, value + b - q)
                require(change >= (0,0), 'Negative reduced cost')
                nd = (x+change[0], y+change[1])
                if dist[v] is None or nd < dist[v]:
                    dist[v], path[v] = nd, (u, index)
                    heapq.heappush(queue, (*nd, v))
        if dist[t] is None:
            break
        for j, delta in enumerate(dist):
            if delta is not None:
                a, b = potentials[j]
                potentials[j] = (a+delta[0], b+delta[1])
        v = t
        while v != s:
            u, k = path[v]
            edge = graph[u][k]
            require(edge[2] == 1 and not graph[v][edge[1]][2], 'Flow conservation error')
            edge[2] = 0
            graph[v][edge[1]][2] = 1
            age += edge[3]
            cost += edge[4]
            v = u
        size += 1
    return size, age, sign*(cost-2*size)


def direct(rows, scores, scanner, usable):
    # Separate decision on inclusion, edge membership and ties, in reverse order.
    one, zero = [], []
    for i in reversed(range(len(rows))):
        if not usable or rows[i]['ok']:
            (one if rows[i]['y'] else zero).append(i)
    keys = ('sex','vendor','field') if scanner else ('sex',)
    all_terms = ('available',) + main.ARMS + main.COMPARISONS
    arcs = {k:[] for k in all_terms}
    for i,u in enumerate(one):
        x = rows[u]
        for j,v in enumerate(zero):
            y = rows[v]
            if not all(x[k] and x[k] == y[k] for k in keys):
                continue
            years = abs(int(x['age'])-int(y['age']))
            if years > 3:
                continue
            both = x['ok'] and y['ok']
            terms = {'available':2*int(both)}
            for k in main.ARMS:
                a, b = map(float,(scores[k][u],scores[k][v]))
                require(isfinite(a) == x['ok'] and isfinite(b) == y['ok'],
                        'Changed score coverage')
                terms[k] = (2 if a>b else int(a==b)) if both else 0
            for k in main.COMPARISONS:
                a, b = k.split('-')
                terms[k] = terms[a] - terms[b]
            for k, val in terms.items():
                arcs[k].append((i,j,years,val))
    size = None
    ranges = {}
    for k, edges in arcs.items():
        limits = []
        for sign in (1,-1):
            n, gap, val = flow(len(one), len(zero), edges, sign)
            if size is None:
                size = n, gap
            require(size == (n,gap), 'Count or age gap changed')
            limits.append(val)
        require(limits[0] <= limits[1], 'Reversed range')
        ranges[k] = limits
    return dict(ad=len(one), cn=len(zero), pairs=size[0], age_gap=size[1],
                doubled=ranges if size[0] >= 10 else None)


def run(root):
    from cortex.study.overlap import read
    folder = root/'center-training/results'
    source = folder/'matching.json'
    data, stamp = main.inputs(root)
    results = main.analyze(data, direct)
    require(read(source) == dict(method=stamp, pools=results),
            'Matching certificate disagrees with the flow calculation')
    audit = dict(method=stamp, code=digest(Path(__file__)), source=digest(source),
                 pools=len(results), objectives=1+len(main.ARMS)+len(main.COMPARISONS))
    main.save(folder, 'matching-recheck.json', audit)
    print('Reproduced six sets of bounds by flow, including all paired contrasts.')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    run(p.parse_args().root.resolve(strict=True))
