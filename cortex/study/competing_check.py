"""WHV-L15. Independently reconstruct membership, decisions and uncertainty."""
from __future__ import annotations

import argparse
from collections import Counter
from fractions import Fraction
from math import comb, exp, isfinite, lcm
from pathlib import Path

import numpy as np
import torch

from cortex import networks
from cortex.study import (brainlat_audit as audit, brainlat_release as src,
                          competing_release as group, competing_score as run, overlap,
                          release_resolution as check)
from cortex.study.overlap import read
from cortex.study.prepare import digest, require


def identifiers(root):
    """Use the original center-specific tree, independent of the score roster."""
    base = root/'bl-development'
    mapping = src.table(base, 'mapping.tsv')
    people = {v['participant_id']: v for v in src.table(base, 'participants.tsv')}
    objects = src.filemap(read(base/'tree.json'))
    result = {}
    for v in mapping:
        tree = v['old_path'].split('/')[0]
        if tree not in ('CLB', 'COB') or not v['new_filename'].endswith('_T1w.nii.gz'):
            continue
        person = people[v['participant_id']]
        if person['group'] not in ('FTD', 'CN', 'AD'):
            continue
        require(v['session_id'] == person['session_id'] and
                v['old_path'].split('/')[1].startswith('sub-'+tree), 'Incorrect session')
        archive = objects['/'.join(v['new_path'].split('/')[:2])+'.zip'][1]
        require(archive not in result, 'Repeated archive')
        result[archive] = dict(center=tree, group=person['group'], sex=person['sex'] or None,
                               age=float(person['age']) if person['age'] else None)
    expected = {('CLB', 'AD'): 107, ('CLB', 'CN'): 75, ('CLB', 'FTD'): 35,
                ('COB', 'AD'): 22, ('COB', 'CN'): 45, ('COB', 'FTD'): 80}
    require(Counter((r['center'], r['group']) for r in result.values()) == expected,
            'Mismatch in source allocation')
    return result


def held_archives(root, planned):
    blocks = check.verified(root)
    entries = read(root/check.rem.OUT/'index.json')['records']
    copies = Counter(r['pixel'] for r in entries)
    held = {r['source'] for r in entries if copies[r['pixel']] > 1}
    blocked = {r['source'] for r in entries if r['index'] in blocks[r['store']]}
    require(held <= blocked and not (blocked-held).intersection(planned),
            'Review and duplicate signals disagree inside the planned comparison')
    return blocked


def confirm_sources(root, ids):
    held = held_archives(root,set(ids))
    previous = read(root/'bl-development/audit.json')['scans']
    past = audit.earlier(root)
    objects = Counter(x for x, _ in past)
    pixels = Counter(y for _, y in past)
    links = group.validate(root)
    require(len(previous) == 404 and len(past) == 2532 and len(links) == 115,
            'Changed source comparison')
    for v in previous + [r for _, r in links]:
        objects.update(set(v['files']))
        if v['verified']:
            pixels[v['pixel']] += 1
    images = root/group.OUTPUT/'images'
    for source, v in links:
        require(ids[source['archive']]['group'] == 'FTD' and
                (not v['previous'] or source['archive'] in held),
                'Changed source or unresolved overlap')
        proof = src.verify(source, images)
        problems = []
        if not proof['accepted']:
            problems.append('copies')
        if any(objects[d] != 1 for d in proof['objects']) or (
                proof['accepted'] and pixels[v['pixel']] != 1):
            problems.append('duplicate')
        if source['real']:
            problems.append('component')
        if proof['accepted']:
            path = images/f"{source['index']:04}.nii"
            require(overlap.pixel(path) == v['pixel'], 'Incorrect canonical image')
            geom = audit.frame(audit.verify_header(path))
            problems.extend(k for k in ('axes', 'spacing', 'mm') if not geom[k])
        require(problems == v['issues'], 'Incorrect rejection')
    return held


def matches(left, right, restrict):
    wins = ties = pairs = 0
    a, b = set(), set()
    for x in left:
        for y in right:
            if x['p'] is None or y['p'] is None:
                continue
            if restrict and (None in (x['age'], y['age'], x['sex'], y['sex']) or
                             x['sex'] != y['sex'] or abs(x['age']-y['age']) > 3):
                continue
            pairs += 1
            a.add(x['key'])
            b.add(y['key'])
            wins += x['p'] > y['p']
            ties += x['p'] == y['p']
    return dict(pairs=pairs, higher=wins, ties=ties, left=len(a), right=len(b),
                fraction=(2*wins+ties)/(2*pairs) if pairs else None)


def tally(rows, threshold):
    n = len(rows)
    scored = [v['p'] for v in rows if v['p'] is not None]
    flagged = sum(v >= threshold for v in scored)
    below = len(scored) - flagged
    return dict(planned=n, flagged=flagged, below=below, missing=n-len(scored),
                available=len(scored), all=flagged/n, unavailable=(n-len(scored))/n,
                scored=flagged/len(scored) if scored else None,
                bounds=[flagged/n, (n-below)/n])


def exact_weights(n, k):
    """Integer coefficients with common denominator n**n, including k=0 or n."""
    return [comb(n, j)*k**j*(n-k)**(n-j) for j in range(n+1)]


def distribution(cells, cutoff):
    rng = np.random.Generator(np.random.PCG64(150031))
    exact = Counter({0: 1})
    denominator = 1
    step = lcm(*(len(g) for g in cells))
    counts = [0]*10_000
    for group_rows in cells:
        n = len(group_rows)
        flags = [r['p'] is not None and r['p'] >= cutoff
                 for r in sorted(group_rows, key=lambda z: z['key'])]
        for i in range(10_000):
            counts[i] += sum(flags[j] for j in rng.integers(n, size=n).tolist())*(step//n)
        masses = exact_weights(n, sum(flags))
        denominator *= n**n
        new = Counter()
        for pos, mass in exact.items():
            for hits, coeff in enumerate(masses):
                new[pos + hits*(step//n)] += mass*coeff
        exact = new
    require(sum(exact.values()) == denominator, 'Nonunit total mass')
    counts.sort()
    scale = step*2
    sample = Counter(counts)
    runs = empirical = 0
    bounds = []
    gap = 0.
    for pos in range(scale+1):
        runs += exact[pos]
        empirical += sample[pos]
        gap = max(gap, abs(empirical/10_000-runs/denominator))
        if not bounds and runs*40 >= denominator:
            bounds.append(pos/scale)
        if len(bounds) == 1 and runs*40 >= 39*denominator:
            bounds.append(pos/scale)
    def linear(q):
        lo, tail = divmod((len(counts)-1)*q, 40)
        return float(Fraction((40-tail)*counts[lo] + tail*counts[lo+1], 40*scale))
    return dict(seed=150031, repeats=10_000, denominator=scale, exact=bounds,
                bootstrap=[linear(1), linear(39)], max_cdf_gap=gap,
                estimate=sum(k*v for k, v in exact.items())/(denominator*scale))


def confirm_results(rows, cutoff, result):
    require(len({r['key'] for r in rows}) == len(rows), 'Reused record')
    cells = []
    for c in ('COB', 'CLB'):
        block = result['centers'][c]
        ftd = [a for a in rows if (a['center'], a['group']) == (c, 'FTD')]
        cells.append(ftd)
        for group_name in ('FTD', 'CN', 'AD'):
            pool = [r for r in rows if (r['center'], r['group']) == (c, group_name)]
            require(block['groups'][group_name] == tally(pool, cutoff), 'Incorrect flag counts')
            if group_name != 'FTD':
                require(block['ordering'][group_name] == dict(all=matches(pool, ftd, False),
                        matched=matches(pool, ftd, True)), 'Score ordering mismatch')
    require(tally(cells[0]+cells[1], cutoff) == result['pooled'], 'Wrong pooled denominator')
    a, b = [tally(cell, cutoff) for cell in cells]
    for k in ('all', 'scored', 'unavailable'):
        val = (a[k]+b[k])/2 if None not in (a[k], b[k]) else None
        require(result['equal'][k] == val, 'Group weighting error')
    require(result['equal']['bounds'] == [(x+y)/2 for x, y in zip(a['bounds'], b['bounds'])],
            'Missingness bounds error')
    sim = distribution(cells, cutoff)
    for k, v in sim.items():
        require(np.shape(result['distribution'][k]) == np.shape(v) and
                np.allclose(result['distribution'][k], v, atol=1e-12, rtol=0),
                'Quantile or distribution mismatch')
    return sim


def independently_score(networks_list, x, calibration):
    with torch.no_grad():
        tensor = torch.from_numpy(x).unsqueeze(0)
        logits = [float(net(tensor, None).item()) for net in networks_list]
        z = torch.tensor(logits, dtype=torch.float32).mean()
        score = float((z*calibration['slope'] + calibration['offset']).sigmoid().item())
    z64 = sum(logits)*calibration['slope']/len(logits) + calibration['offset']
    value = 1/(1+exp(-z64)) if z64 >= 0 else exp(z64)/(1+exp(z64))
    require(isfinite(score) and abs(value-score) <= 1e-6, 'Unexpected calibration discrepancy')
    return logits, score, abs(score-value)


def verify(root):
    torch.set_num_threads(2)
    out = root/run.OUT
    doc = read(out/'summary.json')
    require(doc['method'] == run.signature(root) == read(out/'method.json'), 'Output not bound')
    ids = identifiers(root)
    held = confirm_sources(root, ids)
    historical = run.previous(root)
    old = read(root/'center-development/index.json')['records']
    lost = Counter()
    ref = read(root/'run/lock.json')['arms']['E']
    file = root/'run/frozen/E.pt'
    require(not file.is_symlink() and digest(file) == ref['sha256'] and
            digest(root/'run/lock.json') == (root/'selection.sha256').read_text().strip(),
            'Frozen weights changed')
    weights = torch.load(file, map_location='cpu', weights_only=True)
    models = []
    for state in weights['weights']:
        m = networks.make_model('E')
        m.load_state_dict(state, strict=True)
        models.append(m.eval())
    cal = ref['calibration']
    require(len(models) == 3 and doc['cutoff'] == cal['threshold'], 'Wrong reference model')
    roster = run.sources(root)
    require(len(ids) == len(roster) == len(doc['hashes']) == 364, 'Missing comparison results')
    rows = []
    errors = []
    for i, (kind, meta, r) in enumerate(roster):
        file = out/f'{i:03}.json'
        require(not file.is_symlink() and digest(file) == doc['hashes'][i], 'Altered score receipt')
        row = read(file)
        expected = ids.pop(meta['archive'])
        require(row['key'] == meta['archive'] and all(row[k] == v for k, v in expected.items())
                and row['group'] == kind and row['accepted'] is r['accepted'] and
                row['tensor'] == r.get('tensor'), 'Wrong binding')
        blocked = meta['archive'] in held
        if blocked:
            require(not row['accepted'] and 'tensor' not in r, 'Score on a disputed input')
        if kind != 'FTD':
            then = old[r['i']]
            require(then['origin']['index'] == meta['index'] and
                    row['accepted'] == (then['accepted'] and not blocked),
                    'Earlier availability changed outside review')
            if then['accepted'] and blocked:
                lost[row['center'], kind] += 1
        if r['accepted']:
            folder = 'competing-volumes' if kind == 'FTD' else 'center-development'
            f = root/folder/f"{r['i']:03}.npy"
            require(not f.is_symlink() and digest(f) == row['tensor'], 'Changed input')
            raw, p, gap = independently_score(models, np.load(f, allow_pickle=False), cal)
            require(raw == row['raw'] and p == row['p'] and 0 <= row['error'] <= 1e-6 and
                    row['call'] is (p >= doc['cutoff']), 'Could not reproduce decision')
            errors.append(gap)
        else:
            require(all(row[k] is None for k in ('call', 'p', 'raw', 'error', 'tensor')),
                    'Prediction after rejection')
        rows.append(row)
    require(not ids and len(errors) > 0, 'Unresolved study inputs')
    sim = confirm_results(rows, doc['cutoff'], doc['summary'])
    run.compare(doc['summary'], historical, cal['threshold'], lost)
    check = dict(audit=digest(Path(__file__)), summary=digest(out/'summary.json'),
                 records=len(rows), verified_scores=len(errors), max_roundoff=max(errors),
                 distribution=sim)
    src.store(out/'recheck.json', src.packed(check))
    print('L15 · verified input assignment, scores, decisions, orderings and intervals.')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    verify(cli.parse_args().root)
