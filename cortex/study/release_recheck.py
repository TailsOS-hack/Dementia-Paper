"""WHV-L17. Independent comparison by literal pairs and release membership."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import filecmp
import hashlib
from itertools import combinations
from math import comb
from pathlib import Path

import nibabel as nib
import numpy as np

from cortex.study import (brainlat_audit as previous, brainlat_release as src, release_integrity as first,
                          release_remainder as rem)
from cortex.study.overlap import read
from cortex.study.prepare import digest, require


def literal(values):
    out = []
    for (ix,a), (iy,b) in combinations(enumerate(values),2):
        kinds = []
        if a['clean'] == b['clean']:
            kinds.append('clean')
        if set(a['objects']).intersection(b['objects']):
            kinds.append('file')
        if a['pixel'] == b['pixel']:
            kinds.append('pixel')
        if kinds:
            out.append(dict(pair=[ix,iy],matches=kinds))
    return out


def by_session(root):
    """Use the BIDS file table, without relying on the diagnostic crosswalk."""
    base = root/'bl-development'
    objects = src.filemap(read(base/'tree.json'))
    groups = defaultdict(set)
    for row in src.table(base, 'mri_info.tsv'):
        if row['filename'].endswith('_T1w.nii.gz'):
            key = row['participant_id']+'/'+row['session_id']+'.zip'
            groups[objects[key][1]].add(row['filename'])
    require(len(groups) == 587 and sum(map(len,groups.values())) == 1173,
            'Release T1 counts disagree')
    return groups


def verify_file(path, entry, members):
    require(not path.is_symlink() and not path.with_suffix('.json').is_symlink()
            and digest(path.with_suffix('.json')) == entry['receipt'], 'Altered member receipt')
    receipt = read(path.with_suffix('.json'))
    require(receipt['index'] == entry['index'] and receipt['archive'] == entry['source'] and
            set(receipt['paths']) == members and len(receipt['objects']) == len(members) and
            receipt['objects'] == entry['objects'] and receipt['accepted'] and
            receipt['clean'] == entry['clean'] == digest(path),
            'Aliases, file content or session changed')
    # Apply the orientation to an explicitly decoded array before changing memory order.
    image = previous.verify_header(path)
    axes = nib.orientations.io_orientation(image.affine)
    a = nib.orientations.apply_orientation(image.get_fdata(dtype=np.float32), axes)
    b = np.ascontiguousarray(np.moveaxis(a, (0,1,2), (2,1,0)))
    require(np.isfinite(b).all() and hashlib.sha256(b).hexdigest()==entry['pixel'],
            'Canonical signal differs from first digest')


def compare_records(root, entries):
    groups = by_session(root)
    require(len(entries)==587 and Counter(r['store'] for r in entries)=={0:404,1:115,2:68},
            'Wrong integrity partition')
    slots = [(k,t) for k,n in enumerate((404,115,68)) for t in range(n)]
    for i,(r,slot) in enumerate(zip(entries,slots,strict=True)):
        require((r['store'],r['index'])==slot and r['source'] in groups,
                'Repeated archive or different release order')
        path = first.location(root,r)
        verify_file(path,r,groups.pop(r['source']))
        if (i+1)%50 == 0:
            print('L17 · independent canonical comparison',i+1,'of',len(entries),flush=True)
    require(not groups, 'Missing T1 session')


def exclude(entries, pairs):
    blocks = [set(),set(),set()]
    for pair in pairs:
        a,b = pair['pair']
        require(0<=a<b<len(entries) and 'pixel' in pair['matches'], 'Unresolved numerical match')
        for i in (a,b):
            v = entries[i]
            blocks[v['store']].add(v['index'])
    return [sorted(g) for g in blocks]


def confirm_transform(issued, raw, n, skip):
    require(issued['images'] == n+skip and issued['possible']==comb(n+skip,2) and
            issued['flagged'] == len(raw) and set(issued['passes']) == {'full','trimmed'},
            'Incomplete transformed-copy report')
    require(all(skip <= a < b < n+skip for a,b in raw) and
            all(tags == ['full','trimmed'] for tags in raw.values()),
            'New pilot or partial transformed match requires review')
    for v in issued['passes'].values():
        require(v['hits'] == len(raw) and v['tested']+v['skipped']==issued['possible'] and
                v['hits']<=v['directly_compared']<=v['tested']<=issued['comparable']<=issued['possible'],
                'Wrong transformed-copy counts')
    return sorted((a-skip,b-skip) for a,b in raw)


def version(root):
    data = root/rem.OUT
    require(not data.is_symlink(), 'Linked integrity directory')
    stamp = {k:digest(data/(k+'.json')) for k in ('index','transformed','received')}
    return dict(files=stamp, source=first.identity(root), audit=digest(Path(__file__)))


def check(root):
    epoch = version(root)
    out = root/rem.OUT
    doc = read(out/'index.json')
    matches = read(out/'transformed.json')
    require(doc['method'] == epoch['source'] and matches['source']==epoch['files']['index'],
            'Different source and transform runs')
    entries = doc['records']
    compare_records(root,entries)
    pairs = literal(entries)
    require(pairs == doc['matches'], 'Mismatch in duplicate flags')
    past = previous.earlier(root)
    old = set(k for a,b in past for k in (a,b))
    require(len(past)==2532 and doc['earlier']==[] and
            not any(old.intersection(v['objects']+[v['pixel'],v['clean']]) for v in entries),
            'Earlier cross-study match requires investigation')
    for item in pairs:
        a,b = (entries[i] for i in item['pair'])
        left,right = (first.location(root,v) for v in (a,b))
        require(a['source']!=b['source'] and not left.samefile(right) and
                filecmp.cmp(left,right,shallow=False)==('clean' in item['matches']),
                'Byte comparison or storage identity failed')
    flags = {tuple(v['pair']):v['views'] for v in matches['flagged']}
    expected = confirm_transform(matches['report'],flags,len(entries),32)
    require(len(flags)==len(matches['flagged']) and expected==[tuple(p['pair']) for p in pairs],
            'Additional transformed-only pair requires review')
    blocked = exclude(entries,pairs)
    require(version(root)==epoch, 'Study membership changed')
    src.store(out/'recheck.json',src.packed(dict(method=epoch, quarantine=blocked,
              checked=len(entries), comparisons=comb(len(entries),2), matches=len(pairs))))
    verified(root)
    print('All 587 sessions checked. Quarantine accounted for in private records.')


def verified(root):
    out = root/rem.OUT
    require(not (out/'recheck.json').is_symlink(), 'Linked verification record')
    evidence = read(out/'recheck.json')
    require(evidence['method'] == version(root) and evidence['checked']==587 and
            evidence['comparisons']==comb(587,2), 'Unverified review')
    doc = read(out/'index.json')
    entries = doc['records']
    matches = literal(entries)
    require(matches==doc['matches'] and not doc['earlier'] and
            evidence['matches']==len(matches) and evidence['quarantine']==exclude(entries,matches),
            'Incorrect quarantined set')
    for k, rows in enumerate(first.manifests(root)):
        subset = [r for r in entries if r['store']==k]
        require([r['archive'] for r in rows]==[r['source'] for r in subset] and
                [r['index'] for r in subset]==list(range(len(rows))), 'Wrong archive assignment')
    return [frozenset(group) for group in evidence['quarantine']]


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    check(cli.parse_args().root)
