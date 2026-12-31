"""WHV-L15. A separate, fixed roster for testing a two-group model outside scope.

Use the reviewed development release only. No fitting, adjudication or assignment
to either binary class. The default command does not contact the provider.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re

from cortex.study import brainlat_audit as audit, brainlat_release as src
from cortex.study.cache import private
from cortex.study.overlap import read
from cortex.study.prepare import digest, require


COHORT = {'COB': 80, 'CLB': 35}
TOTAL = sum(COHORT.values())
BYTES = 8_818_104_768
SOURCE = 'bl-development'
OUTPUT = 'competing-release'
PLAN = audit.PLAN / 'competing-dementia.md'


def select(people, headers, mapping):
    """Join the third group by session, keeping all aliases and no target y."""
    # Reuse the whole-release consistency checks, including the original codes.
    original, _, _ = src.link(people, headers, mapping)
    existing = {r['key'] for r in original}
    mri = {a['filename']: a for a in headers}
    images = defaultdict(list)
    members = defaultdict(list)
    for item in mapping:
        code = item['participant_id']
        members[code].append(item['new_path'].split('/', 1)[1])
        if item['new_filename'].endswith('_T1w.nii.gz'):
            images[code].append(item)
    out = []
    for record in people:
        code = record['participant_id']
        if record['group'] != 'FTD' or code not in images:
            continue
        views = sorted(images[code], key=lambda v: v['old_path'].split('/')[0] != src.UPDATED)
        person = views[0]['old_path'].split('/')[1]
        center = re.fullmatch(r'sub-([A-Z]{2,3})\d+', person)[1]
        if center not in COHORT:
            continue
        name = views[0]['old_filename']
        require(len(views) == 2 and name.split('_')[0] == person and
                all(v['old_filename'] == name and v['old_path'].split('/') ==
                    [tree, person, 'anat', name]
                    for v, tree in zip(views, (src.UPDATED, center), strict=True)),
                'Conflicting T1 source alias')
        paths = [v['new_path'] for v in views]
        a, b = (mri[p] for p in paths)
        fields = ('Modality', 'MagneticFieldStrength', 'Manufacturer',
                  'MRAcquisitionType', 'SliceThickness')
        require(all(a[f] == b[f] for f in fields) and a['Modality'] in ('', 'MR')
                and a['MRAcquisitionType'] in ('', '3D'), 'Inconsistent structural metadata')
        age = float(record['age']) if record['age'] else None
        sex = record['sex'] or None
        key = code + '/' + record['session_id'] + '.zip'
        require((age is None or 18 <= age <= 110) and sex in ('M', 'F', None)
                and key not in existing, 'Invalid demographic or overlapping key')
        out.append(dict(key=key, center=center, paths=paths, members=sorted(members[code]),
                        age=age, sex=sex, real=('_real' in name or '-real' in name)))
    return out


def roster(root):
    base = root / SOURCE
    require(not base.is_symlink(), 'Linked release')
    old = src.roster(base)
    objects = src.filemap(read(base/'tree.json'))
    rows = select(*(src.table(base, k) for k in ('participants.tsv', 'mri_info.tsv', 'mapping.tsv')))
    require(Counter(q['center'] for q in rows) == COHORT, 'Changed source counts')
    for v in rows:
        v['size'], v['archive'] = objects[v['key']]
    require(sum(q['size'] for q in rows) == BYTES and
            len({q['archive'] for q in old + rows}) == len(old) + TOTAL and
            len({q['key'] for q in old + rows}) == len(old) + TOTAL,
            'Wrong roster or an overlapping session')
    rows.sort(key=lambda v: (src.SELECTED.index(v['center']), v['archive']))
    return [dict(v, index=i) for i, v in enumerate(rows)]


def signature(root):
    return dict(study='WHV-L15', revision=src.VERSION, plan=digest(PLAN),
                prior=digest(root/SOURCE/'audit.json'), method=digest(Path(__file__)),
                release=digest(Path(src.__file__)), screening=digest(Path(audit.__file__)),
                roster=src.sha(src.packed(roster(root))))


def intake(root, fetch=False):
    private(root)
    rows = roster(root)
    base = root / OUTPUT
    images = base / 'images'
    require(not base.is_symlink() and not images.is_symlink(), 'Linked private storage')
    private(images)
    src.store(base/'method.json', src.packed(signature(root)))
    with ThreadPoolExecutor(max_workers=2 if fetch else 1) as pool:
        jobs = [pool.submit(src.verify, row, images, fetch) for row in rows]
        results = []
        try:
            for j in jobs:
                results.append(j.result())
                if len(results) % 5 == 0:
                    print('L15 · sessions verified', len(results), 'of', TOTAL, flush=True)
        except BaseException:
            for j in jobs:
                j.cancel()
            raise
    files = {f'{i:04}.json' for i in range(TOTAL)}
    files.update(f'{i:04}.nii' for i, v in enumerate(results) if v['accepted'])
    require(files == {p.name for p in images.iterdir()}, 'Unexpected source files')
    print('T1 receipt check complete. No model scores.')


def decisions(rows, earlier, original):
    """Account for every original compressed object, even if aliases disagree."""
    flags = audit.disposition([*rows, *original], earlier)
    # Count both cross-cohort collisions and duplicates within this roster.
    raw = {d for d, _ in earlier} | {d for r in original for d in r['files']}
    pixels = {p for _, p in earlier} | {r['pixel'] for r in original if r['verified']}
    overlap = []
    for row, reasons in zip(rows, flags[:len(rows)], strict=True):
        hit = bool(raw.intersection(row['files']) or (row['verified'] and row['pixel'] in pixels))
        require(not hit or 'duplicate' in reasons, 'Unquarantined earlier match')
        overlap.append(hit)
    return flags[:len(rows)], overlap


def sources(root):
    base = root / OUTPUT
    previous = read(root/SOURCE/'audit.json')
    audit.validate(root, previous)
    old = audit.earlier(root)
    require(len(old) == 2532 and len(previous['scans']) == 404, 'Incomplete earlier checks')
    inputs = signature(root)
    require(not base.is_symlink() and not (base/'images').is_symlink()
            and not (base/'method.json').is_symlink() and read(base/'method.json') == inputs,
            'Intake drift')
    return inputs, old, previous['scans']


def screen(root):
    base = root / OUTPUT
    inputs, old, original = sources(root)
    folder = base/'images'
    records = []
    for row in roster(root):
        one = audit.verify_file(folder, row)
        one['receipt'] = digest(folder/f"{row['index']:04}.json")
        records.append(one)
        if len(records) % 10 == 0 or len(records) == TOTAL:
            print('L15 · canonical images checked', len(records), 'of', TOTAL, flush=True)
    issues, matches = decisions(records, old, original)
    for v, reasons, earlier in zip(records, issues, matches, strict=True):
        v.update(issues=reasons, previous=earlier)
    src.store(base/'audit.json', src.packed(dict(method=inputs, scans=records)))
    validate(root)
    print('Image eligibility screen complete. Earlier source matches', sum(matches))


def validate(root):
    inputs, old, original = sources(root)
    base = root / OUTPUT
    require(not (base/'audit.json').is_symlink(), 'Linked audit')
    doc = read(base/'audit.json')
    records = doc['scans']
    require(doc['method'] == inputs and len(records) == TOTAL, 'Wrong intake audit')
    issues, matches = decisions(records, old, original)
    linked = []
    for row, v, problems, match in zip(roster(root), records, issues, matches, strict=True):
        receipt = base/'images'/f"{row['index']:04}.json"
        require(not receipt.is_symlink() and digest(receipt) == v['receipt'], 'Changed receipt')
        fields = audit.field(row, read(receipt))
        require(all(v[k] == x for k, x in fields.items()) and v['issues'] == problems and
                v['previous'] is match and (not v['verified'] or src.ident(v['pixel'])),
                'Invalid audit binding or disposition')
        linked.append((row, v))
    return linked


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('mode', nargs='?', choices=('metadata', 'verify', 'fetch', 'screen'),
                     default='verify')
    options = cli.parse_args()
    if options.mode == 'metadata':
        print('Verified without retrieval', len(roster(options.root)), 'sessions')
    elif options.mode == 'screen':
        screen(options.root)
    else:
        intake(options.root, options.mode == 'fetch')
