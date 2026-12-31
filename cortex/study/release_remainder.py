"""WHV-L17. Compare the remaining public T1 sessions for image copies only.

No labels or participant attributes are selected for the new integrity records.
Do not segment, score or promote these sessions to a training cohort.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re

from cortex.study import brainlat_audit as audit, brainlat_release as src, competing_release as other
from cortex.study.cache import private
from cortex.study.overlap import read
from cortex.study.prepare import digest, require


OUT = 'release-integrity'
PLAN = audit.PLAN/'release-integrity.md'
UNSEEN = 68
SIZE = 1_641_054_860


def inventory(mapping, headers, objects):
    files = {r['filename']: r for r in headers}
    paths = {r['new_path'] for r in mapping}
    require(len(files) == len(headers) == len(paths) == len(mapping) and set(files) == paths,
            'Non-unique or unlinked release entry')
    entries = defaultdict(list)
    for row in mapping:
        path = row['new_path']
        person, session = row['participant_id'], row['session_id']
        h = files[path]
        require(h['participant_id'] == person and h['session_id'] == session and
                re.fullmatch(r'sub-\d+', person) and re.fullmatch(r'ses-\d+', session) and
                path == '/'.join((person,session,row['modality'],row['new_filename'])) and
                row['modality'] in ('anat','dwi') and
                re.fullmatch(r'[A-Za-z_0-9.-]+\.nii\.gz',row['new_filename']),
                'Unresolved member or session')
        entries[person+'/'+session+'.zip'].append(row)
    require(set(entries) == set(objects), 'Archive and file tables differ')
    rows = []
    prefixes = set()
    source_keys = {r['old_path'].split('/')[1] for r in mapping
                   if r['new_filename'].endswith('_T1w.nii.gz')}
    for key, group in entries.items():
        copies = [r for r in group if r['new_filename'].endswith('_T1w.nii.gz')]
        if not copies:
            continue
        copies.sort(key=lambda r:r['old_path'].split('/')[0] != src.UPDATED)
        folders = [r['old_path'].split('/') for r in copies]
        require(len(copies) in (1,2) and all(len(p) == 4 for p in folders),
                'Invalid source alias count or composition')
        source = folders[0][1]
        site = re.fullmatch(r'sub-([A-Z]{2,3})\d+',source)
        require(site and site[1] in src.CENTERS, 'Invalid source collection')
        name = copies[0]['old_filename']
        # A different prefix in the updated tree may be recorded for numerical
        # comparison only. Do not infer identity from either name. Require an
        # unambiguous original member and exactly equal cleaned copies at intake.
        prefix, suffix = name.split('_',1)
        conflict = prefix != source
        if conflict:
            require(len(copies)==2 and prefix not in source_keys and prefix not in prefixes and
                    re.fullmatch(r'sub-[A-Z]{2,3}\d+',prefix) and
                    re.fullmatch(r'T1w[a-d]?\.nii\.gz',suffix),
                    'Ambiguous additional prefix')
            prefixes.add(prefix)
        require(all(r['modality']=='anat' and
                    r['old_filename']==(name if tree==src.UPDATED else source+'_'+suffix) and
                    p==[tree,source,'anat',r['old_filename']] for r,p,tree in
                    zip(copies,folders,(src.UPDATED,site[1])[:len(copies)],strict=True)),
                'Unreconciled T1 source aliases')
        size, archive = objects[key]
        rows.append(dict(key=key, archive=archive, size=size, prefix_difference=conflict,
                         paths=[r['new_path'] for r in copies],
                         members=sorted(r['new_path'].split('/',1)[1] for r in group)))
    return sorted(rows, key=lambda r:r['archive'])


def partition(rows, pilot, challenge):
    """No record can belong to more than one file store."""
    pending = []
    known = {r['archive']:r for r in pilot+challenge}
    require(len(known) == len(pilot)+len(challenge) and
            len({r['archive'] for r in rows}) == len(rows), 'Repeated source container')
    for row in rows:
        v = known.pop(row['archive'], None)
        if v is None:
            pending.append(dict(row, index=len(pending)))
        else:
            require(not row['prefix_difference'] and
                    all(row[k]==v[k] for k in ('key','paths','members','archive','size')),
                    'Previously verified image links changed')
    require(not known, 'Missing original source container')
    return pending


def roster(root):
    base = root/'bl-development'
    prior = src.roster(base)
    challenge = other.roster(root)
    records = inventory(src.table(base,'mapping.tsv'), src.table(base,'mri_info.tsv'),
                        src.filemap(read(base/'tree.json')))
    new = partition(records, prior, challenge)
    require(len(records)==587 and sum(len(r['paths']) for r in records)==1173 and
            len(new)==UNSEEN and sum(r['prefix_difference'] for r in new)==60 and
            all(len(r['paths'])==2 for r in new) and
            sum(r['size'] for r in new)==SIZE, 'Changed release inventory')
    return new


def signature(root):
    return dict(study='WHV-L17', release=src.VERSION, plan=digest(PLAN),
                code=digest(Path(__file__)), original=digest(Path(src.__file__)),
                challenge=digest(Path(other.__file__)), records=src.sha(src.packed(roster(root))),
                prior=digest(root/'bl-development/audit.json'),
                added=digest(root/other.OUTPUT/'audit.json'))


def collect(root, fetch=False):
    out = root/OUT
    images = out/'images'
    require(not out.is_symlink() and not images.is_symlink(), 'Linked integrity store')
    private(images)
    rows = roster(root)
    method = signature(root)
    src.store(out/'method.json', src.packed(method))
    with ThreadPoolExecutor(max_workers=2 if fetch else 1) as executor:
        jobs = [executor.submit(src.verify,row,images,fetch) for row in rows]
        records = []
        try:
            for j in jobs:
                v = j.result()
                require(v['accepted'], 'Conflicting aliases require separate review')
                records.append(digest(images/f"{v['index']:04}.json"))
                if len(records)%10==0 or len(records)==len(rows):
                    print('L17 · remaining T1 sessions',len(records),'of',UNSEEN,flush=True)
        except BaseException:
            for j in jobs:
                j.cancel()
            raise
    require({f'{i:04}.{ext}' for i in range(UNSEEN) for ext in ('json','nii')} ==
            {f.name for f in images.iterdir()}, 'Unexpected files')
    src.store(out/'received.json',src.packed(dict(method=method, receipts=records)))
    print('Remaining sessions accounted for. Integrity comparison only.')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('mode', choices=('metadata','verify','fetch'), nargs='?', default='verify')
    opt = cli.parse_args()
    if opt.mode == 'metadata':
        print('Distinct additional T1 containers',len(roster(opt.root)))
    else:
        collect(opt.root, opt.mode == 'fetch')
