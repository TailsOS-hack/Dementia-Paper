"""D2. Verify all ten same-visit reacquisitions without changing D1.

The only requested objects are pinned defaced T1 run 2 scans, image-sidecar
metadata and release pointers. No identifiers or paths are sent to logs.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import re

from cortex.study import brainlat_audit, dallas_audit, dallas_fetch as release, overlap
from cortex.study.cache import private, write_json
from cortex.study.overlap import read
from cortex.study.prepare import digest, require

FOLDER = 'reacquisition'
ROOT = Path(__file__).resolve().parents[2]
PLAN = ROOT/'docs/whole-volume/reacquisition.md'
TREE_HASH = '2ed5f9ef8ed0038464748c4ce4e5492469f7674de54313b1afe278f8bc0b5be0'
N = 10


def choose(members, ordered, table, n=N):
    """Use release paths only. No quality or outcome variables enter ordering."""
    original = {key:i for i,(key,_) in enumerate(ordered)}
    require(len(original)==len(ordered),'Nonunique first run')
    pairs = {}
    for path in table:
        if not path.endswith('_acq-MPRAGE_run-2_T1w.nii.gz'):
            continue
        match = re.fullmatch(release.PATTERN.replace('_run-1_', '_run-2_'),path)
        require(match is not None,'Unexpected repeat path')
        key = match[1],int(match[2])
        require(key in original and key[0] in members and key not in pairs, 'Unlinked repeat')
        idx = original[key]
        first = ordered[idx][1]
        side = path[:-7]+'.json'
        require(first.replace('_run-1_','_run-2_')==path and first!=path and
                table[path]['mode']=='120000' and side in table and table[side]['mode']=='100644',
                'Missing or wrong release objects')
        require(56<=int(members[key[0]][f'AgeMRI_W{key[1]}'])<=89, 'Unexpected age coverage')
        pairs[key] = (idx,key,path)
    require(len(pairs)==len({p[0] for p in pairs})==n,'Different number of people')
    return sorted(pairs.values())


def source(root):
    path = root/'dallas'
    require(digest(path/'tree.json')==TREE_HASH,'Dallas tree changed')
    table,ordered,entries = release.metadata(path)
    scans = dallas_audit.validate(root,read(path/'audit.json'))
    pairs = choose(table,ordered,entries)
    stamp = dict(study='WHV-D2',plan=digest(PLAN),tree=TREE_HASH,commit=release.COMMIT,
                 release=release.DOI,roster=digest(path/'participants.tsv'),previous=digest(path/'audit.json'),
                 additional=digest(root/'bl-development/audit.json'),program=digest(Path(__file__)),
                 modules={m.__name__:digest(Path(m.__file__)) for m in
                          (release,dallas_audit,overlap,brainlat_audit)})
    return pairs,scans,entries,stamp


def blocked(root):
    old = brainlat_audit.earlier(root)
    extra = read(root/'bl-development/audit.json')
    brainlat_audit.validate(root,extra)
    scans = extra['scans']
    require(len(old)==2532 and len(scans)==404 and all(s['verified'] for s in scans),
            'Incomplete exclusion screen')
    files,content = map(set,zip(*old,strict=True))
    for v in scans:
        files.update(v['files'])
        files.add(v['digest'])
        content.add(v['pixel'])
    return files,content


def unique(rows,previous):
    raw, fields = previous
    for name, exclusions in (('digest',raw),('pixel',fields)):
        ids = {r['second'][name] for r in rows}
        require(len(ids)==len(rows) and not ids.intersection(exclusions) and
                ids.isdisjoint(r['first'][name] for r in rows),'Unexpected file or pixel match')


def locations(root, position, record):
    result = []
    for key,number,folder in [('first',record['index'],'dallas'),('second',position,FOLDER)]:
        name = f'{number:04}.nii.gz'
        path = root/folder/'images'/name
        require(number>=0 and record[key]['file']==name and not path.is_symlink() and
                path.resolve()==root.resolve()/folder/'images'/name and digest(path)==record[key]['digest'],
                'Reacquisition file changed')
        result.append(path)
    return result


def verify(root, inventory, run_checks=False):
    pairs,scans,entries,stamp = source(root)
    folder = root/FOLDER
    require(stamp==inventory['method'] and len(inventory['records'])==N and
            len(list((folder/'images').glob('*.nii.gz')))==N,'Changed paired design')
    for pos,((index,key,path),item) in enumerate(zip(pairs,inventory['records'],strict=True)):
        require(item['index']==index and item['first']==scans[index], 'Different first-run linkage')
        meta = item['reference']
        require((meta['participant'],meta['wave'])==key and meta['digest']==item['second']['digest'],
                'Different second-run linkage')
        files = locations(root,pos,item)
        if run_checks:
            require(overlap.pixel(files[0])==item['first']['pixel'] and
                    dallas_audit.verify_series(folder,meta,pos,path,entries)==item['second'],
                    'Reacquisition receipt mismatch')
    unique(inventory['records'],blocked(root))
    return inventory['records']


def acquire(root):
    folder = root/FOLDER
    require(not folder.is_symlink() and not (folder/'inventory.json').is_symlink(), 'Invalid destination')
    private(folder)
    for name in ('images','pointers','sidecars'):
        dest = folder/name
        require(dest.resolve()==folder.resolve()/name,'Invalid folder')
        private(dest)
        require(not any(f.is_symlink() for f in dest.iterdir()),'Invalid file placement')
    pairs,scans,table,stamp = source(root)
    dest = folder/'inventory.json'
    if dest.exists():
        verify(root,read(dest),True)
        print('Rechecked all ten pairs.')
        return
    rows = []
    for pos,(index,key,path) in enumerate(pairs):
        row = release.transfer(folder,pos,(key,path),table)
        check = dallas_audit.verify_series(folder,row,pos,path,table)
        record = dict(index=index,first=scans[index],second=check,reference=row)
        rows.append(record)
        print('D2 · repeat T1 verified',pos+1,'of',N,flush=True)
    inventory = dict(method=stamp,records=rows)
    verify(root,inventory,True)
    write_json(dest,inventory)
    print('D2 · ten pairs with 20 verified images, original Dallas inventory unchanged.')


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('root',type=Path)
    acquire(cli.parse_args().root)
