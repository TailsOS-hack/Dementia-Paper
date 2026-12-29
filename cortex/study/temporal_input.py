"""WHV-L11. Derive and check the two resolutions without viewing predictions."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from cortex.study import (brainlat_prepare as prep, center_space as space,
                          center_capture as capture, center_copies as copies,
                          temporal_cells as cells, temporal_check as check)
from cortex.study.cache import private
from cortex.study.overlap import read
from cortex.study.prepare import digest, require


FOLDER = 'temporal-input'
PLAN = Path(__file__).resolve().parents[2]/'docs'/'whole-volume'/'temporal-detail.md'


def method(root):
    receipts = {}
    for stage in ('raw', 'model'):
        path = root/copies.FOLDER/(stage+'.json')
        obj = read(path)
        require(obj['method'] == copies.version(root, stage) and obj['aggregate']['review'] == 0,
                'Unresolved image matches')
        receipts[stage] = digest(path)
    compare = root/space.FOLDER/'comparison.json'
    require(read(compare)['version'] == digest(compare.parent/'index.json'),
            'Source grid comparison changed')
    return dict(study='WHV-L11', plan=digest(PLAN), comparisons=receipts,
                inputs=digest(root/prep.INPUT/'index.json'), anatomy=digest(compare),
                source=digest(Path(__file__)), numpy=np.__version__, order=list(cells.ORDER),
                modules={m.__name__:digest(Path(m.__file__)) for m in
                         (prep, space, capture, copies, cells, check)})


def load_one(out, i, item):
    name = out/f'{i:03}.npy'
    require(not name.is_symlink() and item['i'] == i and isinstance(item['reason'], (str, type(None))),
            'Unexpected location for paired fields')
    if item['reason'] is not None:
        require(item['reason'] in ('upstream', 'support') and not name.exists()
                and item['file'] is None and item['sides'] is None, 'Unexpected local acquisition')
        return None
    require(name.is_file() and item['file'] == digest(name), 'Changed regional array')
    data = np.load(name, allow_pickle=False)
    cells.coarsen(data)
    require(len(item['sides']) == 2 and np.array_equal(data.sum((2,3,4)), [
        side['volumes'] for side in item['sides']]), 'Local volume mismatch')
    return data


def write_one(out, row, pair, reference):
    i = row['i']
    name = out/f'{i:03}.npy'
    item = dict(i=i, source=row.get('segmentation'), reason='upstream', file=None, sides=None)
    if not row['accepted']:
        require(pair is None and reference is None, 'Unexpected input after rejection')
    else:
        require(space.changes(row, pair) == reference, 'Input projection no longer matches')
        labels, frame = pair[2:4]
        data, sides = cells.pair(labels, frame)
        low = None if data is None else cells.coarsen(data)
        check.verify(labels, data, sides, low)
        item.update(reason='support' if data is None else None, sides=sides)
        if data is not None:
            tmp = name.with_suffix('.pending')
            require(not name.is_symlink() and not tmp.is_symlink(), 'Unsafe cell location')
            if not name.exists():
                with tmp.open('wb') as f:
                    np.save(f, data, allow_pickle=False)
                tmp.replace(name)
            item.update(file=digest(name))
            require(np.array_equal(data, load_one(out, i, item)), 'Local tissue counts changed')
    if item['reason']:
        require(load_one(out, i, item) is None, 'Bad local exclusion')
    capture.store(name.with_suffix('.json'), item)
    return item


def summarize(items):
    valid = [v for v in items if v['reason'] is None]
    sides = [s for row in valid for s in row['sides']]
    result = dict(planned=len(items), accepted=len(valid),
                  upstream=sum(r['reason']=='upstream' for r in items),
                  support=sum(r['reason']=='support' for r in items))
    require(result['planned'] == result['accepted']+result['upstream']+result['support']
            and len(sides) == 2*len(valid), 'Incomplete flow')
    if sides:
        result.update(boxes=len(sides), padded=sum(s['padding']>0 for s in sides),
                      partial=sum(s['outside']>0 for s in sides),
                      outside=sum(s['outside'] for s in sides), tissue=sum(s['count'] for s in sides),
                      excluded_voxels=sum(s['padding'] for s in sides),
                      cells=len(sides)*8*(int(np.prod(cells.FINE))+int(np.prod(cells.LOW))))
    return result


def verify(root):
    folder = root/FOLDER
    stage = read(folder/'index.json')
    rows = prep.validate(root, verify=False)
    require(not folder.is_symlink() and method(root) == read(folder/'method.json') ==
            stage['method'] and stage['summary'] == summarize(stage['records']),
            'Wrong local study input or method')
    available, tensors = [], []
    for i, (r, entry) in enumerate(zip(rows, stage['records'], strict=True)):
        path = folder/f'{i:03}.json'
        require(i == r['i'] == entry['i'] and not path.is_symlink() and read(path) == entry
                and entry['source'] == r.get('segmentation')
                and r['accepted'] == (entry['reason'] != 'upstream'), 'Mismatched source')
        data = load_one(folder, i, entry)
        available.append(dict(r, accepted=data is not None))
        tensors.append(data)
    expected = {f'{i:03}.npy' for i, t in enumerate(tensors) if t is not None}
    require({q.name for q in folder.glob('*.npy')} == expected, 'Unaccounted local field')
    return available, tensors, stage


def build(root):
    out = root/FOLDER
    require(not out.is_symlink(), 'Unexpected extraction directory')
    private(out)
    origin = method(root)
    capture.store(out/'method.json', origin)
    rows, receipts, stamps = space.verify(root)
    source = read(root/space.FOLDER/'comparison.json')['records']
    records = []
    for i, (row, cert, stamp, ref) in enumerate(zip(rows, receipts, stamps, source, strict=True)):
        require(i == row['i'], 'Unexpected input order')
        pair = space.pair(root, row, cert, stamp) if row['accepted'] else None
        entry = write_one(out, row, pair, ref)
        records.append(entry)
        del pair
        if (i+1) % 20 == 0:
            print('L11 · counted and cross-checked', i+1, 'of', len(rows), flush=True)
    require(method(root) == origin and space.verify(root) == (rows, receipts, stamps),
            'Original study changed during extraction')
    item = dict(method=origin, records=records, summary=summarize(records))
    capture.store(out/'index.json', item)
    require(verify(root)[2] == item, 'New index changed')
    print('L11 · technical input counts', item['summary'])


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    build(cli.parse_args().root)
