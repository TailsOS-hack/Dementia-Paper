"""WHV-L17. Project the verified exclusions onto separate analysis inputs."""
from __future__ import annotations

from collections import Counter
from pathlib import Path

from cortex.study import brainlat_prepare as prep, release_resolution as review
from cortex.study.prepare import digest, require


REASON = 'source_conflict'


def signature(root):
    record = root/review.rem.OUT/review.RECEIPT
    require(record.is_file() and not record.is_symlink(), 'No independent integrity receipt')
    return dict(proof=digest(record), method=digest(Path(__file__)),
                comparison=digest(Path(review.__file__)), plan=digest(review.rem.PLAN))


def verified(root):
    stamp = signature(root)
    blocks = review.verified(root)
    require(len(blocks) == 3 and all(isinstance(g, frozenset) and
            all(type(i) is int and 0 <= i < n for i in g)
            for g, n in zip(blocks, (404, 115, 68), strict=True)) and
            signature(root) == stamp, 'Review changed or invalid exclusion index')
    return blocks


def covered(origin, held):
    require(origin['center'] in ('Besga', 'COB', 'CLB') and type(origin['index']) is int,
            'Invalid source reference')
    return origin['center'] != 'Besga' and origin['index'] in held


def project(rows, held):
    """Skip disputed inputs. Preserve prior failures and all planned denominators."""
    amended = []
    for i, row in enumerate(rows):
        o = row['origin']
        require(row['i'] == i and type(row['accepted']) is bool, 'Unexpected input order')
        if covered(o, held):
            if row['accepted']:
                require(not o['issues'] and 'tensor' in row, 'Unexpected accepted conflict')
                row = dict(i=i, origin=dict(o, issues=[REASON]), accepted=False, stage='intake',
                           failure=REASON)
            require(not row['accepted'] and 'tensor' not in row and row['failure'],
                    'Blocked input remains accessible')
        amended.append(row)
    return amended


def records(root):
    held, _, _ = verified(root)
    return project(prep.validate(root), held)


def losses(rows):
    return Counter((v['origin']['center'], 'AD' if v['origin']['y'] else 'CN') for v in rows
                   if v.get('failure') == REASON)


def competing(links, blocked):
    result = []
    for i, (r, s) in enumerate(links):
        require(r['index'] == i and (not s['previous'] or i in blocked)
                and ('duplicate' not in s['issues'] or i in blocked),
                'Unreviewed earlier image or duplicate')
        issues = list(s['issues'])
        if i in blocked and not issues:
            issues.append(REASON)
        result.append(dict(index=i, center=r['center'], issues=issues, digest=s['digest'],
                           pixel=s.get('pixel'), receipt=s['receipt']))
    require(blocked.issubset(range(len(links))), 'Unbound competing record')
    return result
