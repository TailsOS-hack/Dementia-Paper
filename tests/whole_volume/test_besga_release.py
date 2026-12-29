"""Entirely fictional tables and ZIP members. No real identifiers or MRI files."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile
import hashlib
import unittest

import numpy as np

from cortex.study import besga_release as b


def rows():
    return [dict(Subject=group, id=str(i), Age=str(58 + i % 26), gender=str(1 + i % 2))
            for group, n in b.SOURCE_COUNTS.items() for i in range(n)]


def md5(data):
    return hashlib.md5(data, usedforsecurity=False).hexdigest()


class SourceCheck(unittest.TestCase):
    def test_reconstruction_is_label_stratified_and_order_invariant(self):
        expected, all_keys = b.release_split(rows())
        self.assertEqual(len(all_keys), 78)
        self.assertEqual(len(expected), 43)
        self.assertFalse(any(p.key.startswith('tb_') for p in expected))
        self.assertEqual([(s, sum(p.split == s for p in expected)) for s in ('train', 'val')],
                         [('train', 32), ('val', 11)])
        self.assertEqual(sum(p.y for p in expected[:32]), 21)
        self.assertEqual(sum(p.y for p in expected[32:]), 7)
        self.assertEqual((expected, all_keys), b.release_split(reversed(rows())))
        changed = rows()
        for r in changed:
            r.update(Age='90', gender='1' if r['gender'] == '2' else '2')
        self.assertEqual([(p.key, p.split) for p in expected],
                         [(p.key, p.split) for p in b.release_split(changed)[0]])

    def test_reject_ambiguous_or_unsafe_keys_and_unexpected_fields(self):
        for edit in ({'id': '../scan'}, {'id': '1'}, {'Subject': 'other'}, {'Age': 'nan'},
                     {'Age': '121'}, {'gender': '?'}, {'id': ''}):
            items = rows()
            items[0].update(edit)
            with self.assertRaises(ValueError):
                b.release_split(items)
        with self.assertRaises(ValueError):
            b.release_split(rows()[1:])

    def test_reject_directory_or_clinical_checksum_mismatch(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / 'file'
            path.write_bytes(b'no')
            with self.assertRaises(ValueError):
                b.read_clinical(path)
            for full in (False, True):
                with self.assertRaises(ValueError), b.inventory(path, full):
                    self.fail()

    def test_never_open_non_development_members_or_registered_derivatives(self):
        expected, keys = b.release_split(rows())
        with TemporaryDirectory() as folder:
            root = Path(folder)
            archive = root / 'MRI.zip'
            clinical = root / 'Table.zip'
            targets = set(p.member for p in expected)
            with ZipFile(archive, 'w') as out:
                for k in sorted(keys):
                    out.writestr('T1_original/' + k + '.nii.gz', k.encode())
                    out.writestr('normalized/' + k + '.nii.gz', b'avoid')
            with ZipFile(clinical, 'w') as out:
                lines = [','.join(r.values()) for r in rows()]
                out.writestr(b.CLINICAL, 'Subject,id,Age,gender\n' + '\n'.join(lines))
            blob = archive.read_bytes()
            original = b.ZipFile.read
            opened = []

            def watch(obj, item):
                if item != b.CLINICAL:
                    self.assertIn(item.filename, targets)
                    opened.append(item.filename)
                return original(obj, item)

            with patch.multiple(b, T1_SIZE=len(blob), T1_MD5=md5(blob),
                                CLINICAL_MD5=md5(clinical.read_bytes()),
                                TAIL_SHA256=hashlib.sha256(blob).hexdigest(), TAIL_SIZE=len(blob)), \
                 patch.object(b.ZipFile, 'read', watch):
                selected, table = b.read_clinical(clinical)
                with b.inventory(archive, True) as z:
                    b.check_names(z, table)
                    with self.assertRaises(ValueError):
                        b.check_names(z, set())
                    for person in selected:
                        self.assertEqual(b.checked_bytes(z, person, None), person.key.encode())
                with b.inventory(archive, False) as z:
                    b.check_names(z, table)
                    p = selected[0]
                    dest = root / (p.key + '.nii.gz')
                    with self.assertRaises(ValueError):
                        b.checked_bytes(z, p, root)
                    dest.write_bytes(b'x' * len(p.key))
                    with self.assertRaises(ValueError):
                        b.checked_bytes(z, p, root)
                    dest.write_bytes(p.key.encode())
                    self.assertEqual(b.checked_bytes(z, p, root), p.key.encode())
            self.assertEqual(set(opened), targets)
            self.assertEqual(len(opened), 43)

    def test_cache_round_trip_and_tampering(self):
        image = np.arange(64, dtype='f4').reshape(4, 4, 4)
        ref = dict(sha256='source', atlas='example', y=0, code='1', split='train')
        with TemporaryDirectory() as folder:
            dest = Path(folder) / 'example.npz'
            expected = ref.copy()
            labels = (image > 16).astype('u1')
            with patch.object(b.prepare, 'segment', return_value=(labels, None, None)):
                b.process_cache(dest, expected, image, False)
                with self.assertRaises(FileExistsError):
                    b.process_cache(dest, ref.copy(), image, False)
            b.process_cache(dest, ref.copy(), image, True, expected)
            for edit in ({'code': '2'}, {'y': 1}, {'split': 'val'}, {'cache': 'changed'},
                         {'ml': 999}, {'sha256': 'other'}, {'extra': True}):
                with self.assertRaises(ValueError):
                    b.process_cache(dest, ref.copy(), image, True, {**expected, **edit})
            with self.assertRaises(ValueError):
                b.process_cache(dest, ref.copy(), image + 1, True, expected)

    def test_cannot_use_the_source_checkout(self):
        with self.assertRaises(ValueError):
            b.run(b.HERE, b.HERE, None, b.HERE, False)
