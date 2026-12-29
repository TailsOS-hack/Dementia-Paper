"""Synthetic intake, frame, restart and exclusion checks for WHV-V3."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import zipfile
import nibabel as nib
import numpy as np
from cortex.study import paired_masks as masks, paired_release as src


def image():
    a = np.eye(4)
    a[:3, :3] = [[0, 0, -1.2], [1.1, 0, 0], [0, .8, 0]]
    a[:3, 3] = [25, -13, 42]
    im = nib.Nifti1Image(np.arange(120, dtype='i2').reshape(4, 5, 6), a)
    im.header.set_xyzt_units('mm')
    im.set_qform(a, 1)
    im.set_sform(a, 1)
    return im


class TestPairedRelease(unittest.TestCase):
    def test_selection(self):
        for t in src.FIELDS:
            self.assertEqual(len(src.members(t)), 20)
            for choices in src.members(t).values():
                for k in choices:
                    self.assertTrue(k.endswith('_T1w.nii.gz'))
                    self.assertNotIn('ND', k)
                    self.assertNotIn('run-2', k)
        self.assertEqual(len(src.members('manual')), 61)
        with self.assertRaises(ValueError):
            src.members('alternative')

    def test_ambiguous_run(self):
        with TemporaryDirectory() as x:
            p = Path(x) / 'examples.zip'
            valid = src.members('7t')
            sample = next(iter(valid.values()))
            with zipfile.ZipFile(p, 'w') as z:
                for names in valid.values():
                    z.writestr(names[0], b'test')
                z.writestr(sample[1].replace('_run-1', '_run-2'), b'not selected')
                z.writestr('../../bad', b'unrelated')
            with zipfile.ZipFile(p) as z:
                self.assertEqual(len(src.collect(z, '7t')), 20)
                with self.assertRaises(ValueError):
                    src.collect(z, '3t')
            with zipfile.ZipFile(p, 'a') as z:
                z.writestr(sample[1], b'ambiguous')
            with zipfile.ZipFile(p) as z, self.assertRaises(ValueError):
                src.collect(z, '7t')

    def test_cannot_swap_members(self):
        valid = src.members('3t')
        rows = {key: dict(file_sha256=src.sha(key.encode()), entry_sha256=src.sha(paths[0].encode()),
                          bytes=100, crc=777) for key, paths in valid.items()}
        bound = {k: [v['bytes'], v['crc'], v['entry_sha256']] for k, v in rows.items()}
        proof = src.sha(json.dumps(bound, sort_keys=True, separators=(',', ':')).encode())
        with self.assertRaises(ValueError):
            src.validate(rows, '3t')
        with patch.dict(src.PACKAGES, {'3t': ('example', 0, '', proof)}):
            src.validate(rows, '3t')
            a, b = list(valid)[:2]
            with self.assertRaises(ValueError):
                src.validate({**rows, a: rows[b], b: rows[a]}, '3t')
            for changes in [dict(bytes=101), dict(crc=5), dict(file_sha256=rows[b]['file_sha256']),
                            dict(file_sha256='x'), dict(bytes=True)]:
                with self.subTest(changes=changes), self.assertRaises(ValueError):
                    src.validate({**rows, a: {**rows[a], **changes}}, '3t')
            del rows[b]
            with self.assertRaises(ValueError):
                src.validate(rows, '3t')

    def test_private(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            p = src.folder(root)
            dest = p / 'file.bin'
            dest.write_bytes(b'first')
            dest.chmod(0o400)
            actual = src.inspect(dest, 'selected.bin')
            self.assertEqual(actual['file_sha256'], src.sha(b'first'))
            link = p / 'link'
            link.symlink_to(dest)
            with self.assertRaises(ValueError):
                src.inspect(link, 'selected.bin')
            dest.chmod(0o644)
            with self.assertRaises(ValueError):
                src.inspect(dest, 'selected.bin')
            p.chmod(0o755)
            with self.assertRaises(ValueError):
                src.folder(root)


class TestPairedMasks(unittest.TestCase):
    def test_orientation_and_origin(self):
        im = image()
        mat = masks.frame(im)
        point = mat @ [2., 1., 3., 1.]
        self.assertTrue(np.allclose(point, [42.8, -9.7, 22.6, 1.]))
        self.assertTrue(np.allclose(masks.SAR_TO_LPS @ point, [-22.6, 9.7, 42.8, 1.]))
        with TemporaryDirectory() as d:
            path = Path(d) / 'sample.nii.gz'
            nib.save(im, path)
            raw = im.get_fdata(dtype=np.float32).transpose(2, 1, 0)
            self.assertLess(masks.confirm(path, raw, mat), .0001)
            with self.assertRaises(ValueError):
                masks.confirm(path, raw[::-1], mat)
            for delta in (.021, 1.):
                modified = mat.copy()
                modified[2, 3] += delta
                with self.assertRaises(ValueError):
                    masks.confirm(path, raw, modified)

    def test_reject_ambiguous_units_reflections_and_shear(self):
        for problem in ['units', 'frame', 'shear', 'flip', 'shift']:
            im = image()
            s = im.get_sform()
            if problem == 'units':
                im.header.set_xyzt_units('meter')
            elif problem == 'frame':
                im.set_qform(None, 0)
                im.set_sform(None, 0)
            else:
                if problem == 'shear':
                    s[0, 0] += .009
                elif problem == 'flip':
                    s[:, 0] *= -1
                else:
                    s[1, 3] += .03
                im.set_sform(s, 1)
            with self.subTest(problem=problem), self.assertRaises(ValueError):
                masks.frame(im)

    def test_records(self):
        self.assertEqual(len(set(masks.SCHEDULE)), 40)
        with self.assertRaises(ValueError):
            masks.key(0, '3t')
        with TemporaryDirectory() as d:
            out = Path(d)
            name = masks.key(1, '3t')
            path = out / (name + '.json')
            item = dict(receipt='r',name=name,accepted=False,failure='segmentation')
            a = masks.lock(path, item)
            self.assertEqual(a, masks.lock(path, item))
            self.assertFalse(masks.check(out, 'r', 1, '3t')['accepted'])
            with self.assertRaises(ValueError):
                masks.check(out, 'other', 1, '3t')
            with self.assertRaises(ValueError):
                masks.lock(path, dict(item, receipt='other'))
            (out / (name + '.npz')).write_bytes(b'unexpected')
            with self.assertRaises(ValueError):
                masks.check(out, 'r', 1, '3t')
