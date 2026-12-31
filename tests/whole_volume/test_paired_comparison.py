"""Small artificial pairs for WHV-V3. No clinical data, weights or source files."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
import nibabel as nib
import numpy as np

from cortex.study import paired_comparison as c, paired_masks as p
from cortex.study import paired_regions as regions
from cortex.study.prepare import digest


def single(change, flag=False):
    a = np.zeros((18, 20, 34), dtype='u1')
    a[5:9, 8:12, 6:10] = 17
    a[7:11, 8:12, 20:24] = 53
    pair = regions.estimated(a, np.eye(4))
    mat = np.eye(4)
    mat[2, 3] = change
    result, reason = c.compare(pair, pair, mat)
    return dict(result=result, problem=reason, qc=True, forward=True, reverse=True, estimate=True,
                cycle=dict(flagged=flag, maximum=4. if flag else .1, center=.1))


def missing():
    return dict(estimate=False, problem='segmentation', qc=None, forward=False, reverse=False,
                cycle=dict(flagged=True, maximum=None, center=None))


class PairedComparison(TestCase):
    def test_synthetic_screen(self):
        q = single(1)
        s = c.summary_values(q)
        self.assertEqual(set(s), set(c.METRICS))
        self.assertEqual(s['dice'], .75)
        self.assertEqual(s['shift_high'], .75)
        self.assertEqual(s['shift_low'], .25)
        self.assertEqual(s['direction_change'], 0.)
        self.assertEqual(s['signed_volume'], 0.)
        self.assertEqual(s['absolute_volume'], 0.)
        q['result']['R+2'] = None
        q['qc'] = False
        self.assertNotIn('shift_mean', c.summary_values(q))
        self.assertNotIn('passing_qc', c.summary_values(q))

    def test_difference_in_common_people(self):
        failed = missing()
        low, high = single(2), single(0, flag=True)
        # Paired cases have a stable .5 improvement. An unmatched record would
        # change a difference of marginal means.
        rows = {pair: (high if pair[1] == '7t' else low) for pair in p.SCHEDULE}
        rows[1, '7t'] = failed
        rows[1, '3t'] = high
        report = c.aggregate(rows)
        q = report['results'][c.DIFFERENCE]
        self.assertEqual(q['dice']['mean'], .5)
        self.assertEqual(q['dice']['interval'], [.5, .5])
        self.assertEqual(q['dice']['n'], 19)
        self.assertEqual(q['dice']['bounds'], [8.5/20, 9.5/20])
        self.assertEqual(q['unflagged']['n'], 0)
        self.assertEqual(report['results']['7t']['dice']['bounds'], [.95, 1.])
        self.assertEqual(report['flow']['7t']['missing'], {'segmentation': 1})
        self.assertEqual(report['flow']['3t']['flagged'], 1)
        self.assertEqual(report, c.aggregate(rows))
        del rows[1, '3t']
        with self.assertRaises(ValueError):
            c.aggregate(rows)

    def test_missing_fields_keep_the_observed_half(self):
        perfect, absent = single(0), missing()
        rows = {k: perfect for k in p.SCHEDULE}
        rows[1,'3t'] = absent
        rows[2,'7t'] = absent
        rows[3,'3t'] = rows[3,'7t'] = absent
        q = c.aggregate(rows)['results'][c.DIFFERENCE]['dice']
        self.assertEqual(q['n'], 17)
        self.assertEqual(q['mean'], 0.)
        self.assertEqual(q['bounds'], [-.1, .1])
        rows = {k: perfect if k[1]=='7t' else absent for k in p.SCHEDULE}
        q = c.aggregate(rows)['results'][c.DIFFERENCE]['dice']
        self.assertEqual(q['n'], 0)
        self.assertEqual(q['bounds'], [0., 1.])
        self.assertIsNone(q['mean'])

    def test_no_eligible_comparisons(self):
        report = c.aggregate({pair: missing() for pair in p.SCHEDULE})
        for name in ('3t', '7t', c.DIFFERENCE):
            result = report['results'][name]['dice']
            self.assertIsNone(result['mean'])
            self.assertIsNone(result['interval'])
            self.assertEqual(result['bounds'], [-1. if name == c.DIFFERENCE else 0., 1.])

    def test_tracing_and_display(self):
        with TemporaryDirectory() as d:
            dest = Path(d)
            labels = np.zeros((18, 20, 34), dtype='u1')
            grid = dict(shape=labels.shape, frame=np.eye(4))
            known = {}
            for s, x in [('L', 6), ('R', 20)]:
                arr = np.zeros_like(labels)
                arr[5:9, 8:12, x:x+4] = 2
                labels[arr > 0] = regions.LABELS[s]
                arr[2:4, 6, x] = 5
                img = nib.Nifti1Image(arr.transpose(2, 1, 0), np.eye(4))
                img.header.set_xyzt_units('mm')
                path = dest / f'ref-01-{s}.nii.gz'
                nib.save(img, path)
                known[path.name] = dict(file_sha256=digest(path))
            pair = c.traced(dest, known, 1, grid)
            self.assertEqual(pair['L'].count, 64)
            self.assertEqual(pair['R'].count, 64)
            path = dest / (p.key(1, '3t') + '.npz')
            np.savez(path, mask=labels, frame=np.eye(4))
            receipt = dict(accepted=True, quality=True, name=p.key(1, '3t'), hash=digest(path))
            alignment = dict(forward=dict(matrix=np.eye(4)), reverse=None, display=grid,
                             target=grid, key=receipt['name'])
            out = c.analyze(dest, dest, known, (1, '3t'), receipt, alignment)
            self.assertIsNone(out['problem'])
            self.assertEqual(c.summary_values(out)['dice'], 1.)
            self.assertNotIn('unflagged', c.summary_values(out))
            q = np.eye(4)
            q[1, 3] = .025
            bad = dict(grid, frame=q)
            with self.assertRaises(ValueError):
                c.traced(dest, known, 1, bad)
            with self.assertRaises(ValueError):
                c.inferred(dest, 1, '3t', bad, receipt, alignment)
            with self.assertRaises(ValueError):
                c.analyze(dest, dest, known, (2, '3t'), receipt, alignment)

    def test_separate_failure_classifications(self):
        a = dict(accepted=False, name='01-3t')
        b = dict(key='01-3t', forward=None)
        row = c.analyze(None, None, None, (1, '3t'), a, b)
        self.assertEqual(row['problem'], 'segmentation')
        row = c.analyze(None, None, None, (1, '3t'), dict(a, accepted=True, quality=False), b)
        self.assertEqual(row['problem'], 'registration')
