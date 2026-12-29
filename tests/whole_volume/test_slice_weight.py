"""Synthetic weighted pooling, valid omissions, calibrated decisions and missing scans."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from cortex import networks
from cortex.study import fit, slice_weight as s, weight_eval as e, weight_motion as motion


def clean_data():
    d = object.__new__(fit.Partition)
    d.arm, d.valid = 'E', None
    gen = torch.Generator().manual_seed(59713)
    d.x = torch.randn(16, 2, 16, 16, 16, generator=gen)
    d.x[:, 1] = torch.rand(16, 16, 16, 16, generator=gen)
    d.x[:, :, :2] = 0
    d.y = torch.tensor([0., 1.] * 8)
    d.folds = fit.split_folds(d.y.numpy())
    return d


class Pooling(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(101)
        self.threads = torch.get_num_threads()
        torch.set_num_threads(2)

    def tearDown(self):
        torch.set_num_threads(self.threads)

    def test_same_start_and_uniform_support_match_reference(self):
        x = clean_data().x[:3].clone()
        x[:, 1] = 1.
        y = None
        for a in ('B', 'M', 'O'):
            torch.manual_seed(809)
            model = networks.make_model(a) if a == 'B' else s.VolumePool(a)
            z = model(x[:, :1] if a == 'B' else x)
            if y is not None:
                torch.testing.assert_close(y, z, rtol=0., atol=1.e-7)
            y = z

    def test_empty_positions_and_bounded_reweighting(self):
        area = torch.tensor([[0., .1, .8, .1], [.125, .875, 0., 0.]])
        evidence = torch.tensor([[0., 1.e6, -1.e6, 38.], [-1.e5, 1.e6, 0., 0.]])
        weight = s.reweight(area, evidence)
        self.assertTrue(torch.all(weight >= area*.25))
        torch.testing.assert_close(weight.sum(1), torch.ones(2))
        self.assertTrue(torch.equal(area == 0, weight == 0))
        ratio = area[0] * torch.tensor([1., 4., .25, 4.])
        torch.testing.assert_close(weight[0], .25*area[0] + .75*ratio/ratio.sum())
        with self.assertRaises(ValueError):
            s.reweight(area, evidence[:, :3])

    def test_channel_validation_and_explicit_support(self):
        x = clean_data().x
        s.validate_input(x)
        for y in (x[:, :1], x * float('nan'), x * 0, -x, x * 8):
            with self.assertRaises(ValueError):
                s.validate_input(y)
        net = s.VolumePool('O')
        with self.assertRaises(ValueError):
            net(x, torch.ones(1))
        with self.assertRaises(ValueError):
            net(x[:, :1])
        with self.assertRaises(ValueError):
            s.VolumePool('B')

    def test_gradient_all_occupied_planes_and_permutation(self):
        x = clean_data().x[:2].requires_grad_(True)
        net = s.VolumePool('O')
        z, w, area, logits = net(x, capture=True)
        torch.testing.assert_close(w, area)
        torch.testing.assert_close(z, (logits*w).sum(1))
        z.sum().backward()
        self.assertGreater(float(net.direction.grad.abs().sum()), 0.)
        self.assertTrue(torch.equal(x.grad[:, 0].abs().sum((-2, -1)) > 0, area > 0))
        with torch.no_grad():
            net.direction.normal_()
            other = net(x)
            order = torch.randperm(16)
            torch.testing.assert_close(other, net(x[:, :, order]), atol=1.e-6, rtol=0.)
            x[:, 0, :2] = 45
            torch.testing.assert_close(other, net(x), atol=1.e-6, rtol=0.)

    def test_omitted_labels_and_images_never_affect_the_fit(self):
        for arm in s.ARMS:
            data = clean_data()
            data.folds, fold = s.base.split(data.folds, (0, 1))
            a, row = s.run(data, arm, 809, fold, epochs=2)
            data.y[row['excluded_ids']] = 1. - data.y[row['excluded_ids']]
            data.x[row['excluded_ids'], 0] += 100
            b, replay = s.run(data, arm, 809, fold, epochs=2)
            self.assertFalse(set(row['excluded_ids']) & set(row['training_ids']))
            self.assertEqual(len(row['training_ids']), 8)
            self.assertEqual(row['history'], replay['history'])
            self.assertEqual(row['train_logits'], replay['train_logits'])
            self.assertNotEqual(row['excluded_logits'], replay['excluded_logits'])
            for p, q in zip(a.parameters(), b.parameters(), strict=True):
                self.assertTrue(torch.equal(p, q))

    def test_missing_or_changed_records_and_weights(self):
        data = clean_data()
        net, row = s.run(data, 'M', 101, 1, epochs=2)
        with tempfile.TemporaryDirectory() as tmp, patch.object(networks, 'EPOCHS', 2):
            path = Path(tmp)/'model.pt'
            torch.save(net.state_dict(), path)
            row.update(omitted=[1], model_hash=s.digest(path))
            args = ((1,), 101, 'M', data.folds, path, 'cpu')
            s.check_record(row, *args)
            s.load(path, 'M', row['model_hash'])
            for edit in ({'excluded_ids':[]}, {'train_logits':[]}, {'history':[]}, {'omitted':[]},
                         {'model_hash':'changed'}, {'training_ids':[]}, {'device':'other'}):
                with self.assertRaises(ValueError):
                    s.check_record({**row, **edit}, *args)
            path.write_bytes(b'changed')
            with self.assertRaises(ValueError):
                s.load(path, 'M', row['model_hash'])

    def test_plane_contributions_and_unsupported_guarantee(self):
        area = np.r_[np.zeros(14), np.full(50, .02)]
        inside = area > 0
        logits = np.linspace(-.1, .1, 64)
        expected = area @ logits
        metrics = e.audit_weights(area, area, logits, expected, inside)
        self.assertAlmostEqual(metrics['effective'], 50.)
        self.assertEqual(metrics['distance'], 0.)
        self.assertEqual(metrics['occupied'], 50)
        thin = area.copy()
        thin[-1] = .001
        thin[-2] += .019
        for weight, logit in ((area, expected+.1), (thin, thin@logits), (area[::-1], expected),
                              (area*2, expected*2), (area*np.nan, expected)):
            with self.assertRaises(ValueError):
                e.audit_weights(area, weight, logits, logit, inside)

    def test_area_intervention_with_actual_64_positions(self):
        array = np.zeros((2,64,64,64), 'f')
        array[1, 4:60, 7:56, 5:56] = 1
        array[0] = np.random.default_rng(101).normal(size=array[1].shape) * array[1]
        cal = dict(slope=1.3, offset=-.2, threshold=.54)
        for a in s.ARMS:
            models = [s.VolumePool(a).eval() for _ in range(3)]
            if a == 'O':
                with torch.no_grad():
                    for net in models:
                        net.direction.normal_()
            item = e.score((models, cal), array)
            self.assertGreaterEqual(item['floor'], .25)
            self.assertEqual(item['average']['occupied'], 56)
            self.assertLess(item['max_error'], 1.e-5)
            if a == 'M':
                self.assertEqual(item['p'], item['area_p'])
            else:
                self.assertGreater(item['average']['distance'], 0.)
                self.assertNotEqual(item['p'], item['area_p'])

    def test_tied_decisions_are_flagged(self):
        check = e.preserve({'p':.49999999}, .5, .5)
        self.assertTrue(check['changed'])
        with self.assertRaises(ValueError):
            e.preserve({'p':.48}, .5, .5)
        with self.assertRaises(ValueError):
            e.probability([.1, .8], dict(slope=1., threshold=.5, offset=0.))

def synthetic_clinical():
    y = [0, 1] * 6
    people = []
    for i, outcome in enumerate(y):
        data = {a:(.2+.6*outcome if a in ('O', 'E') else .9) for a in e.REPORT}
        levels = {key:dict(data) for key in e.p2.LEVELS}
        if i == 0:
            levels[e.p2.LEVELS[1]] = {}
        summaries = {arm:dict(p=data[arm], area_p=.9, average=dict(occupied=42,
                     effective=32, distance=0., nine=.2), floor=.3, max_error=0.) for arm in s.ARMS}
        people.append(dict(levels=levels, cutoffs={arm:.5 for arm in data}, pooling=summaries))
    return y, people


def motion_pair():
    cases = []
    for i in range(5):
        for j, level in enumerate(motion.CONDITIONS):
            if i == 2 and j == 2:
                continue
            item = dict(participant=i, condition=level)
            if (i, j) not in ((0, 2), (1, 0)):
                item.update(scores=dict(O=.35+.05*j, M=.45+.1*j))
            cases.append(item)
    return cases


class WeightOutcomes(unittest.TestCase):
    def test_paired_failure_denominators_never_count_seeds(self):
        y, people = synthetic_clinical()
        stats = e.clinical_summary(y, people, reps=120)
        json.dumps(stats, allow_nan=False)
        o = stats['models']['O']
        diff = stats['differences']['O_M']
        self.assertEqual(diff['clean']['balanced']['mean'], .5)
        self.assertEqual(diff['clean']['gained'], 6)
        self.assertEqual(diff['clean']['lost'], 0)
        self.assertEqual(diff['absolute_drift']['n'], 11)
        self.assertEqual(o['views'][e.p2.LEVELS[1]]['cn_failed'], 1)
        self.assertAlmostEqual(o['average']['balanced']['mean'], 35./36.)
        self.assertAlmostEqual(o['average']['coverage']['mean'], 35./36.)
        self.assertEqual(stats['pooling']['O']['changes'], 6)
        self.assertEqual(stats['pooling']['M']['changes'], 0)
        with self.assertRaises(ValueError):
            e.clinical_summary(y, people[:-1], reps=50)

    def test_motion_alignment_missingness_and_sign(self):
        rows = motion_pair()
        cuts = dict(M=.5, O=.5)
        level = motion.CONDITIONS[2]
        result = motion.matched(list(reversed(rows)), cuts, level)
        self.assertEqual(result['people'], 5)
        self.assertEqual(result['paired'], 2)
        self.assertEqual(result['missing'], dict(no_acquisition=1, standard_failed=1, motion_failed=1))
        self.assertAlmostEqual(result['change']['mean'], -.1)
        self.assertEqual(result['models']['M']['changed'], 2)
        self.assertEqual(result['models']['O']['changed'], 0)
        self.assertAlmostEqual(result['flip_difference']['mean'], -1.)
        self.assertEqual(result, motion.matched(rows, cuts, level))
        json.dumps(result, allow_nan=False)
        for invalid in (rows + [rows[0]], rows[1:], [dict(rows[0], scores=dict(O=.3))]+rows[1:]):
            with self.assertRaises(ValueError):
                motion.matched(invalid, cuts, level)

    def test_every_decision_condition_is_required(self):
        y, people = synthetic_clinical()
        stats = e.clinical_summary(y, people, reps=120)
        result = motion.matched(motion_pair(), dict(M=.5, O=.5), motion.CONDITIONS[-1])
        self.assertTrue(motion.decision(stats, result)['recommend_fresh_test'])
        for invalid in (None, dict(n=1, mean=-.1), dict(n=4, mean=.001)):
            self.assertFalse(motion.decision(stats, dict(change=invalid))['recommend_fresh_test'])
        for k, value in (('scored', 5), ('collapsed', True), ('auroc', None), ('auroc', .01)):
            bad = deepcopy(stats)
            bad['models']['O']['views']['clean'][k] = value
            self.assertFalse(motion.decision(bad, result)['recommend_fresh_test'])
        stats['differences']['O_M']['clean']['balanced']['ci'][0] = 0.
        self.assertFalse(motion.decision(stats, result)['recommend_fresh_test'])

    def test_lock_requires_a_separate_receipt(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'slice-weighting').mkdir()
            (root/'slice-weighting/lock.json').write_text('{}')
            (root/'slice-weighting-selection.sha256').write_text('changed')
            with self.assertRaisesRegex(ValueError, 'archived'):
                s.check_receipt(root)

    def test_repetition_preserves_the_parent_dependency(self):
        from cortex.study import weight_repeat as replay
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'p2').mkdir()
            parent = root/'p2/lock.json'
            parent.write_bytes(b'first')
            original = dict(method=dict(inputs=dict(nested=s.digest(parent))), fits={})
            for arm in s.ARMS:
                folder = root/'slice-weighting'/arm
                folder.mkdir(parents=True)
                files = original['fits'][arm] = {}
                for pair in s.SPLITS:
                    for seed in networks.SEEDS:
                        key = s.base.name(pair, seed)
                        file = folder/(key+'.pt')
                        file.write_bytes(b'example')
                        meta = folder/(key+'.json')
                        meta.write_text(json.dumps(dict(model_hash=s.digest(file), seconds=2.,
                                                        history=list(range(36)))))
                        files[key] = dict(weights=s.digest(file), record=s.digest(meta))
            out = replay.normalize(original, root, 'verified')
            self.assertEqual(out['method']['inputs']['nested'], 'verified')
            self.assertEqual(original['method']['inputs']['nested'], s.digest(parent))
            with self.assertRaises(ValueError):
                replay.normalize(dict(original, fits={'M':{}}), root, 'verified')
            file.write_bytes(b'changed')
            with self.assertRaises(ValueError):
                replay.normalize(original, root, 'verified')
            file.write_bytes(b'example')
            parent.write_bytes(b'second')
            with self.assertRaises(ValueError):
                replay.normalize(original, root, 'verified')
