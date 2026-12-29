"""WHV-E3 on synthetic asymmetric solids and seeded, untrained networks."""
from __future__ import annotations

from dataclasses import replace
import json
from types import SimpleNamespace
from unittest import TestCase, mock

import numpy as np
from scipy.ndimage import gaussian_filter
import torch

from cortex import geometry, inference, intervention as e, networks
from cortex.study import attribution


def synthetic(shape=(12, 16, 20)):
    rng = np.random.default_rng(729)
    z, y, x = np.meshgrid(*(np.linspace(-1., 1., n) for n in shape), indexing='ij')
    radius = (z+.12)**2 + .9*(y-.17)**2 + 1.05*(x+.08)**2
    body = np.clip((.77-radius)*3., 0., 1.)
    body[0, 0, -1] = .07
    parts = [body*rng.uniform(.15, .95, size=shape), body]
    locations = rng.integers(0, 9, size=shape)
    parts.extend((locations==k)*body*.72 for k in range(8))
    return np.stack(parts).astype('f'), (z-.9*y+x*x+.6).astype('f')


def blur(x):
    return gaussian_filter(x, sigma=(0., 1.5, 1.5, 1.5), mode='constant', truncate=4.)


class Spy:
    def __init__(self):
        self.inputs = []

    def predict(self, x):
        self.inputs.append(x)
        return np.array([.2+.01*len(self.inputs)]), None


class Selection(TestCase):
    def test_against_original_implementation(self):
        x, support = synthetic()
        for shape in [(12, 16, 20), (28, 28, 28), (16, 4, 44)]:
            x, support = synthetic(shape)
            for sign in (1., -1.):
                with self.subTest(shape=shape, sign=sign):
                    design = e.choose(x, sign*support)
                    blocks = attribution.Blocks(x, sign*support)
                    rng = np.random.default_rng(730013)
                    focus = blocks.highest(.10)
                    np.testing.assert_array_equal(design.sets[0], focus)
                    for i, ids in enumerate(design.sets):
                        self.assertEqual(len(ids), len(set(ids)))
                        self.assertEqual(len(ids), len(focus))
                        self.assertEqual(blocks.fraction(ids), design.fractions[i])
                        selected = e.expand(shape, ids)
                        np.testing.assert_array_equal(blocks.mask(ids), selected)
                        self.assertEqual(int(selected.sum()), len(ids)*64)
                        if i:
                            self.assertFalse(set(focus) & set(ids))
                            control, metrics = blocks.control(focus, rng, low=(i==1))
                            np.testing.assert_array_equal(control, ids)
                            self.assertEqual(metrics['tissue_mismatch'], design.mismatch[i-1])
                            self.assertEqual(metrics['occupancy_mismatch'], design.occupancy[i-1])

    def test_ties_resolved_in_storage_order_and_repeated_stream(self):
        x = np.zeros((10, 4, 4, 80), 'f')
        x[1] = 1.
        field = np.ones_like(x[0])
        field[..., 8:20] = 4.
        first = e.choose(x, field)
        second = e.choose(x, field)
        self.assertEqual(first.sets[0].tolist(), [2, 3])
        self.assertEqual(first.mismatch, [0.]*5)
        self.assertEqual(sorted(first.sets[1].tolist()), [0, 1])
        for a, b in zip(first.sets, second.sets, strict=True):
            np.testing.assert_array_equal(a, b)
        field[...] = 0.
        field[..., 12] = 1.
        with self.assertRaises(e.Insufficient):
            e.choose(x, field)

    def test_unavailable_selections_do_not_invoke_classifier(self):
        x, support = synthetic()
        net = Spy()
        for s in (np.zeros_like(support), np.ones_like(support), -np.abs(support)):
            self.assertEqual(e.single(net, x, blur(x), None, s), dict(unavailable='support'))
        self.assertEqual(e.single(net, x, x.copy(), None, support), dict(unavailable='amount'))
        self.assertEqual(net.inputs, [])
        for m in (np.zeros_like(x), x[:, :4, :4, :4]):
            with self.assertRaises(e.Insufficient):
                e.choose(m, np.arange(m[0].size).reshape(m[0].shape))

    def test_reject_bad_data(self):
        x, support = synthetic()
        for n in (np.inf, np.nan, -np.inf):
            t = support.copy()
            t[0, 0, 0] = n
            with self.assertRaises(ValueError):
                e.choose(x, t)
        for bad in ([-1], [60], [1., 2.], [], [1, 1], [[3]]):
            with self.assertRaises(ValueError):
                e.expand(support.shape, np.array(bad))
        with self.assertRaises(ValueError):
            e.expand((4, 4, 3), np.array([0]))
        with self.assertRaises(ValueError):
            e.choose(x[:9], support)
        with self.assertRaises(ValueError):
            e.choose(x[:, :, :14], support[:, :14])
        for invalid in (np.ones(5), np.full(6, np.nan), -np.ones(6)*2):
            with self.assertRaises(ValueError):
                e.measures(invalid)


class ControlledChanges(TestCase):
    def test_edit_amount_and_outside_integrity(self):
        x, support = synthetic()
        saved = x.copy()
        blurred = blur(x)
        design = e.choose(x, support)
        patches, info = e.changes(x, blurred, design)
        factors = np.array(info['factors'])
        self.assertTrue(np.all((factors>0.) & (factors<=1.)))
        np.testing.assert_array_equal(factors.max(0), [1., 1.])
        net = Spy()
        drops = e.score_changes(net, x, patches, .53, True)
        self.assertEqual(len(net.inputs), 18)
        sizes = []
        for i, (mask, patch) in enumerate(patches):
            t = net.inputs[3*i:3*i+3]
            np.testing.assert_array_equal(t[0][1:], x[1:])
            np.testing.assert_array_equal(t[1][0], x[0])
            np.testing.assert_array_equal(t[2][0], t[0][0])
            np.testing.assert_array_equal(t[2][1:], t[1][1:])
            np.testing.assert_array_equal(t[2][:, mask], patch)
            for j, q in enumerate(t):
                self.assertFalse(np.shares_memory(q, x))
                np.testing.assert_array_equal(q[:, ~mask], x[:, ~mask])
                self.assertAlmostEqual(drops[e.CONDITIONS[j]][i], .53-.2-.01*(i*3+j+1))
            difference = np.abs(t[2].astype('d')-x).sum((1, 2, 3))
            actual = [difference[0], difference[1:].sum()]
            np.testing.assert_allclose(actual, info['amounts'], atol=1.e-6, rtol=.0001)
            sizes.append(actual)
        np.testing.assert_array_equal(saved, x)
        np.testing.assert_allclose(np.max(np.abs(np.array(sizes)-info['amounts']), 0), info['error'])

    def test_score_sign_ties_and_interaction(self):
        x, support = synthetic()
        for ad in (False, True):
            result = e.single(Spy(), x, blur(x), SimpleNamespace(probability=.26, called_ad=ad), support)
            json.dumps(result, allow_nan=False)
            m = result['effects']
            for j, k in enumerate(e.CONDITIONS):
                v = (.26-.2-.01*(np.arange(6)*3+j+1)) * (1. if ad else -1.)
                np.testing.assert_allclose(v, m[k]['drops'], atol=1.e-12)
                self.assertAlmostEqual(v[2:].mean(), m[k]['mean'])
                self.assertAlmostEqual(v[0]-v[2:].mean(), m[k]['extra'])
                self.assertAlmostEqual(abs(v[0])-np.abs(v[2:]).mean(), m[k]['absolute'])
            np.testing.assert_allclose(result['residual'], np.array(m['joint']['drops'])-
                                       m['anatomy']['drops']-m['signal']['drops'])
        self.assertEqual(e.measures([0.]*6)['extra'], 0.)
        net = mock.Mock()
        net.predict.return_value = np.array([np.nan]), None
        with self.assertRaises(ValueError):
            e.single(net, x, blur(x), SimpleNamespace(probability=.12, called_ad=True), support)

    def test_block_centers_in_display_coordinates(self):
        grid = geometry.axis_matrix([22., -10., 4.], [2.1, 2.1, 2.1])
        display = geometry.axis_matrix([-3., 7., 1.], [1., 1.13, 1.71])
        p = SimpleNamespace(grid=grid, target=(64, 64, 64))
        blocks = e.block_frame(p, display)
        for i in (0, 3, 39, 1063, 4095):
            zyx = np.array(np.unravel_index(i, (16, 16, 16)))
            for offset in (0., 1.5, 3.):
                physical = geometry.apply(grid, 4*zyx+offset)
                coord = geometry.apply(np.linalg.inv(display), physical)
                value = geometry.apply(blocks, coord)
                np.testing.assert_allclose(value, zyx+(offset+.5)/4.)
                np.testing.assert_array_equal(np.floor(value), zyx)
        altered = display.copy()
        altered[2, 1] = -.02
        with self.assertRaises(ValueError):
            e.block_frame(p, altered)
        with self.assertRaises(ValueError):
            e.block_frame(p, np.diag([1., -1., 1., 1.]))
        with self.assertRaises(ValueError):
            e.block_frame(SimpleNamespace(grid=grid, target=(60, 64, 64)), display)


class OriginalIdentity(TestCase):
    def setUp(self):
        n = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, n)
        torch.set_num_threads(2)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(9202)
            models = [networks.Spatial('E') for _ in range(3)]
        with torch.no_grad():
            for model in models:
                model.regional.weight.fill_(1.)
                model.fc.weight.mul_(.01)
        self.x = synthetic((64, 64, 64))[0]
        self.net = inference.Ensemble('E', models, dict(slope=.7, offset=.12, threshold=.5))
        self.expl = self.net.explain(self.x)

    def test_unchanged_real_architecture(self):
        saved = self.x.copy()
        original = self.expl
        self.assertTrue(original.called_ad)
        p = SimpleNamespace(grid=np.eye(4), target=(64, 64, 64))
        report = e.study(self.net, self.x, original, {}, p, np.eye(4))
        json.dumps(report, allow_nan=False)
        self.assertEqual(report['version'], 'WHV-E3')
        self.assertEqual(set(report['views']), {'original'})
        self.assertEqual(len(report['views']['original']['sets']), 6)
        np.testing.assert_array_equal(self.x, saved)
        fresh = self.net.explain(self.x)
        self.assertEqual(original.probability, fresh.probability)
        self.assertEqual(original.raw, fresh.raw)
        np.testing.assert_array_equal(original.signed, fresh.signed)

    def test_secondary_output_and_independent_packaged_replay(self):
        from cortex import scene
        from cortex.study.parity import verify_experiment
        project = SimpleNamespace(grid=np.eye(4), target=(64, 64, 64))
        case = SimpleNamespace(projector=project, features=self.x)
        labels = (self.x[1]>.1).astype('u1')
        structures = SimpleNamespace(original_labels=labels, labels=labels, display_frame=np.eye(4),
                                     to_display=lambda layer, _:layer.copy())
        current, viewed = {}, {}
        with mock.patch('cortex.sensitivity.source_profile', side_effect=ValueError('technical')):
            details, heat, _ = scene.scores(case, structures, self.net, comparison=viewed, experiment=current)
            self.assertIsNotNone(heat)
            self.assertEqual(set(current['views']), set(e.REFERENCES))
            self.assertTrue(all('effects' in q for q in current['views'].values()))
            def replay():
                return verify_experiment(self.net, case, np.eye(4), dict(analysis=details, experiment=current))
            proof = replay()
            self.assertEqual((proof['block_centers'],proof['edits'],proof['maximum']), (4096,54,0.))
            current['frame'][1][3] += .001
            with self.assertRaisesRegex(ValueError, 'positions'):
                replay()
            with mock.patch.object(e, 'study', side_effect=ArithmeticError('do not export')):
                replacement, old, _ = scene.scores(case, structures, self.net, comparison={}, experiment=current)
            self.assertEqual(current, {'unavailable':True})
            self.assertEqual(replacement, details)
            np.testing.assert_array_equal(heat, old)

    def test_changed_receipt_or_reference_rejected(self):
        for change in (dict(probability=.002), dict(called_ad=False), dict(threshold=.7),
                       dict(layer=(32, 32, 32)), dict(raw=[1., 2., 3.])):
            with self.subTest(keys=list(change)), self.assertRaises(ValueError):
                e.verify_original(self.net, self.x, replace(self.expl, **change))
        for bad in ({}, {'original': self.expl.signed+.1}, {'original': self.expl.signed, 'other': 0}):
            with self.assertRaises(ValueError):
                e.evaluate(self.net, self.x, self.expl, bad)
        altered = replace(self.expl, signed=self.expl.signed+.01)
        with self.assertRaises(ValueError):
            e.evaluate(self.net, self.x, altered, {'original': altered.signed})
        self.net.models[0].train()
        with self.assertRaises(ValueError):
            e.verify_original(self.net, self.x, self.expl)


class Reporting(TestCase):
    def test_fixed_cohorts_and_missing_results(self):
        from cortex.study import intervention_study as study
        x, support = synthetic()
        result = e.single(Spy(), x, blur(x), SimpleNamespace(probability=.3, called_ad=True), support)
        rows = []
        for split, n in (('train', 32), ('val', 11)):
            for i in range(n):
                views = dict(original=result if i>0 else dict(unavailable='support'),
                             foreground=dict(unavailable='map'),
                             tissue=result if i==1 else dict(unavailable='amount'))
                rows.append(dict(split=split, views=views))
        doc = study.summarize(rows)
        json.dumps(doc, allow_nan=False)
        for split, group in doc.items():
            self.assertEqual(group['original']['available'], 31 if split=='train' else 10)
            self.assertEqual(group['original']['missing'], {'support':1})
            self.assertEqual(group['tissue']['edits'], 18)
            self.assertIsNone(group['tissue']['balance']['focus']['ci'])
            self.assertEqual(group['foreground']['changes']['signal']['estimates'], {})
            for k, v in group['original']['changes'].items():
                self.assertEqual(v['larger'], group['original']['available'])
                self.assertEqual(v['same'], 0)
                for endpoint, target in study.endpoints(result, k).items():
                    estimate = v['estimates'][endpoint]
                    self.assertAlmostEqual(estimate['mean'], target)
                    np.testing.assert_allclose(estimate['ci'], [target, target], atol=1.e-13)
        with self.assertRaises(ValueError):
            study.summarize(rows[:-1])
        with self.assertRaises(ValueError):
            study.aggregate([dict(unavailable='another')])

    def test_independent_masks_scores_and_corrupt_edits(self):
        from copy import deepcopy
        from cortex.study import intervention_check as check
        threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(2)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(917)
            models = [networks.Spatial('E') for _ in range(3)]
        config = dict(slope=.83, offset=.2, threshold=.5)
        x, support = synthetic()
        states = [m.state_dict() for m in models]
        net = inference.Ensemble('E', models, config)
        score, raw = check.direct(x, states, config)
        p, members = net.predict(x)
        self.assertEqual(score, p.item())
        self.assertEqual(raw, members[0].tolist())
        filtered = check.filter_axes(x)
        np.testing.assert_array_equal(filtered, blur(x))
        for sign in (1, -1):
            meta = SimpleNamespace(probability=score, called_ad=sign>0)
            result = e.single(net, x, blur(x), meta, sign*support)
            def replay(r):
                return check.replay(x, filtered, support, r, score, sign>0, states, config, True)
            self.assertEqual(replay(result), (18, 0.))
            for field in ('fractions', 'amounts', 'residual'):
                altered = deepcopy(result)
                altered[field][0] += .2
                with self.assertRaises(ValueError):
                    replay(altered)
            altered = deepcopy(result)
            altered['effects']['signal']['drops'][3] += .08
            with self.assertRaises(ValueError):
                replay(altered)
            no_map = check.replay(x, filtered, support, dict(unavailable='map'), score,
                                  sign>0, states, config, False)
            self.assertEqual(no_map, (0, 0.))

    def test_recheck_resampled_summaries_with_variable_directions(self):
        from copy import deepcopy
        from cortex.study import intervention_check as check, intervention_study as study
        x, support = synthetic()
        views = [e.single(Spy(), x, blur(x), SimpleNamespace(probability=p, called_ad=p>.3), support)
                 for p in (.21, .28, .30, .43, .6)] + [dict(unavailable='map')]
        doc = study.aggregate(views)
        self.assertEqual(check.group(views, doc), 45)
        bad = deepcopy(doc)
        bad['changes']['joint']['estimates']['extra']['ci'][1] -= .01
        with self.assertRaises(ValueError):
            check.group(views, bad)
        bad = deepcopy(doc)
        bad['balance']['focus']['mean'] += .02
        with self.assertRaises(ValueError):
            check.group(views, bad)
        bad = deepcopy(doc)
        bad['changes']['anatomy']['larger'] += 1
        with self.assertRaises(ValueError):
            check.group(views, bad)
        self.assertEqual(check.group([], study.aggregate([])), 0)
