"""Artificial pairs. No study records, images, individual outputs or training."""
from itertools import product
from pathlib import Path
import tempfile
import unittest

import numpy as np

from cortex.study import matched_demographics as md, matching_audit as ma


def enumerate_all(gaps, terms):
    results = []

    def choices(i, used, gap, value):
        if i == len(gaps):
            results.append((-len(used), gap, value))
            return
        choices(i+1, used, gap, value)
        for j, h in enumerate(gaps[i]):
            if j not in used and h != -1:
                choices(i+1, used | {j}, gap+int(h), value+int(terms[i,j]))

    choices(0, set(), 0, 0)
    m, g = min(a[:2] for a in results)
    eligible = [v for i,j,v in results if (i,j) == (m,g)]
    return (-m, g, min(eligible)), (-m, g, max(eligible))


def panel(n=12):
    rows = [dict(y=y, age=70, sex='F', vendor='Philips', field='3', ok=True, center='CLB')
            for y in (1,0) for _ in range(n)]
    z = np.arange(n, dtype=float)
    scores = {k:np.r_[z, z] for k in md.ARMS}
    return rows, scores


class Matching(unittest.TestCase):
    def agreement(self, gap, terms):
        gaps = np.array(gap, np.int64)
        points = np.array(terms, np.int64)
        arcs = [(i,j,int(h),int(points[i,j])) for i,r in enumerate(gaps)
                for j,h in enumerate(r) if h != -1]
        values = enumerate_all(gaps, points)
        for sign, expected in zip((1,-1), values, strict=True):
            self.assertEqual(md.optimum(gaps, points, sign), expected)
            self.assertEqual(ma.flow(*gaps.shape, arcs, sign), expected)

    def test_all_small_availability_patterns(self):
        rng = np.random.default_rng(5271)
        for bits in product((0,1), repeat=9):
            allowed = np.array(bits).reshape(3,3)
            ages = np.where(allowed, rng.integers(0,4,size=(3,3)), -1)
            self.agreement(ages, rng.integers(-2,3,size=(3,3)))

    def test_rectangular_empty_and_reassignment(self):
        rng = np.random.default_rng(482)
        for h,w in ((0,5),(3,0),(1,5),(5,1),(4,5),(5,5)):
            for _ in range(18):
                self.agreement(rng.integers(-1,4,size=(h,w)), rng.integers(-2,3,size=(h,w)))
        self.agreement([[0,3],[3,-1]], [[2,-2],[-2,2]])
        self.agreement([[0,0],[1,0]], [[-2,2],[2,-2]])

    def test_priority_and_bad_data(self):
        a = np.full((200,200), -1, dtype=np.int8)
        np.fill_diagonal(a, 3)
        i = np.arange(199)
        a[i,i+1] = 0
        z = np.where(a == 3, 2, -2).astype(np.int8)
        self.assertEqual(md.optimum(a, z, 1), (200,600,400))
        for u,v,sign in ((a, z, 0),(a, z.T.astype(float), 1),(a[:5], z, 1),
                         (a, z*2, -1),(a+1, z, 1)):
            with self.assertRaises(ValueError):
                md.optimum(u,v,sign)


    def test_arbitrary_tie_breaking_would_change_the_answer(self):
        rows, z = panel()
        out = md.design(rows, z, False, False)
        self.assertEqual((out['pairs'],out['age_gap']), (12,0))
        self.assertEqual(out['doubled']['B'], [2,22])
        # If both methods give exactly the same scores, the paired difference
        # is zero even though each individual range spans 20 half-points.
        self.assertEqual(out['doubled']['B-A'], [0,0])
        self.assertEqual(out, ma.direct(rows, z, False, False))
        z['B'] *= -1
        first = md.design(rows,z,False,False)
        self.assertEqual(first, ma.direct(rows,z,False,False))
        z['B'],z['A'] = z['A'],z['B']
        second = md.design(rows,z,False,False)
        self.assertEqual(first['doubled']['B-A'],
                         [-v for v in reversed(second['doubled']['B-A'])])
        self.assertEqual(second, md.design(rows[::-1], {k:v[::-1] for k,v in z.items()},
                                           False,False))

    def test_joint_scanner_and_sex_restrictions(self):
        rows, z = panel(17)
        rows[0]['sex'] = 'M'
        rows[1]['vendor'] = 'Siemens'
        rows[2]['field'] = '1.5'
        rows[3]['age'] = 73
        rows[4]['age'] = 74
        all_pairs = md.design(rows,z,False,False)
        strict = md.design(rows,z,True,False)
        self.assertEqual((all_pairs['pairs'],all_pairs['age_gap']), (15,3))
        self.assertEqual((strict['pairs'],strict['age_gap']), (13,3))
        self.assertEqual(strict, ma.direct(rows,z,True,False))
        for missing in ('', 'unknown', 'N/A', '0'):
            rows[0]['field'] = missing
            with self.assertRaises(ValueError):
                md.design(rows,z,True,False)

    def test_denominator_and_disclosure(self):
        rows,z = panel(11)
        for i in (0,11):
            rows[i]['ok'] = False
            for x in z.values():
                x[i] = np.nan
        for usable in (True,False):
            out = md.design(rows,z,False,usable)
            self.assertEqual(out,ma.direct(rows,z,False,usable))
            self.assertEqual(out['doubled']['available'], [20,20] if usable else [18,20])
            self.assertEqual(out['pairs'],10 if usable else 11)
        rows[1]['sex'] = 'M'
        self.assertIsNone(md.design(rows,z,False,True)['doubled'])
        z['Q'][0] = 1.
        with self.assertRaises(ValueError):
            md.design(rows,z,False,True)


    def test_invalid_inputs_and_all_pools(self):
        rows, z = panel()
        for key, val in (('ok',1),('y',2),('sex',None),('age',float('nan')),('age',73.5),
                         ('field',None),('center','Besga')):
            with self.assertRaises(ValueError):
                md.design([dict(rows[0], **{key:val}), *rows[1:]], z,False,False)
        sets = {'CLB':(rows,z), 'COB':([dict(r, center='COB', vendor='', field='') for r in rows],z)}
        summary = md.analyze(sets)
        self.assertEqual(md.analyze(sets,ma.direct),summary)
        self.assertEqual(len(summary),6)
        with self.assertRaises(ValueError):
            md.design(sets['COB'][0],z,True,False)
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d).resolve()
            md.save(folder,'example.json',summary)
            md.save(folder,'example.json',summary)
            with self.assertRaises(ValueError):
                md.save(folder,'example.json',{})

    def test_three_simulated_settings(self):
        rng = np.random.default_rng(249932)
        def fake(center,n,a):
            y = np.arange(n)<a
            rng.shuffle(y)
            rows = [dict(center=center,age=int(rng.integers(56,91)),sex=str(rng.choice(['F','M'])),
                         field=str(rng.choice(['1.5','3'])) if center=='CLB' else '',vendor=str(rng.choice(['Philips','Siemens'])) if center=='CLB' else '',
                         ok=bool(center=='COB' or rng.random()>.14), y=int(label)) for label in y]
            ok=np.array([q['ok'] for q in rows])
            scores={name:np.where(ok,rng.integers(-5,6,size=n),np.nan) for name in md.ARMS}
            return rows,scores
        for k in range(3):
            c={'COB':fake('COB',67,22),'CLB':fake('CLB',182,107)}
            a=md.analyze(c)
            self.assertEqual(len(a), 6)
            self.assertTrue(all(len(j['doubled']) == 18 for j in a.values()))
            self.assertEqual(a,md.analyze(c,ma.direct))
            reversed_rows = {g:(q[::-1],{p:v[::-1] for p,v in t.items()}) for g,(q,t) in c.items()}
            self.assertEqual(a,md.analyze(reversed_rows))
            for u,v in c.values():v['B'],v['A']=v['A'],v['B']
            for key, entry in md.analyze(c).items():
                self.assertEqual(entry['doubled']['B-A'],[-p for p in reversed(a[key]['doubled']['B-A'])])
