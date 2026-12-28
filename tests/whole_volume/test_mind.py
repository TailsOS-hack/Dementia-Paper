"""Synthetic recruitment, statistical and duplicate-control checks."""
import unittest
import numpy as np
from cortex.study import mind_stats as ms
from cortex.study.mind_fetch import select, PRE, POST
from cortex.study.overlap import guard


def fake(group,period,p,valid=True):
    row = dict(group=group,scanner_upgrade=period,sex='F',race='Not Provided',
               education_years='16',age='70',ethnicity='n/a',accepted=valid,
               arms={},coverage=dict(acquired=140,brain=110,covered=110))
    if valid:
        for k in ms.ARMS:
            row['arms'][k] = dict(p=p,positive=False,parity=0.)
    else:
        row['failure'] = 'Insufficient coverage'
    return row


class MichiganStudy(unittest.TestCase):
    def test_single_session_and_cognitive_groups(self):
        people = [dict(participant_id=f'sub-s{i}',group=g)
                  for i,g in enumerate(('MCI','CN','DAT','n/a','MCI'))]
        def item(key,session):
            return f'{key}/ses-{session}/anat/{key}_ses-{session}_T1w.nii.gz'
        paths = [item(r['participant_id'],'placebo') for r in people[:4]]
        paths += [item(r['participant_id'],'mrs') for r in people]
        _,items = select(people,paths)
        self.assertEqual(items,paths[:2])
        with self.assertRaises(ValueError):
            select(people+[people[0]],paths)
        with self.assertRaises(ValueError):
            select(people,paths+[paths[1]])

    def test_duplicate_file_and_content(self):
        a = [('a','x'),('b','y')]
        self.assertEqual(guard([(a,2),([('c','z')],1)]),3)
        for key in [('a','z'),('c','x')]:
            with self.assertRaises(ValueError):
                guard([(a,2),([key],1)])
        with self.assertRaises(ValueError):
            guard([(a,3)])

    def test_adjustment_matches_leave_one_out(self):
        rng = np.random.default_rng(681)
        n = 86
        x = np.column_stack((np.ones(n),np.arange(n)%2,rng.normal(size=(n,3))))
        y = .4 + .1*x[:,1] + .08*x[:,2] + rng.normal(size=n)*.04
        out = ms.hc3(x,y)
        self.assertTrue(out['estimable'])
        beta = np.linalg.lstsq(x,y,rcond=None)[0][1]
        diffs = []
        for i in range(n):
            keep = np.arange(n)!=i
            diffs.append(beta-np.linalg.lstsq(x[keep],y[keep],rcond=None)[0][1])
        self.assertAlmostEqual(out['estimate'],beta)
        self.assertAlmostEqual(out['se'],np.linalg.norm(diffs))
        self.assertFalse(ms.hc3(np.column_stack((x,x[:,1])),y)['estimable'])
        bad = x.copy()
        bad[0,2] = 1000.
        self.assertFalse(ms.hc3(bad,y)['estimable'])

    def test_periods_eligibility_and_undefined_maps(self):
        rows = [fake('CN',POST,.15),fake('CN',POST,.25),fake('CN',POST,.15,False),
                fake('MCI',POST,.25),fake('MCI',POST,.35),fake('MCI','n/a',.95),
                fake('CN',PRE,.8),fake('CN',PRE,.9)]
        rows[1]['age'] = '89+'
        levels = {k:.5 for k in ms.ARMS}
        report = ms.summarize(rows,levels,reps=150)
        self.assertAlmostEqual(report['post']['estimate'],.1)
        self.assertAlmostEqual(report['cn_post_pre']['estimate'],-.65)
        self.assertEqual(report['post']['n'],[2,2])
        self.assertEqual(report['all_periods']['n'],[3,4])
        self.assertEqual(report['adjusted_post']['n'],3)
        self.assertFalse(report['adjusted_post']['estimable'])
        cn = report['cohorts']['post_cn']
        self.assertEqual(cn['arms']['E']['failed'],1)
        self.assertEqual(cn['arms']['E']['blank'],2)
        self.assertEqual(cn['arms']['E']['map_rank']['missing'],2)
        self.assertEqual(cn['topcoded'],1)
        self.assertIsNone(cn['sex']['F']['score'])
        self.assertEqual(cn['paired_b_a']['mean'],0)
        with self.assertRaises(ValueError):
            ms.summarize(rows+[fake('DAT',POST,.01)],levels,reps=125)


if __name__=='__main__':
    unittest.main()
