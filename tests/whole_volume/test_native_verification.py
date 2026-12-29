"""Unedited and perturbed MRI verification. Synthetic inputs only."""
import copy
import itertools
import math
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from scipy.stats import binom

from cortex import geometry
from cortex.study import native_verification as audit


class NativeVerification(unittest.TestCase):
    def test_all_sequences(self):
        for n in range(1,7):
            x = [(-1)**i*(i+1)/32 for i in range(n)]
            vals = sorted(sum(record)/n for record in itertools.product(x,repeat=n))
            expected = [vals[math.ceil(k*len(vals)/40)-1] for k in (1,39)]
            result = audit.exact(x)
            self.assertEqual(result['draws'],len(vals))
            self.assertEqual(result['ci'],expected)

    def test_complete_11_subject_distribution(self):
        r = audit.exact([0.]*5+[1.]*6)
        self.assertEqual(r['patterns'],352716)
        self.assertEqual(r['draws'],285311670611)
        self.assertEqual(r['ci'],(binom.ppf([.025,.975],11,6/11)/11).tolist())
        self.assertEqual(r['omit_sign'],'positive')
        self.assertEqual(audit.exact([-1.,2.])['omit_sign'],'not uniform')
        self.assertEqual(audit.exact([-.3,-.2,.1])['omit_sign'],'negative')
        for bad in [[],[0.]*12,[np.inf],[.000000000000000000001,.7]]:
            with self.assertRaises(ValueError):
                audit.exact(bad)

    def test_resampling_counts(self):
        for data in [[None],[None,-.1],[1.,2.,None],[.9,.3,None,-.1,0.,-.2,.9]]:
            expected = audit.original.xi.summary(data)
            audit.agree(expected,audit.describe(data))
            with self.assertRaises(ValueError):
                audit.agree(dict(expected,n=90),audit.describe(data))

    def test_grid_projection_at_ties(self):
        source = np.zeros((4,4,4),bool)
        source[1:3,1:3,1:3] = True
        grid = np.diag([2.,2.,2.,1.])
        brain = np.ones((6,6,6),bool)
        actual = audit.original.transfer(source,grid,brain)
        stats = audit.positions(source,grid,brain,actual)
        self.assertGreater(stats['flexible'],0)
        # Exact three-way tie. The other nearest center is permissible.
        actual[1,1,1] = not actual[1,1,1]
        second = audit.positions(source,grid,brain,actual)
        self.assertEqual(stats['flexible'],second['flexible'])
        actual[2,2,2] = False
        with self.assertRaisesRegex(ValueError,'Non-nearest'):
            audit.positions(source,grid,brain,actual)
        actual[2,2,2] = True
        actual[3,3,3] = False
        with self.assertRaisesRegex(ValueError,'nearest tie'):
            audit.positions(source,grid,brain,actual)

    def test_original_grid(self):
        shape = (77,103,107)
        brain = np.zeros(shape,bool)
        brain[7:55,15:80,16:83] = True
        grid = geometry.make_grid(brain,np.eye(4))
        sel = np.random.default_rng(712).random((64,64,64))>.5
        roi = audit.original.transfer(sel,grid,brain)
        counts = audit.positions(sel,grid,brain,roi)
        self.assertEqual(counts['inside'],int(roi.sum()))
        self.assertLessEqual(counts['different'],counts['flexible'])
        self.assertEqual(counts['total'],int(brain.sum()))

    def test_scaled_edit(self):
        x = np.ones((15,15,15),'f')*22.
        x[5] = 10.
        foreground = x>0
        roi = x==10.
        smoothed = audit.original.foreground_blur(x,foreground,3.)
        edit,info = audit.original.implant(x,smoothed,roi,foreground)
        anchors = dict(white=31.,fluid=1.)
        v = audit.dose(x,edit,roi,foreground,anchors,info)
        self.assertAlmostEqual(v,info['mean_absolute_edit']/30.)
        with self.assertRaises(ValueError):
            audit.dose(x,edit,roi,foreground,anchors,dict(info,effective_fraction=1.))
        edit[0] += 1.
        with self.assertRaises(ValueError):
            audit.dose(x,edit,roi,foreground,anchors,info)

    def test_response_direction_and_threshold(self):
        row = dict(flip=1,drop=.25,absolute=.25,regional=math.log(3),spatial=0.,
                   absolute_regional=math.log(3),absolute_spatial=0.)
        self.assertLess(audit.check_response(row,.5,.5),1e-10)
        for e in [dict(flip=0),dict(drop=-.25),dict(absolute=.1),dict(spatial=1.,absolute_spatial=1.),
                  dict(regional=-math.log(3))]:
            with self.assertRaises(ValueError):
                audit.check_response({**row,**e},.5,.5)

    def test_missing_people_and_pairs(self):
        rng = np.random.default_rng(4818)
        rows = []
        for j in range(11):
            row = {}
            for k in audit.VIEWS:
                v = dict(dose=float(rng.random()),fixed=dict(drop=.04,absolute=.04))
                if j==8 and k=='random':
                    v['error'] = 'invalid'
                else:
                    a = float(rng.uniform(-.1,.1))
                    v['full'] = dict(drop=a,absolute=abs(a))
                row[k] = v
            rows.append(row if j!=9 else {})
        base = audit.original.summary(rows)
        result = audit.contrasts(rows,base,3.)
        self.assertEqual(result['random']['bootstrap']['n'],9)
        self.assertEqual(result['random']['dose_difference']['n'],10)
        self.assertEqual(sum(result['random']['signs'].values()),9)
        self.assertNotIn('bootstrap',result['low'])
        self.assertNotIn('bootstrap',audit.contrasts(rows,base,1.5)['random'])
        altered = copy.deepcopy(base)
        altered['top_minus_random']['full_drop']['ci'][0] += .001
        with self.assertRaises(ValueError):
            audit.contrasts(rows,altered,3.)

    def test_unedited_stops_on_segmentation_or_score_change(self):
        data = np.ones((4,4,4),'f')
        seg = SimpleNamespace(original_labels=data.copy())
        case = SimpleNamespace(features=data,projector=SimpleNamespace(grid=np.eye(4)),coverage={})
        base = SimpleNamespace(called_ad=True,probability=.85,signed=data)
        measured = copy.deepcopy(base)
        model = SimpleNamespace(explain=lambda x:measured)
        with patch.object(audit.scan,'analyze',return_value=(seg,case)):
            self.assertEqual(audit.unchanged(data,data,case,base,model),64)
            measured.probability -= .000001
            with self.assertRaisesRegex(ValueError,'score'):
                audit.unchanged(data,data,case,base,model)
            seg.original_labels[1,1,1] = 0.
            with self.assertRaisesRegex(ValueError,'anatomy'):
                audit.unchanged(data,data,case,base,model)


if __name__=='__main__':
    unittest.main()
