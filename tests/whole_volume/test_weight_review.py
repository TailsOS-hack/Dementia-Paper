"""Independent aggregate comparisons for the complete-score P5 audit."""
from copy import deepcopy
import unittest

from cortex.study import paired_stats, weight_eval, weight_review


def example():
    labels = [1,0,1,1,0,1,0,1]
    rows = []
    for i in range(len(labels)):
        values = {l: {a: ((i*3+h+j*i)%7)/6 for h,a in enumerate(weight_review.ARMS)}
                  for j,l in enumerate(weight_review.LEVELS)}
        pool = {k:dict(p=values['clean'][k],area_p=.5,floor=.75,max_error=0,
                       average=dict(occupied=35,effective=30,distance=.1,nine=.3))
                for k in ('M','O')}
        rows.append(dict(cutoffs={k:.5 for k in weight_review.ARMS}, pooling=pool, levels=values))
    return labels, rows, weight_eval.clinical_summary(labels, rows)


class WeightReview(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = example()

    def test_original(self):
        table=weight_review.check_groups(*self.data)
        self.assertEqual(set(table),{'M_B','O_M','O_B','O_E'})
        self.assertEqual(table['O_M']['clean']['possible'],5**5*3**3)

    def test_tied_groups(self):
        y=[0,1,1,1,0,0]
        s=[.1,.4,.5,.1,.5,.4]
        cut=[.5]*len(y)
        r=paired_stats.details(y,s,cut)
        self.assertEqual(weight_review.validate(y,s,cut,r),[1,0,1,0,0,1])
        self.assertEqual(r['auroc'],.5)
        self.assertEqual(r['auprc'],.5)
        with self.assertRaisesRegex(ValueError,'Aggregate mismatch'):
            weight_review.validate(y,s,cut,dict(r,auprc=.51))

    def test_reject_changed_interval(self):
        y,rows,s=deepcopy(self.data)
        s['differences']['O_B']['stressed']['ci'][1]+=.01
        with self.assertRaisesRegex(ValueError,'Aggregate mismatch'):
            weight_review.check_groups(y,rows,s)

    def test_reject_omission(self):
        y,rows,s=deepcopy(self.data)
        del rows[0]['levels']['motion']['M']
        with self.assertRaisesRegex(ValueError,'coverage'):
            weight_review.check_groups(y,rows,s)

    def test_reject_paired_count_change(self):
        y,rows,s=deepcopy(self.data)
        s['differences']['M_B']['clean']['gained']+=1
        with self.assertRaisesRegex(ValueError,'paired decisions'):
            weight_review.check_groups(y,rows,s)

    def test_reject_ambiguous_input(self):
        for p in ([float('nan'),.1],[.1,1.1],[.1],[-.1,.5]):
            with self.assertRaises(ValueError):
                weight_review.validate([0,1],p,[.5,.5],dict(n=2,scored=2,cutoffs=[.5]))

    def test_single_input_replay(self):
        cal = dict(slope=1.,offset=-2.,threshold=.5)
        item = dict(raw=[1.,2.,3.],p=.5)
        self.assertEqual(weight_review.check_calibration(item,cal,.5,.5),(0.,0))
        self.assertEqual(weight_review.check_calibration(item,cal,.5,.49999999)[1],1)
        with self.assertRaisesRegex(ValueError,'calibration'):
            weight_review.check_calibration(item,cal,.49,.5)
        with self.assertRaisesRegex(ValueError,'diverge'):
            weight_review.check_calibration(item,cal,.5,.499)
        with self.assertRaisesRegex(ValueError,'Aggregate'):
            weight_review.check_calibration(dict(item,p=.51),cal,.5,.5)

    def test_constant_scores(self):
        y = [1,1,0,1]
        x, cut = [.5]*4, [.5]*4
        t = paired_stats.details(y,x,cut)
        self.assertEqual(t['auprc'],.75)
        self.assertEqual(weight_review.validate(y,x,cut,t),y)
