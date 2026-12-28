"""Scanner pairing and physical registration using synthetic data only."""
import unittest
import numpy as np
from scipy import ndimage as ndi
from cortex.study import harmony_evaluate as h


def synthetic(shift):
    z,y,x=np.indices((48,)*3)
    mask=((z-24)/14)**2+((y-25)/11)**2+((x-22)/15)**2<1.
    f=ndi.gaussian_filter(mask.astype('f'),1)
    signal=mask*(.8*f+.4*np.exp(-((z-22)**2+(y-21)**2+(x-16)**2)/35))
    cam=signal*(x-18)
    def move(a):
        return ndi.shift(a.astype('f'),shift,order=0)
    return dict(signal=move(signal),occ=move(mask),signed=move(cam),step=3.25)


class RepeatTests(unittest.TestCase):
    def test_registration_independent_of_heatmap(self):
        h.sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
        a=synthetic([0,0,0])
        b=synthetic([2,-1,1])
        r=h.align(a,b)
        self.assertTrue(r['usable'])
        self.assertGreater(r['mask_dice'],.98)
        self.assertGreater(h.xi.agreement(a['signed'],r['signed'],r['mask'])['rank'],.98)
        b['signed']=-b['signed']
        z=h.align(a,b)
        self.assertTrue(np.allclose(z['transform'],r['transform'],atol=1e-7))
        self.assertTrue(np.allclose(z['signed'],-r['signed']))

    def test_alignment_bad_overlap(self):
        a=synthetic([0,0,0])
        b=synthetic([0,0,0])
        b['occ'][:]=0
        bad=h.align(a,b)
        self.assertFalse(bad['usable'])
        self.assertEqual(bad['reason'],'overlap')

    def test_technical_hierarchy(self):
        scanners=['am','pm','ap','pa','vp','pv']
        rows=[dict(participant='example',run=1,scanner=s,accepted=i!=0,p=i*.1)
              for i,s in enumerate(scanners)]
        rows.extend(dict(participant='example',run=i,scanner='pm',accepted=True,p=.25)
                    for i in (2,3,4,5,6))
        across,within=h.groups(rows)
        self.assertEqual(len(across),1)
        self.assertEqual(len(across['example']),6)
        self.assertEqual(len(within['example']),6)
        self.assertEqual(set(across['example'])&set(within['example']),{1})
        d=h.describe(across['example'],rows,.5)
        self.assertEqual(d['pairs'],10)
        self.assertTrue(d['flip'])
        self.assertAlmostEqual(d['span'],.4)
        self.assertFalse(d['complete'])
        r=h.describe(within['example'],rows,.5)
        self.assertEqual(r['pairs'],15)
        self.assertFalse(r['flip'])
        self.assertTrue(r['complete'])
        self.assertEqual(r['mad'],0)
        d.update(dice=.6,rank=.98)
        r.update(dice=None,rank=.97)
        diff=h.compare({'s':d},{'s':r})
        self.assertEqual(diff['dice']['difference']['n'],0)
        self.assertAlmostEqual(diff['rank']['difference']['mean'],.01)

    def test_unscored_retained_and_partial_pairs(self):
        rows=[dict(accepted=False),dict(accepted=True,p=.2)]
        r=h.describe([0,1],rows,.6)
        self.assertIsNone(r['mad'])
        self.assertIsNone(r['flip'])
        self.assertEqual(r['available'],1)
        r.update(h.maps([0,1],rows,{1:synthetic([0,0,0])}))
        v=h.aggregate({'s':r})
        self.assertEqual(v['possible_pairs'],1)
        self.assertEqual(v['pairs'],0)
        self.assertEqual(v['rank']['n'],0)
        self.assertEqual(v['total'],2)


if __name__=='__main__':
    unittest.main()
