"""Protected study extensions use synthetic records only."""
from unittest import TestCase
import unittest
import numpy as np

from cortex.dicom_io import read_scan
from cortex.geometry import CHANNELS
from cortex.study import aging, numeric_audit, parity, power


class ExtensionTests(TestCase):
    def test_shuffled_roundtrip(self):
        raw=np.arange(35*20*21,dtype='f').reshape(35,20,21)
        v,m,g=read_scan(parity.encode(raw))
        self.assertTrue(np.array_equal(v,raw[:,::-1,::-1]))
        self.assertTrue(np.allclose(m,np.diag([1.,-1.,-1.,1.])))
        self.assertTrue(g['confirmed_3d'])
        with self.assertRaises(ValueError):
            parity.encode(raw+.25)

    def test_prespecified_design(self):
        self.assertEqual(power.paired_cells(.8,.9,.16),[.77,.03,.13,.07])
        with self.assertRaises(ValueError):
            power.paired_cells(.8,.9,.02)
        for key in power.SCENARIOS:
            result=power.design(100,key)
            self.assertEqual(len(result['sites']),2)
            for site in result['sites']:
                self.assertEqual(set(site['classes']),{'AD','CN'})
                for a in site['classes'].values():
                    self.assertAlmostEqual(sum(a['correctness_probabilities']),1.)

    def test_score_difference_and_demographics(self):
        rows=[]
        for age in ['Y','O']:
            for site in ['1','2']:
                for i in range(7):
                    p=.2+.15*(age=='O')+.1*(site=='1')
                    row=dict(agegroup=age,age='89+' if i==6 and age=='O' else ('70' if age=='O' else '25'),
                             site=site,p=p,sex='M' if i%2==0 else 'F',education='n/a',openneuro='0',
                             positive=True,accepted=True,parity=0.)
                    row.update({k:.1 for k in CHANNELS[2:]})
                    rows.append(row)
        one=dict(rows[0],sex='n/a',accepted=False,failure='QC')
        z=aging.summarize(rows+[one],.4)
        self.assertAlmostEqual(z['comparisons']['older_minus_younger']['estimate'],.15)
        self.assertAlmostEqual(z['comparisons']['older_site_difference']['estimate'],.10)
        self.assertAlmostEqual(z['matched_age']['older_minus_younger']['estimate'],.15)
        self.assertEqual(z['overall']['missing_sex'],1)
        self.assertEqual(z['groups']['O']['age_topcoded'],2)
        self.assertEqual(z['groups']['Y']['failed'],1)
        self.assertEqual(z['groups']['O']['associations']['age']['n'],12)
        self.assertIsNone(z['groups']['Y']['associations']['age']['rho'])
        self.assertEqual(z['groups']['O']['above'],7)
        self.assertFalse(aging.compare(rows[:7])['estimable'])

    def test_independent_logistic_replay(self):
        x=np.repeat([-1.,1.],8)
        y=(x>0).astype(int)
        a,b=numeric_audit.fit(x,y,np.array([1.,.25]),True)
        self.assertAlmostEqual(b,0.)
        self.assertGreater(a,1.)
        c,_=numeric_audit.fit(-x,y,np.array([1.,.25]),True)
        self.assertAlmostEqual(c,.01)


if __name__=='__main__':
    unittest.main()
