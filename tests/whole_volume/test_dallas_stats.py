"""Synthetic association, repeated-measure and paired volume test cases."""
from math import fsum
import unittest
import numpy as np
from scipy.stats import t
from cortex.study import dallas_stats as stats


def cohort(n=60):
    rng=np.random.default_rng(918)
    a=rng.normal(size=n)
    x=a/a.std(ddof=1)
    age=rng.integers(60,87,size=n)
    sex=rng.integers(0,2,size=n)
    edu=rng.integers(11,19,size=n)
    p=.3+.01*sex+.06*(age-70)/10+.005*edu+.035*x
    return [dict(key=i,age=int(age[i]),sex='m' if sex[i] else 'f',education=int(edu[i]),
                 accepted=True,p=float(p[i]),measures={'amyloid':dict(value=1.25+.09*x[i],years=.4)})
            for i in range(n)]


class StatisticsTests(unittest.TestCase):
    def test_closed_form_slope(self):
        rows=cohort()
        r=stats.association(rows)
        self.assertTrue(r['estimable'])
        self.assertAlmostEqual(r['adjusted']['terms']['suvr_z']['beta'],.035,places=11)
        self.assertAlmostEqual(r['adjusted']['terms']['decade']['beta'],.06,places=11)
        self.assertGreater(r['delta_r2'],0.)
        self.assertTrue(-1<=r['partial_rho']<=1)

    def test_hc3_against_independent_equations(self):
        rng=np.random.default_rng(102)
        x=np.c_[np.ones(50),rng.normal(size=(50,3))]
        y=rng.normal(size=50)*np.abs(x[:,1])
        result=stats.regression(y,x,'abcd')
        # A scalar reference avoids relying on the production SVD or the
        # platform's large-matrix multiplication kernel for these tiny arrays.
        def multiply(a,b):
            return np.array([[fsum(l*r for l,r in zip(row,col,strict=True))
                              for col in b.T] for row in a])
        inverse=np.linalg.inv(multiply(x.T,x))
        left=multiply(inverse,x.T)
        b=multiply(left,y[:,None])[:,0]
        lev=np.diag(multiply(x,left))
        u=(y-multiply(x,b[:,None])[:,0])/(1-lev)
        cov=multiply(multiply(multiply(left,np.diag(u**2)),x),inverse)
        self.assertTrue(np.isfinite(cov).all())
        for j,k in enumerate('abcd'):
            term=result['terms'][k]
            self.assertAlmostEqual(term['se'],np.sqrt(cov[j,j]),places=10)
            self.assertAlmostEqual(term['ci'][1],b[j]+t.ppf(.975,46)*np.sqrt(cov[j,j]),places=10)

    def test_constant_and_missing_analyses(self):
        self.assertFalse(stats.association(cohort(29))['estimable'])
        self.assertFalse(stats.association([],kind='tau')['estimable'])
        fixed=[{**r,'sex':'f'} for r in cohort()]
        self.assertFalse(stats.association(fixed)['estimable'])
        fixed[0]['sex']='m'
        self.assertFalse(stats.association(fixed)['estimable'])
        with self.assertRaises(ValueError):
            stats.association([*fixed,fixed[0]])

    def test_attrition_uses_original_denominator(self):
        rows=cohort()
        rows[0]['age']=55
        rows[1]['measures']={}
        rows[2]['education']=None
        rows[3]['accepted']=False
        rows[4]['measures']['amyloid']['years']=.505
        r=stats.association(rows,years=.5)
        self.assertEqual(r['n'],55)
        self.assertEqual(list(r['excluded'].values()),[1]*5)
        self.assertEqual(stats.association(rows,age_limit=False)['n'],57)

    def test_paired_change_survives_reordering(self):
        a=cohort()
        b=[{**r,'p':r['p']+.04,'elapsed':4} for r in reversed(a[:-5])]
        b[0]['accepted']=False
        z=stats.yearly(a,b,.4,reps=30)
        self.assertEqual((z['total'],z['returned'],z['paired']),(60,55,54))
        self.assertAlmostEqual(z['annual']['mean'],.01)
        self.assertEqual(stats.three([a,b,a[:40]])['n'],40)
        b[1]['elapsed']=0.
        with self.assertRaises(ValueError):
            stats.yearly(a,b,.4,reps=30)

    def test_volume_concordance_and_constant_rank(self):
        a=np.arange(1.,51.)
        z=stats.agreement(a+2,a,200)
        self.assertAlmostEqual(z['rho'],1.)
        self.assertAlmostEqual(z['rho_ci'][0],1.)
        self.assertEqual(z['bias_ci'],[2.,2.])
        self.assertLess(z['ccc'],1.)
        self.assertEqual(stats.agreement(a,a)['ccc'],1.)
        empty=stats.agreement(a,0*a,100)
        self.assertIsNone(empty['rho_ci'])
        self.assertIsNone(empty['median_are'])
        self.assertEqual(empty['zeros'],[0,50])


if __name__=='__main__':
    unittest.main()
