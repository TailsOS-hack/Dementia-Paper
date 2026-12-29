"""Artificial aggregate calls. No images, participants or classifier inference."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scipy.stats import beta

from cortex.study import case_mix as mix

T = .5625


def artificial():
    blocks = {}
    for group,(ad,cn,ma,mc) in mix.FIXED.items():
        tp,tn = (ad-ma)//2,(cn-mc)*3//4
        fp,fn = cn-mc-tn,ad-ma-tp
        d = dict(ad=ad,cn=cn,ad_failures=ma,cn_failures=mc,n=ad+cn,failed=ma+mc,
                 scored=ad+cn-ma-mc,tp=tp,tn=tn,fp=fp,fn=fn,correct=tp+tn,
                 positive=tp+fp,negative=tn+fn,ppv=tp/(tp+fp),npv=tn/(tn+fn),threshold=T)
        blocks[group] = dict(ad=ad,cn=cn,people=ad+cn,detail={'P1':{'threshold':d}})
    return blocks


def fixture(root):
    code = Path(mix.__file__)
    study = root/'center-training'
    folder = study/'results'
    folder.mkdir(parents=True)
    (root/'run').mkdir()
    pilot = root/'run/lock.json'
    pilot.write_text(json.dumps({'candidate':'E','arms':{'E':{'calibration':{'threshold':T}}}}))
    (root/'selection.sha256').write_text(mix.digest(pilot))
    (study/'lock.json').write_text('{}')
    method = dict(pilot=mix.digest(pilot),lock=mix.digest(study/'lock.json'),
                  code=mix.digest(code.with_name('center_report.py')),
                  statistics=mix.digest(code.with_name('center_statistics.py')),repeats=10000)
    source = folder/'clinical.json'
    source.write_text(json.dumps(dict(method=method,results=artificial(),ages60to85={})))
    proof = dict(method=method,source=mix.digest(source),code=mix.digest(code.with_name('center_audit.py')),
                 records=281,bootstrap_draws=10000,benchmark_scores=226,verified_summaries=5014)
    (folder/'recheck.json').write_text(json.dumps(proof))
    return folder


class CaseMix(unittest.TestCase):
    def test_three_calls_at_all_mixes(self):
        x = mix.scenarios([60,30,10],[80,5,15])
        self.assertEqual(set(x),{'50','200','500'})
        for k,v in x.items():
            n = int(k)
            self.assertAlmostEqual(v['correct'][1],.6*n+.8*(1000-n))
            self.assertAlmostEqual(v['incorrect'][1],.30*n+.05*(1000-n))
            self.assertAlmostEqual(v['unavailable'][1],.10*n+.15*(1000-n))
            self.assertAlmostEqual(v['ppv'][1],.6*n/(.6*n+.05*(1000-n)))
            self.assertAlmostEqual(v['npv'][1],.8*(1000-n)/(.8*(1000-n)+.30*n))
            for a,m,b in v.values():
                self.assertLessEqual(a,m)
                self.assertLessEqual(m,b)
        self.assertLess(x['50']['ppv'][1],x['500']['ppv'][1])
        self.assertGreater(x['50']['npv'][1],x['500']['npv'][1])

    def test_no_call(self):
        x = mix.scenarios([0,0,8],[0,0,7])['200']
        self.assertIsNone(x['ppv'])
        self.assertIsNone(x['npv'])
        self.assertEqual(x['unavailable'][1],1000)
        self.assertEqual(x['incorrect'][1],0)
        self.assertEqual(x['correct'][1],0)

    def test_only_one_call_type(self):
        for ad,cn,missing,present,expected in [
                ((2,0,0),(0,5,0),'npv','ppv',.05),
                ((0,2,0),(5,0,0),'ppv','npv',.95)]:
            v = mix.scenarios(ad,cn)['50']
            self.assertIsNone(v[missing])
            self.assertAlmostEqual(v[present][1],expected)

    def test_empty_error_cell_is_uncertain(self):
        for arm in ('ppv','npv'):
            v = mix.scenarios([5,0,0],[8,0,0])['200'][arm]
            self.assertEqual(v[1:], [1.,1.])
            self.assertLess(v[0],1.)
            w = mix.scenarios([0,5,0],[0,8,0])['200'][arm]
            self.assertEqual(w[:2], [0.,0.])
            self.assertGreater(w[2],0.)

    def test_exact_tail_reproduction(self):
        self.assertAlmostEqual(mix.TAIL,.05/24)
        for n in (1,22,45,75,107):
            for k in range(n+1):
                lo,mid,hi = mix.cell(k,n)
                self.assertAlmostEqual(lo,beta.ppf(.05/24,k,n-k+1) if k else 0.)
                self.assertAlmostEqual(mid,k/n)
                self.assertAlmostEqual(hi,beta.isf(.05/24,k+1,n-k) if k<n else 1.)
        with patch.object(mix, 'betaincinv',return_value=.1):
            with self.assertRaises(ValueError):
                mix.cell(7,12)

    def test_rows_are_aligned(self):
        for a in range(9):
            for b in range(9-a):
                bounds = mix.row([a,b,8-a-b])
                for i,(lo,x,hi) in enumerate(bounds):
                    other = [z for j,z in enumerate(bounds) if i!=j]
                    self.assertLessEqual(lo,x)
                    self.assertLessEqual(x,hi)
                    self.assertGreaterEqual(lo+sum(z[2] for z in other),1-1.e-12)
                    self.assertLessEqual(hi+sum(z[0] for z in other),1+1.e-12)

    def test_bad_rows(self):
        for r in ([],[0,0,0],[-1,1,1],[1.0,1,1],[1,2],[True,0,0]):
            with self.assertRaises(ValueError):
                mix.row(r)

    def test_complete_groups_only(self):
        blocks = artificial()
        blocks['Besga'] = {'never':'use'}
        x = mix.summarize(blocks,T)
        self.assertEqual(set(x),{'COB','CLB'})
        self.assertEqual(x['COB']['500']['unavailable'][1],0)
        self.assertAlmostEqual(x['CLB']['200']['unavailable'][1],200*17/107+800*6/75)
        self.assertGreater(x['COB']['500']['unavailable'][2],0)

    def test_drift(self):
        base = artificial()
        for k in ('ad','cn','tp','tn','n','scored','correct','positive','negative',
                  'ad_failures','cn_failures','ppv','npv','threshold'):
            with self.subTest(field=k):
                altered = deepcopy(base)
                altered['CLB']['detail']['P1']['threshold'][k] += 1
                with self.assertRaises(ValueError):
                    mix.summarize(altered,T)
        for t in [False, float('nan'), .52, -1]:
            with self.assertRaises(ValueError):
                mix.summarize(base,t)
        base['COB']['detail']['P1']['threshold']=None
        with self.assertRaises(ValueError):
            mix.summarize(base,T)

    def test_replay_and_audit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            folder = fixture(root)
            mix.run(root)
            mix.run(root)
            dest = folder/'case-mix.json'
            self.assertEqual(json.loads(dest.read_bytes())['status'],'hypothetical')
            dest.write_text('{}')
            with self.assertRaises(ValueError):
                mix.run(root)
            proof = folder/'recheck.json'
            proof.write_text(json.dumps({**json.loads(proof.read_bytes()),'benchmark_scores':225}))
            with self.assertRaises(ValueError):
                mix.result(root)

    def test_changed_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            folder = fixture(root)
            source = folder/'clinical.json'
            source.write_text(source.read_text()+' ')
            with self.assertRaises(ValueError):
                mix.run(root)
            self.assertFalse((folder/'case-mix.json').exists())


if __name__ == '__main__':
    unittest.main()
