"""No MRIs, labels from a cohort or trained models are required here."""
from copy import deepcopy
from pathlib import Path
from unittest import TestCase,mock

import numpy as np

from cortex import quality
from cortex.study import reacquisition_results as results, reacquisition_check as recheck
from cortex.study import attribution, reacquisition_fetch as inputs, reacquisition_score as score


def fake_source():
    table,ordered,members = {},[],{}
    for i in range(3):
        k,w = f'sub-Fake{i}',i+1
        members[k] = {f'AgeMRI_W{w}':str(56+10*i)}
        for r in (1,2):
            path = f'{k}/ses-wave{w}/anat/{k}_ses-wave{w}_acq-MPRAGE_run-{r}_T1w.nii.gz'
            if r==1:
                ordered.append(((k,w),path))
            if i==1 and r==2:
                continue
            table[path] = dict(mode='120000')
            table[path[:-7]+'.json'] = dict(mode='100644')
    return members,ordered,table


class Acquisition(TestCase):
    def test_stable_first_run_order(self):
        members,ordered,table = fake_source()
        out = inputs.choose(members,ordered,dict(reversed(list(table.items()))),2)
        self.assertEqual([i for i,k,p in out],[0,2])
        self.assertTrue(all('_run-2_' in p for i,k,p in out))
        for key in ('missing','extra','bad','unmatched','invalid'):
            trial = deepcopy(table)
            name = out[0][-1]
            with self.subTest(problem=key),self.assertRaises(ValueError):
                if key=='missing':
                    trial.pop(name[:-7]+'.json')
                if key=='extra':
                    trial[name.replace('Fake0','Fake9')] = trial[name]
                if key=='bad':
                    trial[name]['mode'] = '100644'
                if key=='unmatched':
                    trial[name.replace('wave1','wave2',1)] = trial.pop(name)
                if key=='invalid':
                    trial[name.replace('Fake0','Fake2',1)] = trial.pop(name)
                inputs.choose(members,ordered,trial,2)

    def test_wrong_age_and_repeated_visit(self):
        m,p,d = fake_source()
        with self.assertRaises(ValueError):
            inputs.choose(m,p+[p[-1]],d,2)
        m[p[0][0][0]]['AgeMRI_W1']='91'
        with self.assertRaises(ValueError):
            inputs.choose(m,p,d,2)

    def test_file_and_canonical_pixels(self):
        rows = [dict(first=dict(digest='1',pixel='2'),second=dict(digest='3',pixel='4'))]
        inputs.unique(rows,({'1'},{'2'}))
        for prior in [({'3'},set()),(set(),{'4'})]:
            with self.assertRaises(ValueError):
                inputs.unique(rows,prior)
        with self.assertRaises(ValueError):
            inputs.unique(rows*2,(set(),set()))
        rows[0]['second']['pixel'] = '2'
        with self.assertRaises(ValueError):
            inputs.unique(rows,(set(),set()))


class Repeat(TestCase):
    def test_rank_correlations_and_tied_tenths(self):
        rng = np.random.default_rng(32)
        for n in (1,9,10,23,111,2073):
            x,y = (rng.integers(-4,3,(n,2)).astype(float) for _ in range(2))
            x[:min(n,2)] = 2
            domain = rng.random(x.shape)<.95
            domain[0] = True
            m = attribution.agreement(x,y,domain)
            result = score.confirm(x,y,domain,m)
            self.assertEqual(result['common'],int(domain.sum()))
            expected = attribution.top(x[domain])
            obtained = score.positive(x[domain])
            if expected is None:
                self.assertIsNone(obtained)
            else:
                self.assertEqual(sorted(obtained),list(np.flatnonzero(expected)))
            m['rank'] = 2
            with self.assertRaises(ValueError):
                score.confirm(x,y,domain,m)

    def test_flat_or_negative_is_missing(self):
        x = np.ones((20,20,20))
        y = np.arange(x.size,dtype='f').reshape(x.shape)
        z = x.astype(bool)
        for a,b in [(x,y),(-y,y),(y,-y)]:
            info = attribution.agreement(a,b,z)
            self.assertIsNone(info['dice'])
            self.assertIsNone(score.confirm(a,b,z,info)['overlap'])
            info['dice'] = 0
            with self.assertRaises(ValueError):
                score.confirm(a,b,z,info)

    def test_identity_and_missing(self):
        z,y,x = np.mgrid[-15:16,-14:16,-13:16]
        mask = (x*x+y*y+z*z<120)
        s = np.exp(-((x-3)**2+(y+2)**2+(z-1)**2)/20).astype('f')*mask
        fields = dict(signal=s,step=2.,signed=(s-.01).astype('f'),occ=mask.astype('f'))
        self.assertEqual(score.maps(None,fields),dict(state='missing'))
        with mock.patch.object(score.harmony_evaluate,'align',side_effect=RuntimeError):
            self.assertEqual(score.maps(fields,fields),dict(state='registration'))
        ok = score.maps(fields,fields)
        self.assertEqual(ok['state'],'aligned')
        self.assertAlmostEqual(ok['mask'],1.)
        self.assertAlmostEqual(ok['rank'],1.)
        self.assertAlmostEqual(ok['dice'],1.)

    def test_index_and_quality_abstention(self):
        fake = dict(pixel='a',values=[4.]*len(quality.NAMES),reason=None)
        model = dict(columns=[2,7],center=[-4,2],scale=[1,2],weights=[.1,-.4,-.1],threshold=.49)
        with mock.patch.object(score.quality_fit,'measure',return_value=fake):
            res = score.monitor(Path('invented'),dict(pixel='a'),model)
            self.assertAlmostEqual(res['index'],.5)
            fake.update(values=None,reason='spacing')
            self.assertEqual(score.monitor(Path('invented'),dict(pixel='a'),model),
                             dict(available=False,reason='spacing'))
            with self.assertRaises(ValueError):
                score.monitor(Path('invented'),dict(pixel='b'),model)


def artificial_pairs():
    def item(v,q):
        monitor = dict(available=False,reason='no data') if q is None else dict(available=True,index=q,check=q)
        if v is None:
            return dict(accepted=False,failure='boundary',quality=monitor)
        return dict(accepted=True,p=v,quality=monitor,icv=1200.+20*v,
                    regions=dict(Hippocampus=[2400.+v*250,2450.],LatVent=[10000.,10000.+100*v]))
    pairs = []
    for n in range(10):
        a = item(None if n in (0,2) else .4+n*.01,None if n in (0,2,7) else .4)
        b = item(None if n in (0,1) else .52 if n%2 else .43,.35 if n%3==0 else .8)
        if a['accepted'] and b['accepted']:
            align = dict(state='aligned',mask=.9,rank=.9-.05*n,dice=4/9,common=90,
                         sizes=[100,100],positive=[42,9],variable=[True,True],overlap=4)
            if n==3:
                align = dict(state='registration')
            if n==4:
                align.update(rank=None,dice=None,variable=[False,True],overlap=None)
            if n==5:
                align = dict(state='overlap',mask=.70)
            if n==6:
                align.update(positive=[8,20],dice=None,overlap=None)
        else:
            align = dict(state='missing')
        pairs.append(dict(index=n,scans=[a,b],registration=align))
    return pairs


class Comparison(TestCase):
    def test_separate_endpoints(self):
        rows = artificial_pairs()
        obj = results.aggregate(rows,.47,.4)
        recheck.compare(recheck.rebuild(rows,.47,.4),obj)
        self.assertEqual(obj['prediction']['availability'],dict(both=7,neither=1,first_only=1,second_only=1))
        self.assertEqual(obj['maps']['mask']['n'],5)
        self.assertEqual(obj['maps']['rank']['n'],4)
        self.assertEqual(obj['maps']['dice']['n'],3)
        self.assertEqual(obj['quality']['stops'],[3,0])
        self.assertEqual(obj['prediction']['changed']['k'],3)
        self.assertEqual(obj['quality']['down'],3)

    def test_intervals_and_threshold_edges(self):
        for n in range(11):
            for k in range(n+1):
                recheck.compare(recheck.frequency(k,n),results.rate([True]*k+[False]*(n-k)))
            values = [np.sin(i)/3-.1 for i in range(n)]
            recheck.compare(recheck.interval(values),results.describe(values))
        x = results.choices([(.50,.49),(.51,.50),(.48,.50)],.50)
        self.assertEqual((x['up'],x['down'],x['changed']['k']),(1,1,2))
        self.assertEqual(results.describe([2.])['ci'],None)
        self.assertEqual(results.rate([]),dict(k=0,n=0,rate=None,ci=None))

    def test_incomplete_pairs_and_tampering(self):
        rows = artificial_pairs()
        for batch in (rows[:-1],rows[:-1]+[rows[1]]):
            for method in (results.aggregate,recheck.rebuild):
                with self.assertRaises(ValueError):
                    method(batch,.47,.4)
        altered = deepcopy(rows)
        altered[-1]['registration']['overlap'] = 5
        with self.assertRaises(ValueError):
            recheck.rebuild(altered,.47,.4)
        altered = results.aggregate(rows,.47,.4)
        altered['quality']['values']['absolute']['ci'][1] += 1.e-7
        with self.assertRaises(ValueError):
            recheck.compare(recheck.rebuild(rows,.47,.4),altered)
        with self.assertRaises(ValueError):
            recheck.compare(1,True)
        with self.assertRaises(ValueError):
            recheck.compare(0.,None)

    def test_both_missing(self):
        rows = artificial_pairs()
        for row in rows:
            row.update(scans=deepcopy(rows[0]['scans']),registration={'state':'missing'})
        actual = results.aggregate(rows,.2,.7)
        recheck.compare(recheck.rebuild(rows,.2,.7),actual)
        self.assertEqual(actual['prediction']['availability']['neither'],10)
        self.assertIsNone(actual['prediction']['values']['signed']['mean'])
        self.assertIsNone(actual['prediction']['large']['rate'])
        self.assertIsNone(actual['maps']['dice']['ci'])

    def test_exact_d1_comparison(self):
        x = dict(accepted=False,failure='failed')
        base = dict(x,proof='x',digest='file',seconds=.2)
        extra = dict(x,quality=dict(available=False))
        results.match(extra,base)
        for key,value in (('p',.3),('failure','changed'),('accepted',True)):
            with self.assertRaises(ValueError):
                results.match(dict(extra,**{key:value}),base)

    def test_order_from_roster(self):
        ids = {'P4':dict(AgeMRI_W1='59'),'P2':dict(AgeMRI_W2='78')}
        paths = [f'{i}/ses-wave{v}/anat/{i}_ses-wave{v}_acq-MPRAGE_run-{r}_T1w.nii.gz'
                 for i,v in [('P2',2),('P4',1)] for r in (1,2)]
        got = recheck.ordered_pairs(paths,ids,2,2)
        self.assertEqual([(a,b,c) for a,b,c,_,_ in got],[(0,'P4',1),(1,'P2',2)])
        with self.assertRaises(ValueError):
            recheck.ordered_pairs(paths[1:],ids,2,2)

    def test_swapped_missing_flags(self):
        items = artificial_pairs()
        x,y = items[0],items[-1]
        x['registration'],y['registration'] = y['registration'],x['registration']
        for method in (results.aggregate,recheck.rebuild):
            with self.assertRaises(ValueError):
                method(items,.22,.5)

    def test_independent_calibration(self):
        model = {'offset':0.,'slope':2.}
        s = artificial_pairs()[-1]['scans'][0]
        s.update(logits=[-.5,0.,.5],p=.5,parity=0.,coverage=dict(acquired=160,brain=155,covered=155))
        recheck.scan(s,model,.4)
        for change in (dict(p=.501),dict(logits=[.5]*3),dict(icv=.4),
                       dict(coverage=dict(acquired=160,brain=128,covered=127)),
                       dict(quality=dict(available=True,index=.4,check=.39))):
            with self.assertRaises(ValueError):
                recheck.scan(dict(s,**change),model,.4)
