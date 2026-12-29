"""No MRIs, labels from a cohort or trained models are required here."""
from copy import deepcopy
from pathlib import Path
from unittest import TestCase,mock

import numpy as np

from cortex import quality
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
