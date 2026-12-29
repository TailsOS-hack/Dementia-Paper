"""Artificial group data to test exclusions and out-of-center calibration."""
from copy import deepcopy
import unittest
from unittest.mock import patch
from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np
from cortex.study import transformer_fit as fit,transformer_head as head,center_sampling as split
def experiment(width=5,sizes=(14,14,14),seed=978,fail=True):
    records,features=[],[]
    rng=np.random.default_rng(seed)
    for c,(center,n) in enumerate(zip(split.GROUPS,sizes,strict=True)):
        for j in range(n):
            i=len(records)
            y=j%2
            age=float(rng.uniform(52,92))
            x=rng.normal(size=(4,width))
            x[1]+=y*.6+.2*c
            x[2]+=.25*y
            ratios=rng.dirichlet(np.arange(1,9))
            ok=not fail or j>0
            row=dict(i=i,accepted=ok,origin=dict(center=center,index=j,age=age,y=y),
                     ratios=ratios.tolist())
            features.append(x if ok else None)
            records.append(row)
    return records,features


class TrainingSplitTests(unittest.TestCase):
    def setUp(self):
        w=patch.object(fit.data,'WIDTH',5)
        self.addCleanup(w.stop)
        w.start()
        self.rows,self.features=experiment()
        self.models=fit.fits(self.rows,self.features)
        self.raw=fit.predict(self.rows,self.features,self.models)
        self.cuts=fit.calibrations(self.rows,self.raw)

    def test_counts_and_eligibility(self):
        self.assertEqual(sum(len(v) for v in self.models.values()),42)
        self.assertEqual(sum(len(v['models']) for v in self.cuts.values()),24)
        for i,r in enumerate(self.rows):
            for key,block in self.raw[i].items():
                self.assertNotIn(r['origin']['center'],split.groups(int(key)))
                self.assertEqual(len(block),6 if r['accepted'] else 0)
                self.assertNotEqual(key,'7')
        self.assertEqual(self.cuts['7']['models']['Terms']['n'],42)
        self.assertEqual(self.cuts['7']['models']['Terms']['available'],39)

    def test_omitted_labels_age_and_all_features_cannot_affect_outer_models_and_cutoffs(self):
        changed,features=deepcopy((self.rows,self.features))
        for i in range(14):
            changed[i]['origin']['age']=101.
            changed[i]['origin']['y']=1-changed[i]['origin']['y']
            changed[i]['ratios']=changed[i]['ratios'][::-1]
            if features[i] is not None:
                features[i]+=30.
        models=fit.fits(changed,features)
        raw=fit.predict(changed,features,models)
        cuts=fit.calibrations(changed,raw)
        for key in ['2','4','6']:
            self.assertEqual(models[key],self.models[key])
        self.assertEqual(cuts['6'],self.cuts['6'])
        self.assertNotEqual(raw[1]['6']['Mean'],self.raw[1]['6']['Mean'])
        self.assertNotEqual(cuts['7'],self.cuts['7'])

    def test_calibration_ignores_ineligible_scores(self):
        partner='6'
        held_out=deepcopy(self.raw)
        for i in range(1,14):
            held_out[i][partner]['Stable']=[-1000.]
        self.assertEqual(fit.calibrations(self.rows,held_out)[partner],self.cuts[partner])
        for mask,item in self.cuts.items():
            for i,source in item['source']:
                bit=split.group_key(self.rows[i]['origin']['center'])
                self.assertEqual(int(mask)^bit,source)

    def test_corrupted_models_or_scores(self):
        x=deepcopy(self.models)
        x['6']['First']['indices'].append(0)
        with self.assertRaises(ValueError):
            fit.predict(self.rows,self.features,x)
        bad=deepcopy(self.raw)
        bad[0]['2']['Terms']=[1.]
        with self.assertRaises(ValueError):
            fit.validate(self.rows,bad)
        self.features[0]=np.ones((4,5))
        with self.assertRaises(ValueError):
            fit.fits(self.rows,self.features)

    def test_seal_is_mandatory_and_detects_mutations(self):
        with TemporaryDirectory() as folder,patch.object(fit,'version',return_value={'method':'fixed'}),                 patch.object(fit.data,'fetch',return_value=(self.rows,self.features)):
            root=Path(folder)
            fit.run(root,False)
            ref=root/fit.FOLDER
            stamp=root/(fit.FOLDER+'-selection.sha256')
            stamp.write_bytes((ref/'lock.sha256').read_bytes())
            with self.assertRaises(FileNotFoundError):
                fit.confirmed(root)
            fit.run(root,True)
            self.assertEqual(fit.confirmed(root)['models'],self.models)
            self.features[1]+=2.
            with self.assertRaises(ValueError):
                fit.run(root,True)
            stamp.write_text('0'*64)
            with self.assertRaises(ValueError):
                fit.confirmed(root)
