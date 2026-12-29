"""Artificial leave-one-center-out comparisons at full and reduced sample sizes."""
from __future__ import annotations

from copy import deepcopy
import unittest

import numpy as np

from cortex.study import center_lock as original, center_report as clinical, extension_audit as ext
from cortex.study import grid_training, local_training, transformer_fit
from cortex.study.prepare import require


def simulated(name,sizes=(12,15,14),reps=31):
    """Invent score vectors with missing cases, ties and constant outputs."""
    methods = ext.METHODS[name]
    rng = np.random.default_rng(623)
    rows,raw,prior,available = [],[],[],[]
    for j,(group,n) in enumerate(zip(ext.CENTERS,sizes,strict=True)):
        for p in range(n):
            i = len(rows)
            y = p%2
            good = j==0 or p%13 not in (4,7)
            rows.append(dict(i=i,accepted=good,origin=dict(y=y,center=group,age=53+((p*7)%39))))
            use = good and (name=='L3' or j==0 or p!=9)
            available.append(use)
            x,z = {},{}
            for m in range(1,7):
                if m&(1<<j):
                    continue
                a,b = {},{}
                for k in original.ALL_KINDS:
                    if not good and k!='T_all':
                        continue
                    w = round(rng.normal(.7*y,1),2)
                    b[k] = [w-.15,w,w+.21] if k in ext.audit.NEURAL else [w]
                if use:
                    for k in methods:
                        w = round(rng.normal(.5*y,1),1)
                        if k in ('Random','Signal'):
                            w = 1.
                        a[k] = [w,w if j==0 else w+.04] if name=='L5' else [w]
                x[str(m)] = a
                z[str(m)] = b
            raw.append(x)
            prior.append(z)
    obj = dict(calibrations=original.compute(rows,prior))
    past = clinical.assemble(rows,prior,obj['calibrations'])
    selected = [dict(r,accepted=g) for r,g in zip(rows,available,strict=True)]
    rules = {'T2':transformer_fit.calibrations,'L3':local_training.calibrate,
             'L5':grid_training.calibrate}[name](selected,raw)
    models = {}
    for m in range(1,8):
        fit = dict(mask=m,indices=[r['i'] for r in selected if r['accepted'] and
                                    m&ext.audit.BITS[r['origin']['center']]])
        models[str(m)] = ({k:deepcopy(fit) for k in methods} if name=='T2' else
                          dict(fit,models=dict.fromkeys(methods)))
    locked = dict(models=models,raw=raw,calibrations=rules)
    cases = {}
    for j,g in enumerate(ext.CENTERS):
        k = str(7-(1<<j))
        ids = past[g]['ids']
        spec = rules[k]['models']
        scores = {ref:past[g]['models'][ref] for ref in ext.BASELINES[name]}
        for arm in methods:
            for index in range(2 if name=='L5' else 1):
                v = [[raw[i][k][arm][index]] if available[i] else None for i in ids]
                scores[arm+('_display' if index else '')] = clinical.decode(v,spec[arm])
        cases[g] = dict(past[g],models=scores)
        if name=='L5':
            cases[g].update(accepted=np.array([available[i] for i in ids]))
    if name=='T2':
        result = ext.transformer_report.summarize(cases,reps)
    elif name=='L3':
        calc = ext.local_report.compare
        result = dict(results=calc(cases,reps),ages60to85=calc(clinical.age_limit(cases),reps))
        result['criteria'] = ext.local_report.criteria(result['results'])
    else:
        main,drift = ext.grid_report.compare(cases,reps)
        common,_ = ext.grid_report.compare(ext.grid_report.restrict(cases),reps)
        result = dict(results=main,drift=drift,common=common,criteria=ext.grid_report.criteria(main,drift))
    return rows,name,locked,obj,prior,available,result,reps


def map_observations(rows,raw):
    items = []
    for i,(r,entry) in enumerate(zip(rows,raw,strict=True)):
        g = r['origin']['center']
        z = dict(i=i,center=g,valid=r['accepted'])
        if z['valid']:
            val = entry[str(7-ext.audit.BITS[g])]['Pair'][0]
            terms = [val/61]*61
            z.update(raw=val,terms=terms,blocks=[sum(terms[:5]),sum(terms[5:37]),sum(terms[37:])],
                     intercept=0.,zero=[0,0],difference=1.,local=True,diffuse=i%2==0,
                     rank=(i%7)/8.,dice=.73 if i%2==0 else None,error=1.e-11)
        items.append(z)
    return items


class ExtensionRecount(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = {k:simulated(k) for k in ext.STUDIES}

    def test_recover_coverage_cutoffs_and_comparisons(self):
        for k,v in self.data.items():
            with self.subTest(k=k):
                result = ext.audit_result(*v)
                self.assertEqual(result['records'],41)
                self.assertEqual(result['tables']['results']['n'],41)
                self.assertEqual(result['calibration']['fits'],len(ext.METHODS[k])*7)
                self.assertEqual(result['tables']['results']['drift'],120 if k=='L5' else 0)
                if k=='T2':
                    self.assertIsNone(result['tables']['calibrated'])
                    self.assertLess(result['tables']['common']['n'],41)

    def test_no_clinical_claim_or_substitute_endpoint(self):
        for study,fixture in self.data.items():
            doc = deepcopy(fixture[6])
            doc['criteria']['external_validation'] = True
            with self.subTest(study=study),self.assertRaisesRegex(ValueError,'validation status'):
                ext.conclusions(doc,study)
        doc = deepcopy(self.data['T2'][6])
        doc['criteria']['priority'] = not doc['criteria']['priority']
        with self.assertRaisesRegex(ValueError,'advancement'):
            ext.conclusions(doc,'T2')

    def test_membership_violations_detected(self):
        for k,values in self.data.items():
            v = deepcopy(values)
            block = v[2]['models']['2']
            indices = block['Stable']['indices'] if k=='T2' else block['indices']
            indices.insert(0,0)
            with self.subTest(k=k),self.assertRaisesRegex(ValueError,'training set'):
                ext.validate_rules(v[0],v[2],v[5],k)

    def test_wrong_calibration_and_changed_coverage(self):
        r,k,locked,_,_,ok,_,_ = deepcopy(self.data['L3'])
        locked['calibrations']['5']['source'][0][0] += 1
        with self.assertRaisesRegex(ValueError,'wrong group'):
            ext.validate_rules(r,locked,ok,k)
        ok[0] = False
        with self.assertRaisesRegex(ValueError,'invalid score'):
            ext.validate_rules(r,locked,ok,k)

    def test_grid_changed_cutoff(self):
        v = deepcopy(self.data['L5'])
        v[2]['calibrations']['6']['models']['Guard']['balanced'] = .123
        with self.assertRaisesRegex(ValueError,'Cutoff'):
            ext.audit_result(*v)

    def test_native_display_direction_not_exchangeable(self):
        v = deepcopy(self.data['L5'])
        obs = v[6]['drift']['COB']['detail']['Guard']
        obs['higher'] = 100
        with self.assertRaisesRegex(ValueError,'Grid pair counts'):
            ext.audit_result(*v)

    def test_map_denominators_and_conservation(self):
        r,_,locked,*_ = self.data['L3']
        observed = map_observations(r,locked['raw'])
        summary = ext.local_report.map_summary(observed)
        self.assertEqual(ext.local_maps(r,observed,locked['raw'],summary),41)
        observed[0]['terms'][3] += .01
        with self.assertRaisesRegex(ValueError,'mismatch'):
            ext.local_maps(r,observed,locked['raw'],summary)

    def test_wrong_size_of_age_subset(self):
        data = deepcopy(self.data['T2'])
        data[6]['age']['CLB']['people'] += 1
        with self.assertRaisesRegex(ValueError,'Denominator'):
            ext.audit_result(*data)

    def test_same_score_different_interval(self):
        data = deepcopy(self.data['T2'])
        info = data[6]['results']['overall']['contrasts']['Stable-Terms']
        info['auroc']['ci'][0] += .05
        with self.assertRaisesRegex(ValueError,'mismatch'):
            ext.audit_result(*data)

    def test_wrong_plane_and_number_of_patches(self):
        rows,fields = [],[]
        for i,g in enumerate(ext.CENTERS):
            axes = [169,127,111]
            rows.append(dict(i=i,accepted=True,brain_axes=axes,origin=dict(center=g)))
            prop = dict(axes=axes.copy(),error=1.e-13,angle=i*2.,expansion=1+.02*i,
                        rms=4.+i/10.,margin=2.,patches=91+i,local=12)
            fields.append(dict(i=i,accepted=True,properties=prop))
        doc = ext.transformer_report.technical(rows,fields)
        self.assertEqual(ext.transformer_fields(rows,fields,doc),3)
        for key,value in [('axes',[168,127,111]),('patches',8),('expansion',1.51),('margin',1.5)]:
            v = deepcopy(fields)
            v[0]['properties'][key] = value
            with self.subTest(key=key),self.assertRaisesRegex(ValueError,'Technical values'):
                ext.transformer_fields(rows,v,doc)


if __name__=='__main__':
    for study in ext.STUDIES:
        v = simulated(study,(32,67,182),10_000)
        verified = ext.audit_result(*v)
        require(verified['records']==281 and verified['tables']['results']['n']==281,
                'Incomplete synthetic rehearsal')
        print('Artificial',study,verified['verified'],verified['tables'],flush=True)
