"""Synthetic checks of cross-center pairing, failed scans and fixed cutoffs."""
from copy import deepcopy
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.special import expit

from cortex.study import grid_report as report


def baseline(z):
    x=np.array(z,'d')
    return dict(raw=x,p=expit(x),threshold=.55,balanced=.49)


def fixture():
    rng=np.random.default_rng(887)
    rows,prior,profiles,reasons=[],{},[],[]
    for g,name in enumerate(report.CENTERS):
        ids=[]
        for j in range(16):
            origin=dict(center=name,y=j%2,index=j,age=52+j*2)
            i=len(rows)
            ids.append(i)
            rows.append(dict(i=i,accepted=j!=3,origin=origin))
            x=rng.normal(size=(2,report.job.head.WIDTH))
            x[:,0]+=1.*origin['y']
            if name=='Besga':
                x[1]=x[0]
            reason='upstream' if j==3 else 'display' if (j==2 and g==1) else None
            profiles.append(None if reason else x)
            reasons.append(reason)
        y=np.array([rows[i]['origin']['y'] for i in ids])
        age=np.array([rows[i]['origin']['age'] for i in ids])
        z=y+rng.normal(size=len(y))
        z[3]=np.nan
        prior[name]=dict(ids=ids,y=y,age=age,models={'V':baseline(z),'J':baseline(z*.68)})
    eligible=report.job.subset(rows,reasons)
    lock=dict(**report.job.train_all(eligible,profiles),failures=reasons)
    return rows,lock,prior


class GridReport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data=fixture()
        cls.rows=report.assemble(*cls.data)
        cls.results,cls.changes=report.compare(cls.rows,193)

    def test_complete_groups(self):
        x,lock,original=self.data
        old=report.stats.compare(original,report.CENTERS,193)
        report.reference(self.results,old)
        self.assertEqual(len(x),48)
        self.assertEqual(len(lock['models']),7)
        self.assertEqual(len(self.results['overall']['models']),8)
        d=self.results[report.CENTERS[1]]['detail']
        self.assertEqual((d['J']['raw_scored'],d['Guard']['raw_scored']),(15,14))
        self.assertEqual(d['Guard']['n'],16)
        self.assertEqual(d['Form']['raw_scored'],d['Guard_display']['raw_scored'])
        selected=report.restrict(self.rows)
        tables,output=report.compare(selected,193)
        for g,n in zip(report.CENTERS,(15,14,15)):
            self.assertEqual(tables[g]['people'],n)
            self.assertEqual(output[g]['detail']['Volume']['paired'],n)
        json.dumps((tables,output,self.results,self.changes),allow_nan=False)

    def test_reject_reordering(self):
        a,b,c=deepcopy(self.data)
        c[report.CENTERS[0]]['ids'].reverse()
        with self.assertRaisesRegex(ValueError,'comparison group'):
            report.assemble(a,b,c)
        a,b,c=deepcopy(self.data)
        b['calibrations']['7']['models']['Form']['offset']=1.e6
        with self.assertRaisesRegex(ValueError,'prediction or policy'):
            report.assemble(a,b,c)
        a,b,c=deepcopy(self.data)
        b['profiles'][0][0][0]=500.
        with self.assertRaises(ValueError):
            report.assemble(a,b,c)

    def test_same_grid(self):
        a=self.changes['Besga']
        for k in report.METHODS:
            self.assertEqual(a['models'][k]['absolute']['estimate'],0.)
            self.assertEqual(a['models'][k]['absolute']['ci'],[0.,0.])
            # Both inner groups lost one positive in eight. At most 87.5%
            # sensitivity is possible, so a 90% cutoff and flips are undefined.
            self.assertIsNone(self.rows['Besga']['models'][k]['threshold'])
            self.assertIsNone(a['detail'][k]['higher'])
            self.assertIsNone(a['detail'][k]['lower'])
            self.assertIsNone(a['models'][k]['flips']['estimate'])
        item=report.criteria(self.results,self.changes)
        self.assertFalse(item['shape']['coverage'])
        self.assertFalse(item['shape_priority'])
        self.assertFalse(item['stability_priority'])
        self.assertFalse(item['external_validation'])

    def test_same_grid_defined_cutoff(self):
        a=baseline([0.,1.,2.,np.nan,-.5,.1])
        draws=report.stats.counts([1,0,1,0,1,0],111,101)
        score,item=report.drift(a,deepcopy(a),draws)
        self.assertEqual((item['higher'],item['lower'],item['decisions']),(0,0,5))
        self.assertTrue(np.all(score['flips']==0))

    def test_drift_direct(self):
        a=baseline([-.4,1.,-1.,np.nan,2.,.1])
        b=baseline([.9,-1.,2.,np.nan,1.,.1])
        draws=report.stats.counts([0,1,0,0,1,1],341,100)
        score,detail=report.drift(a,b,draws)
        self.assertEqual((detail['higher'],detail['lower']),(2,1))
        self.assertEqual((detail['n'],detail['paired']),(6,5))
        for j,row in enumerate(draws):
            x=np.repeat(b['p']-a['p'],row)
            if np.isfinite(x).any():
                self.assertAlmostEqual(score['shift'][j],np.nanmean(x),12)
                self.assertAlmostEqual(score['absolute'][j],np.nanmean(abs(x)),12)
        self.assertAlmostEqual(score['flips'][0],.6)
        b['threshold']=.44
        with self.assertRaises(ValueError):
            report.drift(a,b,draws)

    def test_unavailable_decisions(self):
        a=baseline([.2,1.,-.9,.4])
        b=baseline([-.3,-1.,.1,.4])
        a['threshold']=b['threshold']=None
        draws=report.stats.counts([0,1,1,0],61,101)
        score,detail=report.drift(a,b,draws)
        self.assertEqual((detail['paired'],detail['decisions'],detail['higher']),(4,0,None))
        self.assertTrue(np.isnan(score['flips']).all())
        self.assertTrue(np.isfinite(score['absolute']).all())
        a['p'][:]=np.nan
        with self.assertRaises(ValueError):
            report.drift(a,b,draws)
        b['p'][:]=np.nan
        info,counts=report.drift(a,b,draws)
        self.assertTrue(np.isnan(info['absolute']).all() and counts['largest'] is None)
        self.assertTrue((info['coverage']==0.).all())

    def test_decision_requirements(self):
        results,sensitivity=deepcopy(self.results),deepcopy(self.changes)
        for g in report.CENTERS:
            for k in report.METHODS+report.OTHERS:
                r=results[g]['detail'][k]
                parent=results[g]['detail']['J']
                r.update(raw_scored=parent['raw_scored'],calibrated=parent['calibrated'],
                         threshold={'collapsed':False})
        shape=results['overall']['contrasts']['Form-Volume']
        shape['balanced_accuracy']=dict(ci=[.01,.15],estimate=.08,valid=90,total=90)
        shape['auroc']['estimate']=0.
        guard=results['overall']['contrasts']['Guard-Form']
        guard['balanced_accuracy']['estimate']=0.
        drift=sensitivity['brainlat']['contrasts']['Guard-Form']
        drift['absolute']=dict(ci=[-.15,-.01],estimate=-.08,valid=90,total=90)
        flags=report.criteria(results,sensitivity)
        self.assertTrue(flags['shape_priority'] and flags['stability_priority'])
        self.assertFalse(flags['external_validation'])
        drift['absolute']['ci'][1]=0.
        shape['balanced_accuracy']['valid']-=1
        flags=report.criteria(results,sensitivity)
        self.assertFalse(flags['shape_priority'] or flags['stability_priority'])
        shape['balanced_accuracy']['valid']+=1
        drift['absolute']['ci'][1]=-.01
        results['Besga']['detail']['Form_display']['threshold']['collapsed']=True
        guard['balanced_accuracy']['estimate']=-.001
        flags=report.criteria(results,sensitivity)
        self.assertFalse(flags['shape_priority'] or flags['stability_priority'])

    def test_reference_receipts(self):
        with TemporaryDirectory() as folder:
            root=Path(folder)
            locks=[]
            for end in ('','-repeat'):
                path=root/(report.job.train.FOLDER+end)
                path.mkdir()
                f=path/'lock.json'
                f.write_text(json.dumps(dict(run=end)))
                locks.append(report.digest(f))
                (root/(path.name+'-selection.sha256')).write_text(locks[-1]+'\n')
            record=root/report.job.train.FOLDER/'repeated.json'
            record.write_text(json.dumps(dict(n=84,controls=42,locks=locks)))
            self.assertEqual(report.check_reference(root),locks[0])
            (path/'lock.json').write_text('{}')
            with self.assertRaisesRegex(ValueError,'reproduction'):
                report.check_reference(root)
            record.write_text(json.dumps(dict(n=84,controls=42,locks=locks[:1])))
            with self.assertRaisesRegex(ValueError,'reproduction'):
                report.check_reference(root)

    def test_equal_weight(self):
        model='Guard'
        values=[self.changes[k]['models'][model]['absolute']['estimate'] for k in report.CENTERS]
        for key,rows in [('overall',values),('brainlat',values[1:])]:
            self.assertAlmostEqual(self.changes[key]['models'][model]['absolute']['estimate'],
                                   np.mean(rows))
        other=deepcopy(self.results)
        other['overall']['models']['J']['coverage']['estimate']=-1
        with self.assertRaisesRegex(ValueError,'statistics'):
            report.reference(other,self.results)
