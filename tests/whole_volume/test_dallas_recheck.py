"""Entirely artificial D1 scores and measurements. No study inputs."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from cortex.study import dallas_recheck as check, dallas_stats as stats


def simulated(sizes=(92,68,47),seed=561):
    rng=np.random.default_rng(seed)
    people=[]
    for i in range(sizes[0]):
        age=int(rng.integers(56,81)) if i%6 else int(rng.integers(24,56))
        people.append(dict(key=f'row{i:04d}',age=age,sex='mf'[i%2],ethnicity='n/a' if i%8 else 'coded',
                           race=('first','second','third')[i%3],education=12.+i%8 if i%15 else None))
    waves={}
    for wave,n in enumerate(sizes,1):
        rows=[]
        for j,base in enumerate(people[:n]):
            dt=(wave-1)*(3.+.01*(j%17))
            age=base['age']+int(dt)
            measures={}
            if j%8:
                measures['amyloid']=dict(value=float(1+.075*rng.normal()+.01*wave),
                                         years=float(rng.integers(10))/10)
            if wave==2 and j%2:
                measures['tau']=dict(value=float(1+.06*rng.normal()),years=.25)
            regions={q:rng.integers(0,75,size=2).tolist() for q in check.REGIONS}
            if j%13 or wave==1:
                measures['structural']={k:(np.array(pair)+rng.integers(0,12,size=2)).tolist()
                                        for k,pair in regions.items()}
            record=dict(base,age=age,elapsed=dt,measures=measures,
                        age_group='under56' if age<56 else '56to69' if age<70 else '70up')
            if (j+wave)%19:
                p=round(float(rng.uniform()),2)
                record.update(accepted=True,p=p,regions=regions,positive=j%5!=1,parity=1.e-8,
                              fractions=dict(zip(check.BRAIN,rng.uniform(size=len(check.BRAIN)).tolist(),
                                                 strict=True)),readout=None,
                              coverage=dict(acquired=100,brain=92,covered=92,background=8))
            else:
                record.update(accepted=False,failure='artificial failure')
            rows.append(record)
        waves[wave]=rows
    return waves


def report(waves,cut=.43,reps=101):
    b=waves[1]
    doc=dict(entry=stats.at_entry(b,cut),threshold=cut,
             visits={w:stats.describe(v,cut) for w,v in waves.items()},
             principal=stats.association(b),half_year=stats.association(b,years=.5),
             all_ages=stats.association(b,age_limit=False),
             repeated={w:stats.association(waves[w]) for w in (2,3)},
             tau=stats.association(waves[2],'tau'),
             annual={w:{k:stats.yearly(b,waves[w],cut,age_limit=a,reps=reps)
                        for k,a in (('all',False),('matched',True))} for w in (2,3)},
             complete=stats.three([waves[w] for w in (1,2,3)]),
             measurements={w:stats.morphology(v,check.REGIONS,reps if w==1 else 0)
                           for w,v in waves.items()})
    return json.loads(json.dumps(doc,allow_nan=False,sort_keys=True))


class MathTests(unittest.TestCase):
    def test_ranks(self):
        np.testing.assert_array_equal(check.midranks([2,3,2,-2,2,-2]),[4.,6.,4.,1.5,4.,1.5])
        self.assertAlmostEqual(check.correlation([0,1,1],[1,0,0]),-1)
        self.assertIsNone(check.correlation([2,2],[1,2]))

    def test_rank_and_bias_by_multiplicities(self):
        rng=np.random.default_rng(541)
        for n in [2,7,25,78]:
            for draws in [70,191,421]:
                for a,b in [(rng.integers(0,5,n),rng.integers(0,4,n)),(np.ones(n),np.zeros(n))]:
                    check.match(check.agreement(a,b,draws),stats.agreement(a,b,draws))
                    check.match(check.change(a,draws),stats.summary(a,n=draws))

    def test_count_endpoints(self):
        for total in range(45):
            for hits in range(total+1):
                check.limits(total,hits,stats.exact(hits,total))
        for example in [(0,0,[0,1]),(9,1,[0.,1.]),(9,3,[1.,0.]),(2,3,None)]:
            with self.assertRaises(ValueError):
                check.limits(*example)

    def test_no_silent_extrapolation(self):
        for a,b in [(None,0),(0,False),(float('nan'),float('nan')),(np.inf,np.inf),
                    (dict(a=1),dict(a=1,b=2)),([1.,2.],[1.]),(0.,1.e-5)]:
            with self.assertRaises(ValueError):
                check.match(a,b)

    def test_no_cases(self):
        check.association([],stats.association([]))
        check.match(check.change([],2),stats.summary([],n=2))
        check.match(check.change([.25],2),stats.summary([.25],n=2))
        check.match(check.agreement([],[],3),stats.agreement([],[],3))

    def test_exact_delete_one(self):
        rng=np.random.default_rng(901)
        x=np.c_[np.ones(78),rng.normal(size=(78,2))]
        for z in [x,x[:12],np.c_[x,x[:,1]],np.c_[x,np.arange(len(x))==5]]:
            y=1.3*z[:,1]+rng.normal(size=len(z))*(1+abs(z[:,2]))
            names=list('abcd')[:z.shape[1]]
            q=stats.regression(y,z,names)
            v=check.regression(q,z,y,names)
            self.assertEqual(q['estimable'],v is not None)
            if v is not None:
                q['terms']['a']['se']+=.01
                with self.assertRaises(ValueError):
                    check.regression(q,z,y,names)

    def test_rank_deficient_descriptor(self):
        for fixed in ('sex','education'):
            rows=simulated()[1]
            for r in rows:
                r[fixed]='m' if fixed=='sex' else 13.
            res=stats.association(rows)
            self.assertFalse(res['estimable'])
            check.association(rows,res)


class FullTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.waves=simulated()
        cls.doc=report(cls.waves)

    def test_complete(self):
        counts=check.verify(self.waves,.43,self.doc,101)
        self.assertEqual((counts['records'],counts['measurements']),(207,45))

    def test_regression_change(self):
        for spec in ['principal','all_ages']:
            self.assertTrue(self.doc[spec]['estimable'])
            for variable in ['beta','se','ci']:
                d=deepcopy(self.doc)
                q=d[spec]['adjusted']['terms']['suvr_z']
                if variable=='ci':
                    q[variable][0]-=.01
                else:
                    q[variable]+=.01
                with self.assertRaises(ValueError):
                    check.association(self.waves[1],d[spec],age=spec=='principal')

    def test_attrition(self):
        rows=self.waves[1]
        d=deepcopy(self.doc['half_year'])
        check.association(rows,d,lag=.5)
        d['excluded']['outside_age']+=1
        with self.assertRaises(ValueError):
            check.association(rows,d,lag=.5)
        with self.assertRaises(ValueError):
            check.association(rows,self.doc['half_year'],lag=1.)

    def test_paired(self):
        a,b=self.waves[1],self.waves[3]
        q=self.doc['annual']['3']['all']
        check.follow(a[::-1],b[::-1],.43,q,False,101)
        for duplicate in [(a,b+b[:1]),(a[1:],b),(a+a[:2],b)]:
            with self.assertRaises(ValueError):
                check.follow(*duplicate,.43,q,False,101)
        for k in ['raw','annual']:
            doc=deepcopy(q)
            doc[k]['ci'][0]+=.001
            with self.assertRaises(ValueError):
                check.follow(a,b,.43,doc,False,101)

    def test_laterality(self):
        rows=deepcopy(self.waves[1])
        for r in rows:
            if r['accepted']:
                r['regions']['Amygdala'].reverse()
        with self.assertRaises(ValueError):
            check.match(check.volumes(rows,101),self.doc['measurements']['1'])

    def test_dropped_record_or_wrong_threshold(self):
        cases=deepcopy(self.waves)
        cases[1].pop(5)
        for a,t in [(cases,.43),(self.waves,.5)]:
            with self.assertRaises(ValueError):
                check.verify(a,t,self.doc,101)

    def test_failed_requests(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            with self.assertRaises(ValueError):
                check.run(root)
            (root/'dallas-scores').mkdir()
            (root/'dallas-scores/finished.json').write_text('{}')
            with self.assertRaises(ValueError):
                check.run(root)
            self.assertFalse((root/'dallas-scores/recheck.json').exists())

    def test_receipt_is_immutable(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            out=root/'dallas-scores'
            out.mkdir()
            args=({'mock':'yes'},self.waves,.43,dict(principal=dict(n=205,excluded={'unscored':2})))
            with patch.object(check,'inputs',return_value=args),patch.object(check,'ledger',return_value=args[0]), \
                 patch.object(check,'verify',return_value={'records':207}):
                check.run(root)
                path=out/'recheck.json'
                initial=path.read_bytes()
                check.run(root)
                self.assertEqual(initial,path.read_bytes())
                path.write_text('{}')
                with self.assertRaises(ValueError):
                    check.run(root)
                self.assertEqual(path.read_text(),'{}')



class LinkTests(unittest.TestCase):
    def test_joins_by_digest_without_order(self):
        with tempfile.TemporaryDirectory() as x:
            root=Path(x)
            for group in ['dallas','dallas-scores','run']:
                (root/group).mkdir()
            def put(name,obj):
                path=root/name
                path.write_text(json.dumps(obj,allow_nan=False))
                return check.digest(path)
            records=simulated((464,300,193))
            people={r['key']:{'Sex':r['sex'],'Race':r['race'],'Ethnicity':r['ethnicity'],
                               'EduYrsEstCap':str(r['education']) if r['education'] is not None else 'n/a',
                               'AgeMRI_W2':'n/a','AgeMRI_W3':'n/a'} for r in records[1]}
            audit,inventory,receipt,links=[],[],[],{}
            for w,batch in records.items():
                for j,r in enumerate(batch):
                    counts={'structural':(464,295,190),'amyloid':(276,167,56),'tau':(0,32,0)}
                    r['measures']={k:{'simulated':True} for k,c in counts.items() if j<c[w-1]}
                    key=r['key']
                    people[key][f'AgeMRI_W{w}']=str(r['age'])
                    people[key][f'MRIW1toW{w}']=str(r['elapsed'])
                    n=len(inventory)
                    h=f'{n+1:064x}'
                    links[key+'/'+str(w)]=r['measures']
                    inventory.append(dict(participant=key,wave=w,digest=h,file=str(n)))
                    audit.append(dict(digest=h,file=str(n),planes=100))
                    score={k:v for k,v in r.items() if k in
                           ('accepted','p','failure','parity','readout','regions','positive','coverage','fractions')}
                    receipt.append(put(f'dallas-scores/{n:04d}.json',dict(score,digest=h,proof='ok')))
            put('dallas-scores/finished.json',dict(hashes=receipt,proof='ok'))
            put('dallas-scores/summary.json',dict(summary={}))
            put('dallas/linked.json',dict(values=links))
            put('dallas/audit.json',dict(scans=audit[::-1]))
            put('dallas/inventory.json',dict(scans=inventory[::-1]))
            put('run/lock.json',dict(candidate='E',arms=dict(E=dict(calibration=dict(threshold=.43)))))
            with patch.object(check,'ledger',return_value={}), \
                 patch.object(check,'rebuild',side_effect=lambda *_:deepcopy(links)), \
                 patch.object(check,'read_roster',return_value=people):
                _,waves,cut,_=check.inputs(root)
                self.assertEqual(cut,.43)
                for w in records:
                    for r,v in zip(records[w],waves[w],strict=True):
                        self.assertEqual(r,{k:v[k] for k in r})
                put('dallas/inventory.json',dict(scans=[*inventory[:-1],inventory[-2]]))
                with self.assertRaises(ValueError):
                    check.inputs(root)
                put('dallas/inventory.json',dict(scans=inventory))
                put('dallas-scores/0001.json',{})
                with self.assertRaises(ValueError):
                    check.inputs(root)

    def test_workbook(self):
        try:
            import openpyxl
        except ModuleNotFoundError:
            self.skipTest('Workbook test requires the optional D1 reader')
        if openpyxl.__version__!='3.1.5':
            self.skipTest('Reader not at the D1 version')
        with tempfile.TemporaryDirectory() as x:
            home=Path(x)
            (home/'measures').mkdir()
            persons={'mock1':{'AgeMRI_W1':'67','AgeMRI_W2':'72','AgeMRI_W3':'n/a'},
                     'mock3':{'AgeMRI_W1':'66','AgeMRI_W2':'n/a','AgeMRI_W3':'72'}}
            for name,prefix in [('structural','SubcorticalVolume-W'),('tau','wave'),('amyloid','Wave')]:
                b=openpyxl.Workbook()
                b.remove(b.active)
                for w in range(1+(name=='tau'),4):
                    sheet=b.create_sheet(prefix+str(w))
                    title=['S#','Wave']
                    if name=='structural':
                        sheet.append(title+['SubVolumes']+[side+k+'Vol' for k in check.REGIONS for side in ('Lh','Rh')])
                        sheet.append([1,w,1]+list(range(10)))
                    else:
                        sheet.append(title+(['Amyloid','MRItoAmyloid','GlobalSUVR'] if name=='amyloid'
                                            else ['Tau','MRItoTau','TemporalMetaSUVR']))
                        sheet.append([1,w,1,-1.,1.03])
                        sheet.append([3,w,1,1.001,1.14])
                b.save(home/'measures'/(name+'.xlsx'))
                b.close()
            result=check.rebuild(home,persons)
            self.assertEqual(set(result),{'mock1/1','mock1/2'})
            self.assertEqual(result['mock1/2']['tau'],dict(value=1.03,years=1.))
            self.assertEqual(result['mock1/1']['structural']['Amygdala'],[6,7])
            with self.assertRaises(ValueError):
                check.rebuild(home,{'mock1':persons['mock1']})

if __name__=='__main__':
    unittest.main()
