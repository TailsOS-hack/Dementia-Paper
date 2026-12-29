"""Synthetic checks for the age and stress reanalysis. No study scans."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy.stats import rankdata

from cortex.study import technical_recheck as review, norm_stats, transfer_report


def age_fixture(n=45,drop=True,flat=False,seed=1051):
    rng=np.random.default_rng(seed)
    g=[]
    t=[]
    for i in range(n):
        ok=not drop or i%31!=2
        age=float(52 if flat else 38+i%23)
        record=dict(index=i,age=age,accepted=ok)
        challenge=dict(age=age,origin=dict(i=i,age=age),accepted=ok)
        if ok:
            values={k:float(rng.integers(0,15))/14 for k in ['E','F','G','H','K0','K','L']}
            values['H']=.3
            record.update(scores={k:values[k] for k in review.AGE},
                          coverage=dict(brain=87,covered=87,acquired=111))
            challenge.update(scores={k:values[k] for k in review.FROZEN})
        else:
            record['failure']='artificial'
        g.append(record)
        t.append(challenge)
    return g,t


def summary(stage,rows,reps=257,seed=11420):
    fn,models=(norm_stats.technical,review.AGE) if stage=='g1' else (transfer_report.technical,review.FROZEN)
    thresholds={k:.5 for k in models}
    return fn(rows,thresholds,reps,seed),thresholds


def artificial_clinical(stage,n=32,reps=143):
    rng=np.random.default_rng(13)
    labels=np.array([1]*21+[0]*(n-21))
    names=review.AGE if stage=='g1' else review.FROZEN
    cuts={k:[.5]*n for k in names}
    scores=[{condition:{k:float(rng.uniform()) for k in names}
             for condition in review.paired.LEVELS} for _ in range(n)]
    return norm_stats.clinical(labels,scores,cuts,reps,
                               contrasts=[tuple(k.split('_')) for k in review.PAIRS[stage]])


def put(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,sort_keys=True,allow_nan=False))
    return review.digest(path)


def challenge(root,stage,items):
    files=[put(root/'transfer'/stage/f'{j:03}.json',row) for j,row in enumerate(items)]
    method={'test':stage}
    put(root/'transfer'/stage/'method.json',method)
    return put(root/'transfer'/stage/'index.json',dict(method=method,records=files))


def replay_fixture(folder):
    source=folder/'age-replay/temple'
    keys=[f'{k:064x}' for k in range(12)]
    fields={}
    for j,k in enumerate(keys):
        f=source/'fields'/(k+'.json')
        f.parent.mkdir(parents=True,exist_ok=True)
        data=f.with_suffix('.npy')
        valid=j!=4
        if valid:
            data.write_bytes(b'artificial array')
        record=dict(input=k,rejection=None if valid else 'artificial',
                    labels=review.digest(data) if valid else None)
        fields[k]=put(f,record)
        mode='failed' if not valid else 'recomputed' if j in (0,10) else 'reused'
        put(source/'checks'/f.name,dict(mode=mode,key=k,receipt=fields[k]))
    h=put(source/'manifest.json',dict(fields=fields,original=keys,spec=dict(cohort='temple')))
    put(source/'manifest-proof.json',dict(digest=h))
    counts=dict(failed=1,recomputed=2,reused=9)
    put(source/'replay.json',dict(link=h,challenge='abc',eligible=12,counts=counts))
    return keys,counts


class RankTests(unittest.TestCase):
    def test_weights(self):
        age=np.array([23.,21.,23.,37.,23.,37.])
        ix=np.array([[1,2,3,4,4,2],[0,1,2,3,4,5],[5]*6,[0,5,5,1,1,1]])
        freq=np.stack([np.bincount(q,minlength=6) for q in ix])
        r=review.rank_matrix(age,freq)
        for row,order in zip(r,ix,strict=True):
            np.testing.assert_array_equal(row[order],rankdata(age[order])*2-7)

    def test_invalid_weighting(self):
        with self.assertRaises(ValueError):
            review.rank_matrix(np.ones(4),np.zeros((3,4),int))
        with self.assertRaises(ValueError):
            review.rank_matrix(np.ones(4),np.ones((3,4),float))
        with self.assertRaises(ValueError):
            review.rank_matrix(np.array([1.,np.nan]),np.ones((3,2),int))

    def test_all_sizes(self):
        for n in (1,2,11,29,45,114):
            for stage,rows in zip(('g1','transfer'),age_fixture(n),strict=True):
                r,cuts=summary(stage,rows)
                review.verify_age(stage,rows,cuts,r,11420,257)

    def test_flat_age(self):
        for stage,rows in zip(('g1','transfer'),age_fixture(66,False,True),strict=True):
            r,cuts=summary(stage,rows)
            self.assertFalse(r['estimable'])
            review.verify_age(stage,rows,cuts,r,11420,257)
            r['estimable']=True
            with self.assertRaises(ValueError):
                review.verify_age(stage,rows,cuts,r,11420,257)

    def test_missing_and_changed(self):
        rows=age_fixture()[0]
        base,cuts=summary('g1',rows)
        for field,path in [('above',('models','E','threshold_count')),
                           ('fold',('models','G','slope_decade','valid_resamples')),
                           ('age',('differences','G_E','absolute_age','estimate')),
                           ('shift',('differences','H_E','signed_score','estimate')),
                           ('coverage',('support','covered')),('group',('eligible',))]:
            r=deepcopy(base)
            ref=r
            for k in path[:-1]:
                ref=ref[k]
            ref[path[-1]]+=1
            with self.subTest(field=field),self.assertRaises(ValueError):
                review.verify_age('g1',rows,cuts,r,11420,257)

    def test_replication(self):
        rows=age_fixture()[1]
        r,cuts=summary('transfer',rows)
        review.verify_age('transfer',rows,cuts,r,11420,257)
        with self.assertRaises(ValueError):
            review.verify_age('transfer',rows,cuts,r,11421,257)
        rows[2]['accepted']=True
        rows[2]['scores']=dict(cuts)
        with self.assertRaises(ValueError):
            review.verify_age('transfer',rows,cuts,r,11420,257)

    def test_undefined_and_unstable(self):
        x=[1.,1.,.5,float('nan'),-.5,.1]
        r=norm_stats.intervals(x)
        self.assertIsNone(review.interval(r,np.asarray(x)))
        x[0]=np.nan
        r=norm_stats.intervals(x)
        self.assertIsNone(review.interval(r,np.asarray(x)))
        r['ci']=[-1.,1.]
        with self.assertRaises(ValueError):
            review.interval(r,np.asarray(x))


class CriteriaTests(unittest.TestCase):
    def test_gates(self):
        for stage,rows in zip(('g1','transfer'),age_fixture(),strict=True):
            d=artificial_clinical(stage)
            r,_=summary(stage,rows)
            decision=norm_stats.advance(d,r) if stage=='g1' else transfer_report.decision(d,r)
            out=review.criteria(stage,d,r,decision)
            self.assertEqual(out['as_recorded'],all(decision['criteria'].values()))
            decision['criteria']['coverage']=not decision['criteria']['coverage']
            with self.assertRaises(ValueError):
                review.criteria(stage,d,r,decision)

    def test_false_decline(self):
        rows=age_fixture()[0]
        d=artificial_clinical('g1')
        r,_=summary('g1',rows)
        d['arms']['G']=deepcopy(d['arms']['F'])
        z=d['differences']['G_F']
        z['stressed_balanced']['mean']=-1.e-17
        z['clean_balanced']['mean']=0.
        decision=norm_stats.advance(d,r)
        out=review.criteria('g1',d,r,decision)
        self.assertEqual(out['changes'],['stressed_accuracy'])
        z['clean_balanced']['mean']=.02
        with self.assertRaises(ValueError):
            review.criteria('g1',d,r,decision)

    def test_paired_synthetic(self):
        y=[i%2 for i in range(32)]
        rng=np.random.default_rng(120)
        examples=[]
        allcuts={k:[.5]*len(y) for k in review.FROZEN}
        for i in range(32):
            row={k:{m:float(rng.random()) for m in review.FROZEN} for k in review.paired.LEVELS}
            examples.append(row)
        raw=norm_stats.clinical(np.array(y),examples,allcuts,
                               contrasts=[tuple(k.split('_')) for k in review.PAIRS['transfer']])
        self.assertEqual(review.paired.paired(y,examples,allcuts,raw),(16,20))
        raw['arms']['K']['views']['clean']['tp']+=1
        with self.assertRaises(ValueError):
            review.paired.paired(y,examples,allcuts,raw)


class FileTests(unittest.TestCase):
    def test_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            keys,counts=replay_fixture(root)
            self.assertEqual(review.replay(root,'temple',keys,'abc'),counts)
            for q,a in [(keys[::-1],'abc'),(keys,'xyz')]:
                with self.assertRaises(ValueError):
                    review.replay(root,'temple',q,a)
            path=root/'age-replay/temple/fields'/(keys[1]+'.npy')
            path.write_bytes(b'changed')
            with self.assertRaises(ValueError):
                review.replay(root,'temple',keys,'abc')

    def test_bad_record(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            a=dict(row=0,origin=dict(E=.2,accepted=True),accepted=True,scores=dict(E=.2,K=.3,K0=.2,L=.5),
                   coverage=dict(covered=85,brain=85),original_error=.0,mass_error=.0)
            b=dict(row=1,origin=dict(E=None,accepted=False),accepted=False)
            h=challenge(root,'stress',[a,b])
            self.assertEqual(review.transferred(root,'stress',2,h),[a,b])
            for changed in [[a,a],[a,dict(b,scores=a['scores'])],[dict(a,mass_error=.2),b],
                            [dict(a,scores=dict(a['scores'],E=.25)),b]]:
                new=challenge(root,'stress',changed)
                with self.assertRaises(ValueError):
                    review.transferred(root,'stress',2,h)
                with self.assertRaises(ValueError):
                    review.transferred(root,'stress',2,new)

    def test_support(self):
        rows=[dict(accepted=True,coverage=dict(brain=14,covered=14,acquired=18),
                   original_error=0.,mass_error=1.e-9),dict(accepted=False)]
        proof=dict(acquired=2,scored=1,planes=rows[0]['coverage'].copy(),max_error=0.,mass_error=1.e-9)
        review.confirm_support(rows,proof)
        for changed in [dict(proof,scored=2),dict(proof,max_error=1.e-7),
                        dict(proof,planes=dict(proof['planes'],brain=3))]:
            with self.assertRaises(ValueError):
                review.confirm_support(rows,changed)

    def test_incomplete_study(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for part in ['g1','transfer']:
                with self.assertRaises(ValueError):
                    review.run(root,part)
                self.assertFalse((root/part/'results/recheck.json').exists())

    def test_early_lock(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            h=put(root/'g1/lock.json',dict(roles=[1,2,3]))
            (root/'g1/lock.sha256').write_text(h)
            (root/'g1-selection.sha256').write_text(h)
            self.assertEqual(review.checked_lock(root,'g1')[1],h)
            (root/'g1-selection.sha256').write_text('0'*64)
            with self.assertRaises(ValueError):
                review.checked_lock(root,'g1')


if __name__=='__main__':
    unittest.main()
