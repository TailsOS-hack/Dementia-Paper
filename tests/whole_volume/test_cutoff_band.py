"""Synthetic checks of the fixed-network calibration sensitivity calculation."""
from __future__ import annotations
from copy import deepcopy
from itertools import combinations,product
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as Obj
import unittest
from unittest.mock import patch
import numpy as np
from scipy.special import expit

from cortex import cutoff as ui
from cortex.study import cutoff_band as audit,statistics as stats


class RankTest(unittest.TestCase):
    def test_different_ranks_and_denominators(self):
        for n,m,d in product([4,9,10,11,15,20,21,22], [3,7], [0,1,2]):
            for u in range(n+1):
                # Direct count from the integer empirical sensitivity constraint.
                initial=(n-u)*10 < 9*n
                changes=0
                for ix in combinations(range(n+m),d):
                    remain=n-sum(k<n for k in ix)
                    below=u-sum(k<u for k in ix)
                    changes+=(((remain-below)*10 < 9*remain)!=initial)
                self.assertEqual(changes,audit.changes(n,m,u,d))

    def test_invalid_counts(self):
        for args in ((1,9,0,1),(15,2,1,2),(7,8,10,1),(4,5,-1,2),(5,5,0,False)):
            with self.assertRaises(ValueError):
                audit.changes(*args)

    def test_boundaries_and_ties(self):
        for lo,cut,hi in [(2.,3.,4.),(2.,2.,4.),(2.,3.,3.),(-5.,)*3]:
            for point in {lo,cut,hi}:
                for v in (point,math.nextafter(point,-math.inf),math.nextafter(point,math.inf)):
                    old=v>=cut
                    minimum=1 if (v>=hi)!=old else 2 if (v>=lo)!=old else 0
                    self.assertEqual(ui.at_raw(v,lo,cut,hi),minimum)
        for point in (float('nan'),float('inf'),True):
            with self.assertRaises(ValueError):
                ui.at_raw(point,1.,2.,3.)


class Replay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.y=np.repeat([1,0],[21,11])
        cls.inner=np.r_[np.arange(-10,11)*.1,np.linspace(-1,1,11)]
        cls.outer=np.array([-1.2,-.95,-.9,-.85,-.8,-.75,-.7,-.65,.5])
        cls.cal=stats.calibrate(cls.y,cls.inner)[0]
        cls.result,bands=audit.derive(cls.y,cls.inner,cls.outer,cls.cal)
        a,b,t=(cls.cal[k] for k in ('slope','offset','threshold'))
        cls.model=Obj(arm='E',fingerprint='7'*64,slope=a,offset=b,threshold=t)
        cls.card={'version':ui.VERSION,'counts':[21,11],'model':cls.model.fingerprint,
                  'slope':a,'offset':b,'threshold':t,**bands}

    def example(self,x):
        p=float(expit(x*self.model.slope+self.model.offset))
        return Obj(raw=[x]*3,probability=p,called_ad=p>=self.model.threshold,
                   threshold=self.model.threshold)

    def test_exhaustive_pair_count(self):
        self.assertEqual(self.result['1']['comparisons'],32*9)
        self.assertEqual(self.result['2']['comparisons'],496*9)
        # At the third AD record or just above it, any of three single omissions.
        self.assertEqual(self.result['1']['changed'],6)
        # Cases at the second AD record change if both deletions are other ADs.
        self.assertEqual(self.result['2']['to_ad'],2*math.comb(19,2))
        self.assertEqual(self.result['2']['to_cn'],2*(3*11+math.comb(3,2)))
        self.assertEqual(self.result['ever'],4)
        self.assertEqual(self.result['pair_only'],2)

    def test_boundary_display(self):
        for cut in self.card['endpoints']:
            for x in (cut,cut+1e-9,cut-1e-9):
                self.assertEqual(ui.inspect(self.card,self.model,self.example(x)),
                                 {'near':True,'minimum':None})
        for x,d in ((-.97,0),(-.85,2),(-.72,1),(-.69,0),(1.7,0)):
            self.assertEqual(ui.inspect(self.card,self.model,self.example(x)),
                             {'near':False,'minimum':d})

    def test_bad_descriptor_or_input(self):
        for key,value in (('counts',[20,12]),('model','6'*64),('model',None),
                          ('endpoints',[0.,1.,2.]),('endpoints',[0.,-.1,2.]),
                          ('slope',0.),('offset',1.4),('guards',[[0,0]]*3),
                          ('threshold',.1),('version','wrong'),('extra',True)):
            with self.assertRaises(ValueError):
                ui.inspect({**self.card,key:value},self.model,self.example(-.75))
        for key,value in (('raw',[0.,0.]),('called_ad',False),('probability',1.),('threshold',.6)):
            e=self.example(-.75)
            setattr(e,key,value)
            with self.assertRaises(ValueError):
                ui.inspect(self.card,self.model,e)

    def test_read_only_offline_release(self):
        with TemporaryDirectory() as folder:
            directory=Path(folder)/'weights'
            directory.mkdir()
            dest=directory/'release.json'
            book=dict(cutoff=self.card,cutoff_sha256=ui.fingerprint(self.card),
                      sha256=self.model.fingerprint)
            probe=ui.local
            e=self.example(-.85)
            with patch.object(ui,'__file__',str(Path(folder)/'cutoff.py')):
                self.assertIsNone(probe(self.model,e))
                dest.write_text(json.dumps(book))
                self.assertEqual(probe(self.model,e),dict(near=False,minimum=2))
                corrupted=deepcopy(book)
                corrupted['cutoff']['endpoints'][0]-=.01
                for content in (json.dumps(corrupted),'{','[]','{}',' '*8200,json.dumps(
                        {**book,'sha256':'7'*65})):
                    dest.write_text(content)
                    self.assertIsNone(probe(self.model,e))

    def test_inconsistent_roster(self):
        for y,i,x,c in ((self.y[:-1],self.inner[:-1],self.outer,self.cal),
                (self.y,self.inner,self.outer,{**self.cal,'slope':2.}),
                (self.y,self.inner,[],self.cal),(self.y,self.inner,[np.nan],self.cal)):
            with self.assertRaises(ValueError):
                audit.derive(y,i,x,c)


class ThreadDiagnostic(unittest.TestCase):
    def test_differences(self):
        from cortex.study.cutoff_threads import differences
        self.assertEqual(differences([1,1.5],[1,1.25]),dict(n=2,different=1,maximum=.25))
        for a,b in (([1],[2,3]),([1],[np.nan]),([],[])):
            with self.assertRaises(ValueError):
                differences(a,b)

    def test_enumerated_cutoffs(self):
        from cortex.study.cutoff_threads import cutoff_direct,verify_limits
        y=[1]*21+[0]*11
        raw=[[i]*3 for i in range(32)]
        self.assertEqual(cutoff_direct(raw,y,[]),2)
        self.assertEqual(cutoff_direct(raw,y,[0]),3)
        self.assertEqual(cutoff_direct(raw,y,[18,19]),1)
        self.assertEqual(cutoff_direct(raw,y,[30]),2)
        inputs=[[2]*3]*11
        counts={str(i):dict(changed=11*c,affected=11) for i,c in [(1,3),(2,36)]}
        verify_limits(raw,y,dict(endpoints=[1,2,3]),inputs,counts)
        with self.assertRaises(ValueError):
            verify_limits(raw,y,dict(endpoints=[0,2,3]),inputs,counts)
        counts['2']['changed']+=1
        with self.assertRaises(ValueError):
            verify_limits(raw,y,dict(endpoints=[1,2,3]),inputs,counts)
