"""Two independent routes from integer voxels to the bilateral inputs."""
from copy import deepcopy
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

from cortex import anatomy
from cortex.study import temporal_cells as cells, temporal_check as other, temporal_input as inputs


def object_pair():
    v = np.zeros((70, 84, 110), 'u1')
    v[32:36, 30:44, 27:33] = 17
    v[34:38, 32:46, 79:85] = 53
    return v


class CellTests(TestCase):
    def test_even_ties_and_reflected_cell(self):
        v = object_pair()
        # Centroids end at .5, chosen at the lower and higher even integers.
        v[34,36,30+12] = 18
        v[36,38,82-13] = 54
        z, log = cells.pair(v, np.eye(4))
        self.assertEqual(log[0]['center'], [34,36,30])
        self.assertEqual(log[1]['center'], [36,38,82])
        self.assertTrue(all(s['count']==336 and s['padding']==s['outside']==0 for s in log))
        np.testing.assert_array_equal(z[:,5,12,16,18], [1,1])
        other.verify(v,z,log,cells.coarsen(z))
        for n in range(1,12):
            for s in range(201):
                self.assertEqual(other.nearest(s,n), round(s/n))

    def test_each_channel_and_exact_masses(self):
        gen = np.random.default_rng(311)
        tags = np.array(sorted(anatomy.LABELS), 'u1')
        v = gen.choice(tags, (34,41,49))
        frame = np.eye(4)
        frame[:3,3] = [-200,33,4]
        z, log = cells.pair(v,frame)
        low = cells.coarsen(z)
        self.assertTrue(all(s['padding']>0 for s in log))
        self.assertTrue(any(s['outside']>0 for s in log))
        other.verify(v,z,log,low)
        a,b = [cells.representation(z,k) for k in cells.ARMS]
        self.assertFalse(np.array_equal(a,b))
        np.testing.assert_array_equal(a.sum((2,3,4)),b.sum((2,3,4)))
        np.testing.assert_array_equal(b[:,:,::4,::4,::4]*512,low)
        self.assertTrue(np.all(z.sum((2,3,4))>0))
        self.assertTrue(np.all(a.sum(1)<=1))
        self.assertTrue(np.all(b.sum(1)<=1))

    def test_corners_and_asymmetric_clipping(self):
        for start in product((0,34),(0,44),(0,37)):
            with self.subTest(position=start):
                v = np.zeros((42,52,46),'u1')
                a,b,c = start
                v[a:a+3,b:b+3,c:c+3]=17
                v[a+4:a+7,b+4:b+7,c+4:c+7]=53
                v[-1,-1,-1]=24
                z,log=cells.pair(v,np.eye(4))
                self.assertTrue(all(q['padding']>0 for q in log))
                other.verify(v,z,log,cells.coarsen(z))

    def test_wrong_side_wrong_bin_or_bad_report(self):
        v=object_pair()
        z,log=cells.pair(v,np.eye(4))
        b=cells.coarsen(z)
        for broken in ('frame','low','detail','wrongdtype','mirror'):
            with self.subTest(fault=broken), self.assertRaises(ValueError):
                p,q,r=z.copy(),deepcopy(log),b.copy()
                if broken=='frame':
                    p[0,0,0,0,0]+=1
                if broken=='low':
                    r[1,3,2,3,4]+=1
                if broken=='detail':
                    q[1]['padding']=1
                if broken=='wrongdtype':
                    p=p.astype('i2')
                if broken=='mirror':
                    p[1]=p[1,:,:,:,::-1]
                if broken=='mirror' and np.array_equal(z,p):
                    p[1]=np.roll(p[1],1,axis=3)
                other.verify(v,p,q,r)

    def test_small_or_absent(self):
        for tag,n in product([17,53],[0,1,9,10]):
            with self.subTest(label=tag,volume=n):
                v=object_pair()
                v[v==tag]=0
                v.ravel()[:n]=tag
                z,info=cells.pair(v,np.eye(4))
                self.assertEqual(z is None,n<10)
                other.verify(v,z,info,None if z is None else cells.coarsen(z))

    def test_invalid_frame_and_label(self):
        for diag in [[-1,1,1,1],[1,1.1,1,1],[1,1,0,1]]:
            with self.assertRaises(ValueError):
                cells.pair(object_pair(),np.diag(diag).astype(float))
        v=object_pair()
        v[0]=255
        with self.assertRaises(ValueError):
            cells.pair(v,np.eye(4))
        bad=np.zeros(cells.SHAPE,'u1')
        bad[0,:2,0,0,0]=5
        with self.assertRaises(ValueError):
            cells.representation(bad,'Coarse')
        with self.assertRaises(ValueError):
            cells.representation(bad,'Other')

    def test_ledger_rejection_and_modified_array(self):
        with TemporaryDirectory() as name:
            d=Path(name)
            row=dict(i=0,accepted=False)
            item=inputs.write_one(d,row,None,None)
            self.assertIsNone(inputs.load_one(d,0,item))
            self.assertEqual(inputs.summarize([item])['upstream'],1)
            with self.assertRaises(ValueError):
                inputs.write_one(d,row,object_pair(),None)
            f=d/'000.npy'
            np.save(f,np.zeros(cells.SHAPE,'u1'))
            with self.assertRaises(ValueError):
                inputs.load_one(d,0,item)
            with self.assertRaises(ValueError):
                inputs.load_one(d,0,dict(item,reason=None,file='bad'))
