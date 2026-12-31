"""No clinical data, toolbox downloads or real model files."""
import itertools
import math
import unittest
from unittest.mock import patch

import numpy as np
from scipy import ndimage as ndi

from cortex import anatomy
from cortex.study import volume_buffer as trial


LABELS = np.asarray([0, 2, 5, 53], dtype=np.uint8)


def scores(tile, counter):
    a = tile.astype(np.float32)
    shift = ((counter * 11) % 17) * 0.01
    arr = np.stack([1-a, a * shift, a * (0.7-shift), a * 0.3], axis=-1)
    return arr.astype(np.float32)


def dense(data, sizes, starts, labels):
    """Fixed traversal directly on the complete padded grid, with no moving section."""
    pairs = [(max(0, w-s)//2, (max(0, w-s)+1)//2) for s,w in zip(data.shape,sizes)]
    big = np.pad(data,pairs)
    votes = np.zeros(big.shape+(len(labels),), np.float32)
    norm = np.zeros(big.shape, np.float32)
    sequence = []
    for pos in itertools.product(*starts):
        window = tuple(slice(a,a+b) for a,b in zip(pos, sizes))
        tile = np.ascontiguousarray(big[window])
        sequence.append(tile)
        r = scores(tile, len(sequence))
        a,b,c = (anatomy._window(w,s,t) for w,s,t in zip(sizes,pos,big.shape))
        g = np.multiply.outer(np.multiply.outer(a,b),c)
        votes[window] += r*g[...,None]
        norm[window] += g
    inside = tuple(slice(p[0],p[0]+v) for p,v in zip(pairs, data.shape))
    votes, norm = votes[inside], norm[inside]
    cc, n = ndi.label(votes[...,0] < 0.75*norm)
    assert n
    main = 1 + np.bincount(cc.ravel())[1:].argmax()
    hard = labels[votes.argmax(axis=-1)]
    hard[(cc!=main)|(votes.max(axis=-1)<=0.2*norm)] = 0
    return sequence, votes, norm, hard


class VolumeBuffer(unittest.TestCase):
    def paired(self,shape,sizes,starts):
        data = np.random.default_rng(707).random(shape,dtype=np.float32)
        sequence, complete, total, mask = dense(data,sizes,starts,LABELS)
        seen, tiles = [], []
        def predict(tile):
            np.testing.assert_array_equal(tile,sequence[len(tiles)])
            self.assertTrue(tile.flags.c_contiguous)
            tiles.append(1)
            return scores(tile,len(tiles))
        def capture(where,votes,weights):
            seen.extend(range(where.start,where.stop))
            self.assertEqual(complete[where].tobytes(),votes.tobytes())
            self.assertEqual(total[where].tobytes(),weights.tobytes())
        result,report = trial.blend(data,sizes,starts,predict,LABELS,capture)
        self.assertEqual(seen,list(range(shape[0])))
        self.assertEqual(len(tiles),len(sequence))
        self.assertEqual(mask.tobytes(),result.tobytes())
        self.assertEqual(report['tiles'],len(tiles))
        self.assertEqual(report['dense'],math.prod(shape)*5*4)
        self.assertEqual(report['rolling'],min(sizes[0],shape[0])*shape[1]*shape[2]*5*4)

    def test_irregular_first_axis_and_three_way_overlap(self):
        self.paired((107,76,68),(64,64,64),([0,9,25,43],[0,12],[0,4]))

    def test_padding_and_entire_width(self):
        self.paired((61,63,57),(64,64,64),([0],[0],[0]))
        self.paired((64,42,65),(64,64,64),([0],[0],[0,1]))
        self.paired((128,50,59),(64,64,64),([0,64],[0],[0]))

    def test_ties_precise_thresholds_and_components(self):
        # The long component spans the tile boundary. The shorter component
        # wins in the first finalized section only and must disappear globally.
        shape = (117,48,46)
        cube = np.zeros(shape,dtype=np.float32)
        cube[1:17,3:16,3:15] = .9
        cube[25:112,24:32,2:12] = .8
        seq,_,_,mask = dense(cube,(64,64,64),([0,29,53],[0],[0]),LABELS)
        calls = iter(range(1,len(seq)+1))
        actual,_ = trial.blend(cube,(64,64,64),([0,29,53],[0],[0]),
                               lambda tile:scores(tile,next(calls)),LABELS)
        self.assertEqual(actual.tobytes(),mask.tobytes())
        self.assertFalse(actual[:20].any())
        self.assertTrue((actual[25:112,24:32,2:12]==5).all())
        def fixed(tile):
            a = np.zeros(tile.shape+(4,),np.float32)
            a[...] = [0.10,0.40,0.40,0.10]
            a[0] = [.75,.85,0,0]
            a[1] = [.10,.20,.20,.20]
            return a
        actual,_ = trial.blend(np.ones((32,32,32),'f'),(32,)*3,([0],)*3,fixed,LABELS)
        self.assertFalse(actual[:2].any())
        self.assertTrue((actual[2:]==2).all())
        with self.assertRaises(trial.Limit):
            trial.finish(np.zeros((20,3,3),bool),np.ones((20,3,3),np.uint8))

    def test_reject_layout_and_outputs(self):
        for starts in ([1,33],[0,34],[0,30],[0,18,12,33],[0,1,1,33],[0,33],[0,1.5,33],[]):
            with self.subTest(starts=starts),self.assertRaises(ValueError):
                trial.footprint((65,33,33),(32,64,64),(starts,[0],[0]),4)
        for bad in [(0,44,77),(420,420,420),(43,200,421),(0,1,2,3)]:
            with self.assertRaises(ValueError):
                trial.footprint(bad,(32,)*3,([0],)*3,4)
        def wrong(tile):
            out = np.ones((*tile.shape,4),np.float32)
            out[0,0,0,0] = np.nan
            return out
        for fn in [wrong,lambda a:a,lambda a:np.zeros(a.shape+(4,),float)]:
            with self.assertRaises(ValueError):
                trial.blend(np.ones((28,26,22),'f'),(32,)*3,([0],)*3,fn,LABELS)
        with self.assertRaises(ValueError):
            trial.blend(np.ones((32,)*3,'f'),(32,)*3,([0],)*3,wrong,LABELS[::-1])

    def test_memory_and_crop_limits(self):
        for shape in [(300,300,220),(321,240,285),(410,210,250),(193,220,212)]:
            s,p=anatomy._layout(shape)
            sizes=trial.footprint(shape,s,p,len(anatomy._IDS))
            self.assertLess(sizes['rolling'],sizes['dense'])
            self.assertLessEqual(sizes['rolling'],trial.MAX_SECTION*4*(1+len(anatomy._IDS)))
        with self.assertRaises(trial.Limit):
            trial.footprint((116,405,405),(128,128,128),([0],[0,100,200,277],[0,100,200,277]),33)
        sample=np.zeros((90,100,104),'u1')
        sample[5:82,12:92,21:93]=11
        region,shape=trial.box(sample)
        self.assertEqual(shape,(72,80,77))
        self.assertTrue((sample.T[region]==11).all())
        for x in (np.zeros_like(sample),sample[:56],sample.astype(float)):
            with self.assertRaises(ValueError):
                trial.box(x)

    def test_no_classification_and_padding_restored(self):
        class Network:
            def run(self, key, args):
                tile=args['image'][0,...,0]
                result=np.zeros(tile.shape+(len(LABELS),),np.float32)
                result[...,2]=1
                return [result[None]]
        a=np.zeros((70,72,76),'u1')
        a[2:66,6:70,8:72]=100
        with patch.object(trial,'model',return_value=Network()), \
             patch.object(anatomy,'_IDS',LABELS), \
             patch.object(anatomy,'_layout',return_value=((64,)*3,([0],)*3)):
            out,meta=trial.compute(a)
        self.assertEqual(meta['planes'],64)
        self.assertEqual(out.shape,a.shape)
        self.assertTrue(np.all(out[a>0]==5))
        self.assertFalse(out[a==0].any())
