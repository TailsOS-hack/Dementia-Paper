"""No scan data. Check the mathematical shortcut against an exhaustive comparison."""
import hashlib
import itertools
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from cortex.study import center_copies as copies


def brute(items,names):
    hits={}
    counts={key:0 for key in names}
    for i,j in itertools.combinations(range(len(items)),2):
        left,right=[dict(copies.stream(items[q],names)) for q in (i,j)]
        for k in names:
            x,y=left[k.removesuffix('_mirror')],right[k]
            if x.shape!=y.shape:
                continue
            counts[k]+=1
            r=np.corrcoef(x.ravel().astype(float),y.ravel().astype(float))[0,1]
            if abs(r)>=.999:
                hits.setdefault((i,j),[]).append(k)
    return counts,hits


class CopyAudit(unittest.TestCase):
    def setUp(self):
        self.gen=np.random.default_rng(3981)

    def test_edge_boxes_and_contraction(self):
        for size in [(19,11,18),(6,6,9),(2,1,1),(16,16,16)]:
            x,y=[copies.normalized(self.gen.normal(size=size)) for _ in range(2)]
            a,b=copies.projection(x),copies.projection(y)
            self.assertLessEqual(copies.distance(a,b),copies.distance(x,y)+1.e-12)
            for idx in np.ndindex(a.shape):
                part=x[tuple(slice(k*8,k*8+8) for k in idx)]
                self.assertAlmostEqual(a[idx],part.sum()/np.sqrt(part.size),places=11)

    def test_threshold_inside_and_outside(self):
        x=copies.normalized(self.gen.normal(size=(20,22,23)))
        y=copies.normalized(self.gen.normal(size=x.shape))
        y=copies.normalized(y-x*copies.dot(x,y))
        for r,want in [(.9989999,0),(.9990001,1),(-.9990001,1),(-.9989999,0)]:
            b=r*x+np.sqrt(1-r*r)*y
            report,hits=copies.screen([x,b].__getitem__,2,copies.RAW)
            self.assertEqual(report['flagged'],want)
            self.assertEqual(len(hits),want)

    def test_padding_offset_quantization_and_opposite_contrast(self):
        a=self.gen.integers(1,500,(17,21,24)).astype(float)
        p=np.pad(a,2)
        b=np.pad(a,((2,3),(1,4),(3,4)))
        data=[p,p*1.4+7,91.-p,np.rint(p/3),b,b*2,
              self.gen.normal(size=p.shape),p[:,::-1],np.roll(p,1,0)]
        for _ in range(16):
            data.append(self.gen.normal(size=p.shape))
        counts,reference=brute(data,copies.RAW)
        info,flags=copies.screen(data.__getitem__,len(data),copies.RAW)
        self.assertEqual(flags,reference)
        self.assertEqual(flags[0,1],list(copies.RAW))
        self.assertEqual(flags[0,4],['trimmed'])
        # The one-voxel roll shifts only within the two-voxel margin.
        self.assertEqual(flags[0,8],['trimmed'])
        self.assertNotIn((0,7),flags)
        for name in copies.RAW:
            self.assertEqual(info['passes'][name]['tested'],counts[name])
            self.assertLess(info['passes'][name]['directly_compared'],counts[name])
        self.assertGreater(info['comparable'],counts['full'])
        self.assertLess(info['comparable'],info['possible'])

    def test_colocated_and_mirrored_inputs(self):
        a=self.gen.normal(size=(10,31,32,35))
        b=self.gen.normal(size=a.shape)
        c=self.gen.normal(size=a.shape)
        b[1]=a[1]
        c[0]=a[0,:,:,::-1]+.0001
        images=[a,b,c,a[:,:,:,::-1],self.gen.normal(size=a.shape)]
        counts,reference=brute(images,copies.MODEL)
        info,flags=copies.screen(images.__getitem__,len(images),copies.MODEL)
        self.assertEqual(flags,reference)
        self.assertEqual(flags[0,1],['occupancy'])
        self.assertEqual(flags[0,2],['signal_mirror'])
        self.assertEqual(flags[0,3],['signal_mirror','occupancy_mirror'])
        self.assertEqual(info['possible'],info['comparable'])
        self.assertTrue(all(n==10 for n in counts.values()))

    def test_projection_does_not_replace_full_comparison(self):
        a=self.gen.normal(size=(8,8,8))
        b=self.gen.normal(size=a.shape)
        info,hits=copies.screen([a,b].__getitem__,2,copies.RAW)
        self.assertEqual(1,info['passes']['full']['directly_compared'])
        self.assertFalse(hits)
        with patch.object(copies,'projection',side_effect=lambda x:x*2):
            with self.assertRaises(ValueError):
                copies.screen([a,a+.003*b].__getitem__,2,copies.RAW)

    def test_bad_or_constant_input(self):
        for x in [np.zeros((12,11,15)),np.ones((9,9,9))*np.nan,np.zeros((5,7))]:
            with self.assertRaises(ValueError):
                copies.normalized(x)
            with self.assertRaises(ValueError):
                copies.crop(x)
        with self.assertRaises(ValueError):
            copies.screen(lambda i:None,2,('unknown',))
        with self.assertRaises(ValueError):
            copies.screen(lambda i:None,0,copies.RAW)

    def test_must_recover_both_quarantined_records(self):
        release=[dict(pixel=p,excluded=p=='b') for p in ['a','b','c','b']]
        self.assertEqual(copies.known_repeats(release),(1,3))
        with self.assertRaises(ValueError):
            copies.known_repeats(release[:3])
        release[3]['excluded']=False
        with self.assertRaises(ValueError):
            copies.known_repeats(release)

    def test_verify_original_file_and_canonical_pixels(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'demo.npz'
            vol=self.gen.normal(size=(9,9,9)).astype('f')
            np.savez(path,volume=vol)
            ref=dict(path=path,pilot=True,digest=copies.digest(path),
                     pixel=hashlib.sha256(vol).hexdigest())
            np.testing.assert_array_equal(copies.raw_file([ref],0),vol)
            with self.assertRaises(ValueError):
                copies.raw_file([dict(ref,pixel='0'*64)],0)
            path.write_bytes(b'altered')
            with self.assertRaises(ValueError):
                copies.raw_file([ref],0)

    def test_stop_for_review_and_preserve_counts(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            with patch.object(copies,'version',return_value={'mode':'model'}),patch.object(
                    copies,'model',return_value=({'review':1},{(1,6):['signal']})):
                with self.assertRaisesRegex(ValueError,'requires review'):
                    copies.check(root,'model')
                v=json.loads((root/copies.FOLDER/'model.json').read_bytes())
                self.assertEqual(v,dict(aggregate={'review':1},method={'mode':'model'}))
                self.assertTrue((root/copies.FOLDER/'model-private.json').exists())
