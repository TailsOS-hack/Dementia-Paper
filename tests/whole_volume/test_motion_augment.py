"""Synthetic geometry and access boundaries of the P6 training simulations."""
from __future__ import annotations
import hashlib
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from cortex.study import motion_augment as aug


def fixture(shape):
    rng=np.random.default_rng(7061)
    raw=np.zeros(shape,'f')
    raw[4:-4,4:-4,4:-4]=rng.uniform(2.,8.,size=tuple(k-8 for k in shape))
    return raw,raw>0


def complex_reference(raw,moved,kind):
    axis,low,high={'turn':(1,.025,.115),'nod':(2,.04,.21)}[kind]
    spectrum=np.fft.fftn(raw.astype('d'))
    changed=np.fft.fftn(moved.astype('d'))
    for i,f in enumerate(np.fft.fftfreq(raw.shape[axis])):
        if low<=abs(f)<high:
            sl=[slice(None)]*3
            sl[axis]=i
            spectrum[tuple(sl)]=changed[tuple(sl)]
    result=np.fft.ifftn(spectrum)
    assert np.max(np.abs(result.imag))<1e-10
    return abs(result.real)


class MotionFittingInputs(unittest.TestCase):
    def test_odd_even_full_complex_and_phase(self):
        for dims in [(21,27,26),(20,24,27),(23,40,50),(20,41,21)]:
            raw,mask=fixture(dims)
            for kind in ('turn','nod'):
                displaced=aug.moved(raw,mask,kind,17)
                generated=aug.combine(raw,displaced,kind)
                ref=complex_reference(raw,displaced,kind)
                self.assertEqual(generated.dtype,np.float32)
                self.assertTrue(generated.flags.c_contiguous)
                self.assertFalse(np.array_equal(generated,raw))
                np.testing.assert_allclose(generated,ref,atol=4e-6,rtol=2e-7)
                np.testing.assert_array_equal(displaced,aug.moved(raw,mask,kind,17))

    def test_transform_axis_center_and_interpolation(self):
        shape=(25,33,37)
        for kind,degrees,axis,distance in [('turn',1.5,2,1.),('nod',2.5,0,1.5)]:
            signs=set()
            rotations=set()
            for i in range(32):
                r,c,t=aug.pose(shape,kind,i)
                np.testing.assert_allclose(np.einsum('ji,jk->ik',r,r),np.eye(3),atol=1e-12)
                self.assertAlmostEqual(np.linalg.det(r),1.)
                self.assertAlmostEqual(np.rad2deg(np.arccos((np.trace(r)-1)/2)),degrees)
                self.assertEqual(abs(t[axis]),distance)
                self.assertEqual(np.count_nonzero(t),1)
                signs.add(np.sign(t[axis]))
                rotations.add(np.sign(np.sum(np.triu(r,1))))
                raw=np.zeros(shape,'f')
                raw[tuple(c.astype(int))]=1.
                moved=aug.moved(raw,raw>0,kind,i)
                center=np.array([np.sum(pos*moved)/moved.sum() for pos in np.indices(shape)])
                np.testing.assert_allclose(center,c+t,atol=.01)
            self.assertEqual(len(signs),2)
            self.assertEqual(len(rotations),2)

    def test_tissue_outside_array(self):
        x=np.ones((31,19,25),'f')
        for name in aug.MOTION:
            with self.assertRaises(aug.FieldOfView):
                aug.moved(x,x>0,name,1)
        with self.assertRaises(ValueError):
            aug.moved(x,x==0,'turn',3)
        with self.assertRaises(ValueError):
            aug.pose(x.shape,'nod',43)
        with self.assertRaises(ValueError):
            aug.pose(x.shape,'motion',2)
        with self.assertRaises(ValueError):
            aug.combine(x,np.full_like(x,np.nan),'turn')

    def test_reject_nontraining_before_file_access(self):
        ref=dict(split='val')
        with patch.object(aug,'digest',side_effect=AssertionError('unnecessary read')):
            with self.assertRaises(ValueError):
                aug.process(Path('missing'),Path('unknown'),0,'turn',ref)

    def test_resegmentation_and_validation(self):
        raw,mask=fixture((30,33,27))
        record=dict(acquired=30,covered=22,brain=22)
        case=SimpleNamespace(coverage=record,features=np.array([.7,.1,.2]))
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            source=folder/'source.npz'
            dest=folder/'output.npz'
            np.savez(source,volume=raw,labels=mask.astype(int),source='origin',atlas=aug.anatomy.MODEL_DIGEST)
            ref=dict(split='train',cache=aug.digest(source),sha256='origin',
                     pixel=hashlib.sha256(raw).hexdigest(),coverage=record)
            with patch.object(aug.scan,'analyze',side_effect=ValueError('coverage')):
                failed=aug.process(source,dest,0,'turn',ref)
            aug.validate(failed,ref,0,'turn',dest,set())
            self.assertFalse(failed['accepted'])
            self.assertFalse(dest.exists())
            with patch.object(aug.scan,'analyze',return_value=(None,case)) as run:
                row=aug.process(source,dest,0,'turn',ref)
                run.assert_called_once()
                args=run.call_args.args
                self.assertFalse(np.array_equal(args[0],raw))
                np.testing.assert_array_equal(args[1],np.eye(4))
            self.assertEqual(row['pixel'],failed['pixel'])
            seen={ref['pixel']}
            aug.validate(row,ref,0,'turn',dest,seen)
            with self.assertRaises(ValueError):
                aug.validate(row,ref,0,'turn',dest,seen)
            for bad in [dict(row,view='nod'),dict(row,archive='wrong'),dict(row,i=2),
                        dict(row,coverage=dict(record,covered=21)),dict(row,accepted=False,stage='extent',failure='limit')]:
                with self.assertRaises(ValueError):
                    aug.validate(bad,ref,0,'turn',dest,set())
            dest.write_bytes(b'changed tensor')
            with self.assertRaises(ValueError):
                aug.validate(row,ref,0,'turn',dest,set())
