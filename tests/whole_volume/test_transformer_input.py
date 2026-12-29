"""Synthetic T2 projection tests. No trained parameters or human images."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from cortex.study import transformer_input as inp,transformer_volume as volume


def sample():
    rng=np.random.default_rng(182)
    return (rng.normal(size=(216,768)).astype('f'),rng.normal(size=(216,768)).astype('f'),
            rng.dirichlet(np.ones(216)))


class Fake:
    def __init__(self,x):
        self.x=x

    def project(self,image):
        return self.x.copy()


def parts():
    a,b,w=sample()
    record=dict(accepted=True,i=0,origin=dict(digest='1'*64),brain_axes=[112,140,126])
    properties=dict(angle=12.,rms=3.,error=1.e-15,patches=122,local=7,
                    axes=record['brain_axes'],expansion=1.1,margin=2.)
    ready=volume.Ready(np.ones((96,)*3,'f'),w,properties)
    return record,ready,dict(random=Fake(b),pretrained=Fake(a))


class ProjectionTests(unittest.TestCase):
    def test_order_and_pooling(self):
        a,b,w=sample()
        x=inp.summarize(a,b,w)
        self.assertEqual(x.shape,(4,768))
        self.assertEqual(x.dtype,np.float64)
        np.testing.assert_array_equal(x[0],a[0])
        np.testing.assert_allclose(x[1],sum(v.astype('d') for v in a)/216.,rtol=1.e-13,atol=1.e-13)
        np.testing.assert_allclose(x[2],np.average(a,axis=0,weights=w),rtol=1.e-13,atol=1.e-13)
        np.testing.assert_allclose(x[3],b.astype('d').mean(0),rtol=1.e-13,atol=1.e-13)

    def test_last_token_influences_both_aggregations(self):
        a,b,w=sample()
        w[:]=0.
        w[-1]=1.
        x=inp.summarize(a,b,w)
        np.testing.assert_array_equal(x[2],a[-1])
        a[-1]+=np.float32(1.)
        diff=inp.summarize(a,b,w)-x
        np.testing.assert_array_equal(diff[[0,3]],0.)
        np.testing.assert_allclose(diff[1]*216,diff[2],atol=2.e-13)

    def test_model_or_field_mixup(self):
        a,b,w=sample()
        for arg in ((a,b,w*.99),(a,b,-w),(a,a,w),(a[:215],b,w),(a,b.astype('d'),w)):
            with self.assertRaises(ValueError):
                inp.summarize(*arg)
        a[0,0]=np.nan
        with self.assertRaises(ValueError):
            inp.summarize(a,b,w)

    def test_unsupported_inputs_retained_and_mismatches_propagate(self):
        r,_,models=parts()
        failed=dict(r,accepted=False,stage='intake')
        with patch.object(volume,'input_for') as call:
            x,detail=inp.convert(None,failed,None,None,models)
            self.assertIsNone(x)
            self.assertEqual(detail['stage'],'prior')
            call.assert_not_called()
            for error in inp.EXCLUSIONS:
                call.side_effect=volume.Unsupported(error)
                x,detail=inp.convert(None,r,{},None,models)
                self.assertIsNone(x)
                self.assertEqual(detail['failure'],error)
            for issue in (volume.Unsupported('unknown'),ValueError('wrong origin')):
                with self.assertRaises(ValueError):
                    call.side_effect=issue
                    inp.convert(None,r,{},None,models)

    def test_replay_exactness_and_content_checks(self):
        r,ready,models=parts()
        with TemporaryDirectory() as d,patch.object(volume,'input_for',return_value=ready) as check:
            args=(None,Path(d),r,{},None,models,'2'*64)
            a=inp.one(*args,False)
            self.assertEqual(a,inp.one(*args,False))
            self.assertEqual(check.call_count,1)
            self.assertEqual(a,inp.one(*args,True))
            self.assertEqual(check.call_count,2)
            models['pretrained'].x[55,0]+=np.float32(1.)
            with self.assertRaises(ValueError):
                inp.one(*args,True)
            p=inp.paths(Path(d),0)[1]
            with self.assertRaises(ValueError):
                inp.verify_record(r,{**a,'properties':dict(a['properties'],axes=[1,1,1])},p)
            with self.assertRaises(ValueError):
                inp.verify_record(r,{**a,'source':'4'*64},p)
            p.write_bytes(p.read_bytes()+b'trailing')
            with self.assertRaises(ValueError):
                inp.one(*args,False)
            with self.assertRaises(ValueError):
                inp.verify_record(r,{**a,'archive':inp.digest(p)},p)

    def test_no_lost_exclusions_or_unlogged_arrays(self):
        r,_,_=parts()
        record=dict(r,accepted=False,stage='anatomy')
        with TemporaryDirectory() as d,patch.object(inp.prep,'SIZE',1):
            _,a=inp.convert(None,record,None,None,{})
            log,p=inp.paths(Path(d),0)
            log.write_text('{}')
            self.assertIsNone(inp.verify_record(record,a,p))
            with self.assertRaises(ValueError):
                inp.ensure_complete(Path(d),[record],[a])
            with self.assertRaises(ValueError):
                inp.verify_record(record,dict(a,stage='projection'),p)
            p.write_bytes(b'inconsistent')
            with self.assertRaises(ValueError):
                inp.verify_record(record,a,p)

    def test_identical_images_halt(self):
        with TemporaryDirectory() as d,patch.object(inp.prep,'SIZE',2):
            for i in range(2):
                for p in inp.paths(Path(d),i):
                    p.write_bytes(b'file')
            a,b=[dict(i=i,accepted=True,hashes=dict(image='0'*64)) for i in range(2)]
            with self.assertRaisesRegex(ValueError,'Identical projected volumes'):
                inp.ensure_complete(Path(d),[{},{}],[a,b])
            b['hashes']['image']='1'*64
            inp.ensure_complete(Path(d),[{},{}],[a,b])
            (Path(d)/'003.json').write_bytes(b'file')
            with self.assertRaises(ValueError):
                inp.ensure_complete(Path(d),[{},{}],[a,b])
