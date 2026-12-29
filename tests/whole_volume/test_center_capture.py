"""Synthetic tests of the L1S observer. No released images or weights."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from cortex import geometry
from cortex.study import brainlat_prepare as prep,center_capture as saved
from cortex.study.cache import write_json


def fixture(oblique=False):
    matrix=np.array([[.8,-.6,0.,-2],[.6,.8,0.,4],[0,0,-1.1,8],[0,0,0,1.]]) if oblique else np.eye(4)
    a=np.zeros((17,23,27),'u1')
    a[3:16,2:20,5:21]=2
    a[5:8,8:19,16:23]=17
    a[10]=0
    m=a>0
    g=geometry.make_grid(m,matrix)
    p=geometry.Projector(m.shape,matrix,g)
    x=np.zeros((10,*p.target),'f')
    x[0]=p.push(a.astype('f')/17.)
    x[1]=p.push(m)
    x[3]=p.push(a==2)
    x[5]=p.push(a==17)
    metrics=dict(ml=float(m.sum()*abs(np.linalg.det(matrix[:3,:3]))/1000),white=5.,gray=3.,fluid=1.)
    return x,a,matrix,g,p.support(m),metrics


class Capture(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.dest=self.root/saved.FOLDER
        self.out=self.dest/'fields'
        self.out.mkdir(parents=True)

    def record(self,oblique=False):
        args=fixture(oblique)
        with saved.observer(self.out):
            record=prep.describe(*args)
        return dict(accepted=True,**record),args

    def test_original_unchanged_and_repeatable(self):
        for tilted in [False,True]:
            with tempfile.TemporaryDirectory() as path:
                d=Path(path)
                args=fixture(tilted)
                ordinary=prep.describe(*args)
                with saved.observer(d):
                    self.assertEqual(prep.describe(*args),ordinary)
                    stamp=saved.location(d,ordinary['segmentation'])
                    original=stamp.read_bytes()
                    self.assertEqual(prep.describe(*args),ordinary)
                    self.assertEqual(stamp.read_bytes(),original)
                self.assertIs(prep.describe,saved.SOURCE)
                a,m,p,receipt=saved.load(d,dict(accepted=True,**ordinary))
                np.testing.assert_array_equal(a,args[1])
                np.testing.assert_array_equal(m,args[2])
                self.assertEqual(p.axis,not tilted)
                self.assertEqual(receipt['key'],ordinary['segmentation'])

    def test_failure_no_receipt_and_restore_after_error(self):
        args=fixture()
        args[0][0,0,0,0]=np.nan
        with self.assertRaises(ValueError),saved.observer(self.out):
            prep.describe(*args)
        self.assertFalse(list(self.out.iterdir()))
        self.assertIs(prep.describe,saved.SOURCE)
        with saved.observer(self.out),self.assertRaises(ValueError),saved.observer(self.out):
            pass
        self.assertIs(prep.describe,saved.SOURCE)

    def test_inconsistent_coordinates_or_coverage(self):
        r,(_,labels,matrix,*_)=self.record(True)
        for bad in [dict(shape=[1,1,1]),dict(accepted=False),dict(grid=np.eye(4).tolist()),
                    dict(spacing=[1.,1.,1.]),dict(coverage={}),dict(brain_axes=[10,5,5])]:
            with self.assertRaises(ValueError):
                saved.load(self.out,{**r,**bad})
        with self.assertRaises(ValueError):
            saved.capture(self.out,labels,np.eye(4),r)
        with self.assertRaises(ValueError):
            saved.capture(self.out,labels[::-1],matrix,r)
        with self.assertRaises(ValueError):
            saved.load(self.out,r,dict(key=r['segmentation']))
        saved.load(self.out,r)

    def test_missing_or_modified_fields(self):
        r,_=self.record()
        failed=dict(accepted=False)
        self.assertIsNone(saved.records(self.root,[r,failed])[1])
        for rows in [[r,r],[failed],[r,dict(failed,segmentation=r['segmentation'])]]:
            with self.assertRaises(ValueError):
                saved.records(self.root,rows)
        f=saved.location(self.out,r['segmentation'])
        f.write_bytes(f.read_bytes()+b'tamper')
        with self.assertRaises(ValueError):
            saved.records(self.root,[r])

    def test_receipt_must_match_labels_and_development_order(self):
        r,_=self.record()
        rows=[dict(accepted=False),r]
        source=self.root/prep.INPUT
        source.mkdir()
        write_json(source/'index.json',dict(records=rows))
        write_json(self.dest/'method.json',{})
        receipts=saved.records(self.root,rows)
        with patch.object(saved,'method',return_value={}),patch.object(prep,'SIZE',2):
            for entry in [receipts,receipts[::-1],[None,None]]:
                write_json(self.dest/'index.json',dict(records=entry,method={},
                           index=saved.digest(source/'index.json')))
                if entry==receipts:
                    self.assertEqual(saved.verify(self.root,rows),receipts)
                    with self.assertRaises(ValueError):
                        saved.verify(self.root,rows[::-1])
                    archive=saved.location(self.out,r['segmentation'])
                    data=archive.read_bytes()
                    archive.write_bytes(data+b'drift')
                    with self.assertRaises(ValueError):
                        saved.verify(self.root,rows)
                    archive.write_bytes(data)
                else:
                    with self.assertRaises(ValueError):
                        saved.verify(self.root,rows)

    def test_reject_links_and_unsafe_filenames(self):
        args=fixture()
        r=prep.describe(*args)
        for key in ['../unexpected','a'*63,'A'*64,'a'*63+'/']:
            with self.assertRaises(ValueError):
                saved.location(self.out,key)
        path=saved.location(self.out,r['segmentation'])
        path.symlink_to(self.root/'outside')
        with self.assertRaises(ValueError),saved.observer(self.out):
            prep.describe(*args)
        self.assertFalse((self.root/'outside').exists())

    def test_no_retroactive_or_changed_capture(self):
        folder=self.root/prep.INPUT
        folder.mkdir()
        write_json(folder/'000.json',{})
        with patch.object(saved,'method',return_value={}),patch.object(prep,'prepare_all') as runner:
            with self.assertRaises(ValueError):
                saved.prepare(self.root)
            write_json(self.dest/'method.json',dict(version='other'))
            with self.assertRaises(ValueError):
                saved.prepare(self.root)
            runner.assert_not_called()
