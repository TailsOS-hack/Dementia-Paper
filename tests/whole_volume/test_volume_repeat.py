"""Synthetic frozen-roster and repetition checks for the memory study."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from cortex import anatomy
from cortex.study import volume_buffer as buf, volume_repeat as v
from cortex.study.cache import write_json
from cortex.study.prepare import digest


def examples():
    r=[]
    for i,q in enumerate(v.prior.SCHEDULE):
        good=q[1]!='3t' or i//2 not in (0,4,7,11)
        record=dict(name=v.prior.key(*q),accepted=good)
        if not good:
            record['failure']='segmentation'
        r.append(record)
    return r


class Repeat(unittest.TestCase):
    def test_fixed_order(self):
        series=examples()
        controls,missing=v.selection(series)
        self.assertEqual(len(set(missing+controls)),8)
        self.assertEqual(len(missing),4)
        for field in ('3t','7t'):
            approved=[q for q,t in zip(v.prior.SCHEDULE,series) if q[1]==field and t['accepted']]
            self.assertEqual([q for q in controls if q[1]==field],[approved[0],approved[-1]])
        for change in [series[::-1],series[:-1],[dict(v,accepted=True) for v in series]]:
            with self.assertRaises(ValueError):
                v.selection(change)

    def test_archive_comparison(self):
        with TemporaryDirectory() as temp:
            root=Path(temp)
            a,b=(root/s for s in ('a.npz','b.npz'))
            x=np.ones((4,9,8),np.uint8)
            mat=np.eye(4)
            v.save_mask(a,x,mat)
            with self.assertRaises(ValueError):
                v.save_mask(a,x,mat)
            for volume,frame in [(x+1,mat),(x,mat*2),(x.astype('f'),mat),(x.T,mat)]:
                np.savez(b,mask=volume,frame=frame)
                with self.assertRaises(ValueError):
                    v.same_mask(a,b)
            np.savez(b,mask=x,frame=mat)
            v.same_mask(a,b)

    def test_no_change_to_source_status(self):
        with TemporaryDirectory() as temp:
            base=Path(temp)/'old'
            new=Path(temp)/'new'
            base.mkdir()
            new.mkdir()
            pair=v.prior.SCHEDULE[0]
            name=v.prior.key(*pair)
            subject=name+'.json'
            frm=np.eye(4)
            arr=np.zeros((64,64,64),'u1')
            shape=list(arr.shape)
            profiles=buf.footprint(shape,*anatomy._layout(shape),len(anatomy._IDS))
            info=dict(method='abc',anchor=True,accepted=True,quality=True,name=name,shape=shape,profile=profiles)
            for folder in (base,new):
                f=folder/(name+'.npz')
                v.save_mask(f,arr,frm)
                info['hash']=digest(f)
                if folder==base:
                    before=info.copy()
            write_json(new/subject,info)
            def check():
                return v.check_record(new,pair,'abc',True,base,before)
            self.assertEqual(check(),info)
            for key,change in [('method','else'),('hash',''),('shape',[333,88,77]),
                               ('anchor',False),('quality',False),('profile',dict(profiles,tiles=0))]:
                with self.subTest(key=key):
                    write_json(new/subject,dict(info,**{key:change}))
                    with self.assertRaises(ValueError):
                        check()

    def test_failure_repeat_receipt(self):
        with TemporaryDirectory() as temp:
            root=Path(temp)
            pair=v.prior.SCHEDULE[0]
            name=v.prior.key(*pair)
            old=dict(name=name,anchor=False,accepted=False,method='a',failure='Insufficient image contrast')
            rec=root/(name+'.json')
            for reason in ('unsupported failure','No connected foreground'):
                write_json(rec,dict(old,method='b',failure=reason))
                with self.assertRaises(ValueError):
                    v.check_record(root,pair,'b',False,root,old)
            write_json(rec,dict(old,method='b'))
            self.assertEqual(v.check_record(root,pair,'b',False,root,old)['failure'],old['failure'])

    def test_anchor_input_and_quality(self):
        with TemporaryDirectory() as temp:
            a=np.zeros((64,65,66),'f')
            a[1,1,1]=1
            grid=np.eye(4)[[2,1,0,3]]
            t=np.ones(a.shape,'u1')
            # The display is SAR and the live vote buffer uses XYZ.
            profile=buf.footprint(t.T.shape,*anatomy._layout(t.T.shape),len(anatomy._IDS))
            folder=Path(temp)
            pair=v.prior.SCHEDULE[0]
            with patch.object(v.prior,'checked_input',return_value=(a,grid)), \
                patch.object(v.scan,'display_grid',return_value=(a,grid)), \
                patch.object(v.scan,'as_byte',return_value=t), \
                patch.object(buf,'compute',return_value=(t,profile)), \
                patch.object(v.geometry,'qc',side_effect=ValueError('synthetic')):
                with self.assertRaises(ValueError):
                    v.calculate(None,{},pair,folder,'xyz',False)
                v.calculate(None,{},pair,folder,'xyz',True)
                row=v.check_record(folder,pair,'xyz',True,None,None)
            self.assertTrue(row['accepted'])
            self.assertFalse(row['quality'])
