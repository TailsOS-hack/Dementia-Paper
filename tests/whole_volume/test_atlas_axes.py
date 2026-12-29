"""Small synthetic MINC checks independent of the optional HDF5 package."""
import unittest
from itertools import permutations
import numpy as np
from cortex.study import atlas_axes as axes


class Variable:
    def __init__(self,x=0,**attrs):
        self.x=np.asarray(x)
        self.ndim=self.x.ndim
        self.shape=self.x.shape
        self.attrs=attrs
        self.dtype=self.x.dtype

    def __len__(self):
        return len(self.x)

    def __getitem__(self,key):
        return self.x[key]


def dims():
    return {name:Variable(length=n,step=.3,start=2.+n,spacing=b'regular__',
                  units=b'mm',alignment=b'centre') for n,name in enumerate(axes.AXES,5)}


class AtlasAxes(unittest.TestCase):
    def test_scalar_alignment_and_fallback(self):
        d=dims()
        shape,frame,defaults,legacy=axes.header(d,False)
        self.assertEqual((shape,defaults,legacy),((7,6,5),True,False))
        np.testing.assert_allclose(frame[:3,3],[9.,8.,7.])
        d['xspace'].attrs['direction_cosines']=[-1,0,0]
        with self.assertRaises(ValueError):
            axes.header(d,False)
        for i,name in enumerate(d):
            d[name].attrs.update(direction_cosines=np.eye(3)[i],spacing=b'zspace')
        self.assertEqual(axes.header(d,True)[2:],(False,True))
        with self.assertRaises(ValueError):
            axes.header(d,False)
        d['yspace'].attrs['units']=b'cm'
        with self.assertRaises(ValueError):
            axes.header(d,True)

    def test_direction_and_order(self):
        zyx=np.arange(90,dtype='u1').reshape(15,2,3)
        a,b=Variable(0),Variable(106)
        for order in permutations(axes.AXES):
            values=zyx.transpose(tuple(2-axes.AXES.index(key) for key in order))
            x=Variable(values,valid_range=(0,106))
            self.assertEqual(axes.compare(x,zyx,order,a,b,False),0)
            with self.assertRaises(ValueError):
                axes.compare(x,zyx[...,::-1],order,a,b,False)
        with self.assertRaises(ValueError):
            axes.compare(x,zyx,order,a,Variable(100),False)
        with self.assertRaises(ValueError):
            axes.compare(x,zyx,[axes.AXES[0]]*3,a,b,False)

    def test_t1_encoding(self):
        x=np.arange(20,dtype=np.int16).reshape(10,1,2)-15
        low=Variable(np.arange(10.),dimorder=b'xspace')
        high=Variable(low.x+np.arange(10),dimorder=b'xspace')
        data=Variable(x,valid_range=(-16,15))
        target=((x+16)*np.arange(10.)[:,None,None]/31+low.x[:,None,None]).astype('f')
        array=target.transpose(1,2,0)
        order=('xspace','zspace','yspace')
        self.assertLess(axes.compare(data,array,order,low,high,True),1e-6)
        for altered in (array*2,array+1,array[...,::-1],array*np.nan):
            with self.assertRaises(ValueError):
                axes.compare(data,altered,order,low,high,True)
        high.attrs['dimorder']=b'yspace'
        with self.assertRaises(ValueError):
            axes.compare(data,array,order,low,high,True)
        x[0,0,0]=-17
        high.attrs['dimorder']=b'xspace'
        with self.assertRaises(ValueError):
            axes.compare(data,array,order,low,high,True)

    def test_extent_and_legacy(self):
        shape,aff,_,_=axes.header(dims(),False)
        def row():
            return dict(frame=aff.tolist(),shape=list(shape),legacy=False)
        entries=[row() for _ in range(20)]
        entries[19]['legacy']=True
        entries[6]['frame'][0][3]-=.6
        entries[6]['shape'][0]+=2
        axes.crosscheck(entries)
        for i in (4,12,19):
            entries[i]['frame'][1][3]+=.3
            with self.assertRaises(ValueError):
                axes.crosscheck(entries)
            entries[i]=row()
        entries[6]['legacy']=True
        with self.assertRaises(ValueError):
            axes.crosscheck(entries)
        with self.assertRaises(ValueError):
            axes.crosscheck(entries[:15])
