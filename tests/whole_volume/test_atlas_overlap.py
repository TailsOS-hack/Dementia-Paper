"""Only manufactured voxel boxes. No released images or measurements."""
import io
from itertools import product
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from cortex import geometry
from cortex.study import atlas_overlap as ao,atlas_sources as source


def brute(indices,grid,mask,display):
    total=0.
    for row in indices:
        a=(grid @ np.r_[row,1])[:3]
        spread=abs(np.diag(grid)[:3])/2
        for raw in np.argwhere(mask):
            b=(display @ np.r_[raw,1])[:3]
            half=abs(np.diag(display)[:3])/2
            lengths=[]
            for i in range(3):
                upper=min(a[i]+spread[i],b[i]+half[i])
                lower=max(a[i]-spread[i],b[i]-half[i])
                lengths.append(max(0,upper-lower))
            total+=np.prod(lengths)
    return total


class LabelComparison(unittest.TestCase):
    def test_intersections(self):
        rng=np.random.default_rng(5486)
        points=np.argwhere(rng.random((4,3,2))>.5)
        mask=rng.random((3,4,2))>.42
        for signs in product((-1,1),repeat=3):
            for offset in [(0,0,0),(.25,.2,.53),(-1.4,1.2,2.3)]:
                grid=geometry.axis_matrix((.5,.5,.5),np.array(signs)*(.3,.5,.7))
                disp=geometry.axis_matrix(offset,np.array(signs)*(.8,1.,1.35))
                ref=brute(points,grid,mask,disp)
                alt=ao.check_projection(points,grid,disp,mask)
                value,inside,mass=ao.parts(*ao.coordinates(points,grid),disp,mask)
                self.assertAlmostEqual(mass,len(points)*.3*.5*.7,places=11)
                self.assertAlmostEqual(value,ref,places=11)
                self.assertAlmostEqual(alt,ref,places=11)
                self.assertGreaterEqual(inside+1.e-12,value)

    def test_ties_and_cropping(self):
        pts=np.array([[0,0,0],[0,0,1]])
        fine=geometry.axis_matrix((.5,.5,.5),.5)
        vox=np.ones((1,1,1),bool)
        value,inside,total=ao.parts(*ao.coordinates(pts,fine),np.eye(4),vox)
        self.assertEqual(total,.25)
        self.assertEqual(inside,1/64)
        self.assertEqual(value,inside)
        value,inside,total=ao.parts(*ao.coordinates(pts,np.eye(4)),np.eye(4),vox)
        self.assertEqual(total,2)
        self.assertEqual(value,1)
        self.assertEqual(inside,1)
        # Entirely outside. The reference stays in the denominator.
        vox=np.ones((4,4,4),bool)
        result=ao.parts(*ao.coordinates(pts,fine),geometry.axis_matrix((4,5,6),1.),vox)
        self.assertEqual(result,(0.,0.,.25))

    def test_resolution_and_axes(self):
        grid=geometry.axis_matrix((-.25,-.25,-.25),.5)
        ref=np.argwhere(np.ones((2,2,2),bool))
        mask=np.zeros((2,2,2),bool)
        mask[0,0,0]=True
        self.assertEqual(ao.parts(*ao.coordinates(ref,grid),np.eye(4),mask),(1.,1.,1.))
        # Same physical points stored in reverse order on the x axis.
        flipped=geometry.axis_matrix((-.25,-.25,.25),(.5,.5,-.5))
        display=geometry.axis_matrix((0,0,1),(1,1,-1))
        self.assertEqual(ao.parts(*ao.coordinates(ref,flipped),display,mask[:,:,::-1]),(1.,1.,1.))
        self.assertEqual(ao.check_projection(ref,flipped,display,mask[:,:,::-1]),1.)

    def test_sides_and_wrong_assignment(self):
        pred=np.array([[[17,17,0,53,53,53]]])
        def both(arr):
            return [ao.side(np.argwhere(pred==own),np.eye(4),arr,np.eye(4),own,opp)
                    for own,opp in [(17,53),(53,17)]]
        exact=ao.statistics(both(pred))
        self.assertEqual(exact['dice'],1)
        self.assertEqual(exact['crossed_dice'],0)
        self.assertEqual(exact['reversed'],0)
        wrong=ao.statistics(both(np.where(pred==0,0,70-pred)))
        self.assertEqual(wrong['dice'],0)
        self.assertEqual(wrong['crossed_dice'],1)
        self.assertEqual(wrong['reversed'],1)
        reduced=ao.statistics(both(np.where(pred==17,0,pred)))
        self.assertAlmostEqual(reduced['recall'],.6)
        self.assertAlmostEqual(reduced['dice'],.75)
        self.assertIsNone(reduced['centroid_mm'])
        self.assertIsNone(reduced['reversed'])
        absent=ao.statistics(both(np.zeros_like(pred)))
        self.assertIsNone(absent['precision'])
        self.assertEqual(absent['dice'],0)
        self.assertEqual(absent['absolute'],1)

    def test_two_thousand_random_physical_grids(self):
        # A third formula compares every pair of boxes in physical space.
        rng=np.random.default_rng(4765)
        maximum=np.zeros(4)
        for _ in range(2000):
            arr=rng.random((4,5,3))>.81
            mask=rng.random((6,4,5))>.77
            a=rng.uniform(.2,1,size=3)
            b=a+rng.uniform(0,.8,size=3)
            step_a=rng.choice([-1,1],3)*a
            step_b=rng.choice([-1,1],3)*b
            ref=geometry.axis_matrix(-.5*step_a*(np.array(arr.shape)-1),step_a)
            dest=geometry.axis_matrix(rng.uniform(-1,1,size=3)-.5*step_b*(np.array(mask.shape)-1),step_b)
            loc=np.argwhere(arr)
            p=ref[:3,3]+loc*step_a
            q=dest[:3,3]+np.argwhere(mask)*step_b
            lengths=np.minimum(p[:,None]+a/2,q+b/2)-np.maximum(p[:,None]-a/2,q-b/2)
            expected=np.prod(np.maximum(0,lengths),axis=2).sum()
            x,_,total=ao.parts(p,a,dest,mask)
            y=ao.check_projection(loc,ref,dest,mask)
            maximum=np.maximum(maximum,[abs(x-expected),abs(y-expected),abs(x-y),
                                        abs(total-len(p)*a.prod())])
        self.assertLess(maximum.max(),1.e-10)

    def test_invalid_grid_or_label(self):
        mask=np.zeros((3,3,3),bool)
        a=np.eye(4);a[0,1]=.3
        for grid in (a,np.eye(4)[[1,0,2,3]],np.zeros((4,4))):
            with self.assertRaises(ValueError):
                ao.diagonal(grid)
        with self.assertRaises(ValueError):
            ao.parts(np.zeros((2,3)),np.array([1,2,1]),np.eye(4),mask)
        with self.assertRaises(ValueError):
            ao.coordinates(np.array([[1,-1,1]]),np.eye(4))
        with self.assertRaises(ValueError):
            ao.side(np.zeros((0,3),int),np.eye(4),mask.astype(int),np.eye(4),1,2)
        with self.assertRaises(ValueError):
            ao.statistics([])


class Release(unittest.TestCase):
    def make(self,folder,records):
        path=folder/'mock.tbz'
        with tarfile.open(path,'w:bz2') as t:
            for k,name in enumerate(records):
                d=tarfile.TarInfo(name)
                if name=='linked':
                    d.name=source.FILES[0]
                    d.type=tarfile.SYMTYPE
                    d.linkname='../file'
                    t.addfile(d)
                    continue
                data=('made up '+str(k)).encode()
                d.size=len(data)
                t.addfile(d,io.BytesIO(data))
        return path

    def test_exact_members(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            data=source.unpack(self.make(root,source.FILES),root)
            self.assertEqual(set(data),set(source.FILES))
            self.assertEqual(len(set(data.values())),5)
            for name in source.FILES:
                self.assertEqual(source.digest(root/Path(name).name),data[name])

    def test_bad_members(self):
        for names in (['escape.mnc'],['linked'],list(source.FILES[:-1]),
                      ['../other'],[source.FILES[0]]*2):
            with TemporaryDirectory() as tmp:
                root=Path(tmp)
                with self.assertRaises(ValueError):
                    source.unpack(self.make(root,names),root)
