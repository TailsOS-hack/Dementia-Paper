"""Paired-field input checks on manufactured images and labels only."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

import numpy as np

from cortex import geometry, parcels
from cortex.study import cortical_input as make


def example():
    detail = np.zeros((28,30,32), 'u1')
    for h in range(2):
        ids = np.arange(101+h*34,135+h*34)
        detail[3:20,5:7,7+14*h:13+14*h] = ids.reshape(17,2,1)
        detail[20:24,5:7,7+14*h:13+14*h] = [3,42][h]
    base = detail.copy()
    base[(detail>100)&(detail<=134)] = 3
    base[detail>=135] = 42
    return detail, base


class Input(TestCase):
    def test_hemisphere_membership_and_ratios(self):
        detail, base = example()
        stats, reason = make.measure(detail, base)
        self.assertIsNone(reason)
        self.assertEqual(stats['by_side'], [204,204])
        self.assertEqual(stats['cortex'], [252,252])
        np.testing.assert_allclose(stats['shares'], [4/34,4/34,34/42])
        self.assertEqual(set(make.CODES), {105,106,108,114,139,140,142,148})
        detail[detail==105] = 139
        with self.assertRaisesRegex(ValueError,'parent'):
            make.measure(detail, base)

    def test_individual_region_required_on_both_sides(self):
        for code in [105, 140, 104, 157]:
            detail, base = example()
            detail[detail==code] = 3 if code<135 else 42
            self.assertEqual(make.measure(detail, base), (None,'region'))

    def test_insufficient_detail(self):
        detail, base = example()
        detail[base==42] = 42
        self.assertEqual(make.measure(detail, base), (None,'assignment'))
        detail[base==3] = 255
        with self.assertRaises(ValueError):
            make.measure(detail, base)

    def test_unexpected_errors_stop(self):
        arrays = example()
        for error in (ValueError('Invalid source'), RuntimeError('digest'), MemoryError()):
            with mock.patch.object(parcels, 'parcellate', side_effect=error):
                with self.assertRaises(type(error)):
                    make.run(*arrays)
        for (cls,msg), reason in make.EXPECTED.items():
            with mock.patch.object(parcels, 'parcellate', side_effect=cls(msg)):
                self.assertEqual(make.run(*arrays), (None,reason))

    def test_projection_field_and_corrupt_parent(self):
        detail, base = example()
        stats = make.measure(detail,base)[0]
        for a in [np.eye(4),np.array([[0,0,-1,18],[1,0,0,-5],[0,.8,0,29],[0,0,0,1.]])]:
            p = geometry.Projector(detail.shape, a, geometry.make_grid(base>0,a))
            mask = make.SELECTED[detail]
            field = make.normalized(mask,p,p.push(base>0),stats)
            self.assertAlmostEqual(field.mean(dtype='d'),4/34,7)
            with self.assertRaises(ValueError):
                make.normalized(mask,p,p.push(base==42),stats)
            with self.assertRaises(ValueError):
                make.check_field(np.roll(field,30,axis=1),stats)

    def test_rejected_source_never_reconstructed(self):
        row = dict(i=0,accepted=False)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root/make.INPUT
            folder.mkdir(parents=True)
            with mock.patch.object(make, 'extract', side_effect=AssertionError):
                a = make.record(root,row,None,None,'v')
                self.assertEqual(a['reason'],'upstream')
                self.assertEqual(a, make.record(root,row,None,None,'v'))
                with self.assertRaises(ValueError):
                    make.record(root,row,None,None,'v2')
                (folder/'000.npz').write_bytes(b'never allowed')
                with self.assertRaises(ValueError):
                    make.read_one(folder,row,'v')

    def test_assignment_extent_and_unavailable_flow(self):
        rows = [{'reason':x} for x in [None, 'extent', 'assignment', 'upstream', None]]
        self.assertEqual(make.summary(rows),dict(planned=5,supported=2,
                         failures={'extent':1,'assignment':1,'upstream':1}))

    def test_independent_scatter_and_tampering(self):
        from cortex.study import cortical_audit as audit
        detail, labels = example()
        stats = make.measure(detail,labels)[0]
        self.assertEqual(set(audit.lookup()[0]),set(make.CODES))
        angle = .19
        s, c = np.sin(angle),np.cos(angle)
        for mat in [np.eye(4),np.array([[0,0,-1,18],[1,0,0,-5],[0,.8,0,29],[0,0,0,1.]]),
                    np.array([[c,0,s,24],[0,1,0,12],[-s,0,c,6],[0,0,0,1.]])]:
            grid = geometry.make_grid(labels>0,mat)
            p = geometry.Projector(detail.shape, mat, grid)
            cortex = p.push(labels>0)
            field = make.normalized(make.SELECTED[detail],p,cortex,stats)
            pair = (labels,mat,labels,mat,p.axis)
            both = dict(native=stats,display=stats)
            err = audit.check((detail,field),pair,grid,cortex,both)
            # This small phantom has a large inverse occupancy. Test absolute
            # error in units of one float32 increment at the field maximum.
            self.assertLess(err,4*np.spacing(field.max()))
            with self.assertRaises(ValueError):
                audit.check((detail,np.roll(field,1,axis=0)),pair,grid,cortex,both)
            with self.assertRaises(ValueError):
                audit.recount(detail,labels,dict(stats,comparison=0))

    def test_native_reversal_and_anisotropy(self):
        from cortex.study import cortical_audit as audit
        d, a = example()
        f = np.array([[-1.,0,0,27],[0,.89,0,2],[0,0,1.17,-1],[0,0,0,1]])
        native = geometry.reslice(a,np.eye(4),f,a.shape,0)
        expected = geometry.reslice(d,np.eye(4),f,a.shape,0)
        np.testing.assert_array_equal(audit.restore(d,native,f,np.eye(4)),expected)
